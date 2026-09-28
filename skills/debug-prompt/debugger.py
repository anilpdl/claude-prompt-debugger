#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["claude-agent-sdk", "textual"]
# ///
"""Prompt debugger: step through a Claude Code run like a code debugger.

  uv run debugger.py [--break EXPR]... [--continue] [--model M] [--max-turns N]
                     [--allow-writes] [--cwd DIR] [--price-in USD] PROMPT...
  uv run debugger.py --session [ID|PATH]     browse a finished session (no live run)

The run pauses before every tool call (step mode), or only when a breakpoint
hits (continue mode). Tools that Claude Code would ask permission for always pause.

Keys:  n / F10 step · c / F5 continue · s skip tool · e edit tool input
       b add breakpoint · x clear breakpoints · q quit
       arrows move through steps (time travel) · the context pane shows what the
       selected step sent to the model; highlight an item to inspect its text

Breakpoint variables: step ctx delta read write out tool result miss thread cost
  delta > 5000      tool == "Bash"      result > 3000      miss      ctx > 80000
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import debug_prompt as dp  # noqa: E402

from claude_agent_sdk import (  # noqa: E402
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    HookMatcher,
    PermissionResultAllow,
    PermissionResultDeny,
    ResultMessage,
    ServerToolResultBlock,
    ServerToolUseBlock,
    SystemMessage,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)
from rich.markup import escape  # noqa: E402
from rich.table import Table  # noqa: E402
from textual.app import App, ComposeResult  # noqa: E402
from textual.binding import Binding  # noqa: E402
from textual.containers import Grid, Vertical  # noqa: E402
from textual.screen import ModalScreen  # noqa: E402
from textual.widgets import DataTable, Footer, Header, Input, Label, Static, TextArea  # noqa: E402

# The SDK gives each hook 60 seconds by default. A paused hook waits for the
# user, so give it a whole day instead of letting the tool run on its own.
HOOK_TIMEOUT = 24 * 60 * 60

BP_VARS = ("step", "ctx", "delta", "read", "write", "out", "tool", "result", "miss",
           "thread", "cost")


def block_dict(b):
    """An SDK content block as the plain dict the stream-json output uses."""
    if isinstance(b, TextBlock):
        return {"type": "text", "text": b.text}
    if isinstance(b, ThinkingBlock):
        return {"type": "thinking", "thinking": b.thinking}
    if isinstance(b, ToolUseBlock):
        return {"type": "tool_use", "id": b.id, "name": b.name, "input": b.input}
    if isinstance(b, ToolResultBlock):
        return {"type": "tool_result", "tool_use_id": b.tool_use_id, "content": b.content,
                "is_error": b.is_error}
    if isinstance(b, ServerToolUseBlock):
        return {"type": "server_tool_use", "id": b.id, "name": b.name, "input": b.input}
    if isinstance(b, ServerToolResultBlock):
        # The SDK only builds this block from an advisor_tool_result.
        return {"type": "advisor_tool_result", "tool_use_id": b.tool_use_id,
                "content": b.content}
    if isinstance(b, dict):
        return b
    # A block type we do not know yet: keep its fields, so that two different
    # blocks do not look the same and get merged into one.
    fields = dataclasses.asdict(b) if dataclasses.is_dataclass(b) else {"repr": repr(b)}
    return {"type": type(b).__name__, **fields}


def stream_event(msg):
    """An SDK message as a stream-json event that dp.parse understands, or None."""
    if isinstance(msg, AssistantMessage):
        return {"type": "assistant", "parent_tool_use_id": msg.parent_tool_use_id,
                "message": {"id": msg.message_id, "model": msg.model, "usage": msg.usage or {},
                            "content": [block_dict(b) for b in msg.content]}}
    if isinstance(msg, UserMessage):
        content = msg.content
        if not isinstance(content, str):
            content = [block_dict(b) for b in content]
        return {"type": "user", "parent_tool_use_id": msg.parent_tool_use_id,
                "message": {"content": content}}
    if isinstance(msg, SystemMessage):
        return {"type": "system", "subtype": msg.subtype, **(msg.data or {})}
    return None


def context_items(run, s):
    """What step `s` sent to the model: (added at step, kind, label, tokens, text)."""
    steps = [x for x in run["steps"] if x["thread"] == s["thread"] and x["n"] <= s["n"]]
    for i in range(len(steps) - 1, -1, -1):
        if steps[i]["compacted"]:
            steps = steps[i:]
            break
    first = steps[0]
    fixed = max(first["ctx"] - sum(x[2] for x in first["fed"]), 0)
    items = [(first["n"], "fixed", "system prompt + tools + CLAUDE.md + memory", fixed,
              "Not visible in the log.\nRun /context in Claude Code for a breakdown.")]
    for k, st in enumerate(steps):
        if k:
            prev = steps[k - 1]
            items.append((st["n"], "model", f"step {prev['n']} output",
                          prev["usage"].get("output_tokens", 0), dp.blocks_text(prev["blocks"])))
        for kind, label, tok, text in st["fed"]:
            items.append((st["n"], kind, label, tok, text))
    return items


def uses_result(expr):
    """True when a breakpoint reads `result`, so it can only hit after the tool ran."""
    try:
        return "result" in compile(expr, "<breakpoint>", "eval").co_names
    except SyntaxError:
        return False


class AskScreen(ModalScreen):
    CSS = """
    AskScreen { align: center middle; }
    #box { width: 80; height: auto; border: round $accent; padding: 1 2; background: $panel; }
    """
    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self, title, value=""):
        super().__init__()
        self.title_text, self.value = title, value

    def compose(self) -> ComposeResult:
        with Vertical(id="box"):
            yield Label(self.title_text)
            yield Input(value=self.value)

    def on_input_submitted(self, event: Input.Submitted):
        self.dismiss(event.value)

    def action_cancel(self):
        self.dismiss(None)


class EditScreen(ModalScreen):
    CSS = """
    EditScreen { align: center middle; }
    #box { width: 90%; height: 80%; border: round $warning; padding: 0 1; background: $panel; }
    #box TextArea { height: 1fr; }
    """
    BINDINGS = [("ctrl+s", "save", "Save"), ("escape", "cancel", "Cancel")]

    def __init__(self, tool, text):
        super().__init__()
        self.tool, self.text = tool, text

    def compose(self) -> ComposeResult:
        with Vertical(id="box"):
            yield Label(f"Edit input for {self.tool} (JSON) · "
                        "ctrl+s run with this input · esc cancel")
            yield TextArea(self.text)

    def action_save(self):
        self.dismiss(self.query_one(TextArea).text)

    def action_cancel(self):
        self.dismiss(None)


class Debugger(App):
    TITLE = "prompt debugger"
    CSS = """
    #grid { grid-size: 2 2; grid-columns: 3fr 2fr; grid-rows: 1fr 1fr; }
    #steps, #vars, #context, #inspect { border: round $primary; }
    #vars { padding: 0 1; overflow-y: auto; }
    #status { height: 1; padding: 0 1; background: $boost; }
    #status.paused { background: $warning; color: $text; }
    """
    BINDINGS = [
        Binding("n,f10", "step", "Step"),
        Binding("c,f5", "cont", "Continue"),
        Binding("s", "skip", "Skip tool"),
        Binding("e", "edit", "Edit input"),
        Binding("b", "add_break", "Breakpoint"),
        Binding("x", "clear_breaks", "Clear bps"),
        Binding("q", "quit_dbg", "Quit"),
    ]

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.live = args.session is None
        self.mode = "continue" if args.cont else "step"
        self.breakpoints = list(args.breaks or [])
        self.status = "starting" if self.live else "browsing"
        self.transcript = None
        # Live runs read the steps from the SDK stream: the session log on disk
        # lags behind, so a paused tool call may not be in it yet.
        self.events = []
        self.run_data = {"init": None, "result": None, "steps": [], "labels": {}, "dups": []}
        self.result = None
        self.client = None
        self.paused = None
        self.fut = None
        self.pause_lock = asyncio.Lock()
        self.approved = set()
        self.selected = None
        self.items = []
        self.threads = {}
        self.last_n = None  # last step number at the previous refresh_view

    # ------------------------------------------------------------- layout

    def compose(self) -> ComposeResult:
        yield Header()
        with Grid(id="grid"):
            yield DataTable(id="steps", cursor_type="row", zebra_stripes=True)
            yield Static(id="vars")
            yield DataTable(id="context", cursor_type="row", zebra_stripes=True)
            yield TextArea(id="inspect", read_only=True)
        yield Static(id="status")
        yield Footer()

    def on_mount(self):
        steps = self.query_one("#steps", DataTable)
        steps.add_columns("#", "thr", "context", "Δ", "c.read", "c.write", "out", "cost", "action")
        ctx = self.query_one("#context", DataTable)
        ctx.add_columns("at", "kind", "tokens", "%", "item")
        self.query_one("#inspect", TextArea).can_focus = False
        for wid, title in (("steps", "Steps (calls)"), ("vars", "Variables"),
                           ("context", "Context sent"), ("inspect", "Inspect")):
            self.query_one(f"#{wid}").border_title = title
        if self.live:
            self.sub_title = dp.clip(self.args.prompt, 80)
            self.run_worker(self.drive(), exclusive=True)
        else:
            self.transcript = self.find_session(self.args.session)
            self.sub_title = f"session {self.transcript.stem}"
            self.reload()
        self.refresh_view()
        steps.focus()

    def find_session(self, arg):
        path = Path(arg).expanduser() if arg else None
        if path and path.exists():
            return path
        project = dp.project_dir(self.args.cwd)
        if arg:
            return project / f"{arg}.jsonl"
        logs = sorted(project.glob("*.jsonl"), key=lambda f: f.stat().st_mtime, reverse=True)
        if not logs:
            self.exit(message=f"no session logs in {project}")
            return project / "missing.jsonl"
        return logs[0]

    # ------------------------------------------------------------- data

    def reload(self):
        if self.live:
            run = dp.parse(self.events, self.args.prompt)
        elif self.transcript and self.transcript.exists():
            run = dp.parse(dp.load_events(self.transcript))
        else:
            return
        run["result"] = self.result
        dp.analyse(run, self.args.price_in)
        self.run_data = run
        dp.thread_names(run["steps"], self.threads)

    def step_by_n(self, n):
        return next((s for s in self.run_data["steps"] if s["n"] == n), None)

    def step_for_tool(self, tool_use_id):
        for s in self.run_data["steps"]:
            if any(b.get("id") == tool_use_id for b in s["blocks"]):
                return s
        return self.run_data["steps"][-1] if self.run_data["steps"] else None

    async def wait_for_step(self, tool_use_id):
        """The stream can reach us just after the hook; wait until it has this tool call."""
        for _ in range(20):
            self.reload()
            if tool_use_id and any(any(b.get("id") == tool_use_id for b in s["blocks"])
                                   for s in self.run_data["steps"]):
                return
            await asyncio.sleep(0.1)

    def bp_vars(self, s, tool="", result=0):
        u = s["usage"] if s else {}
        return {
            "step": s["n"] if s else 0,
            "ctx": s["ctx"] if s else 0,
            "delta": (s["delta"] or 0) if s else 0,
            "read": u.get("cache_read_input_tokens", 0),
            "write": u.get("cache_creation_input_tokens", 0),
            "out": u.get("output_tokens", 0),
            "tool": tool,
            "result": result,
            "miss": bool(s and any(w.startswith("cache miss") for w in s["warn"])),
            "thread": self.threads.get(s["thread"], "") if s else "",
            "cost": (s["cost"] or 0) if s else 0,
        }

    def hit(self, env, only_result=False):
        for expr in self.breakpoints:
            if only_result != uses_result(expr):
                continue
            try:
                if eval(expr, {"__builtins__": {}}, env):  # noqa: S307 - the user's own input
                    return f"breakpoint: {expr}"
            except Exception:  # noqa: BLE001 - a bad expression just never hits
                pass
        return None

    # ------------------------------------------------------------- agent

    async def drive(self):
        os.environ.pop("CLAUDECODE", None)  # allow starting from inside a Claude Code session
        options = ClaudeAgentOptions(
            cwd=self.args.cwd,
            model=self.args.model,
            max_turns=self.args.max_turns,
            system_prompt={"type": "preset", "preset": "claude_code"},
            setting_sources=["user", "project", "local"],
            disallowed_tools=[] if self.args.allow_writes else ["Edit", "Write", "NotebookEdit"],
            can_use_tool=self.can_use_tool,
            hooks={
                "PreToolUse": [HookMatcher(matcher=None, hooks=[self.pre_tool],
                                           timeout=HOOK_TIMEOUT)],
                "PostToolUse": [HookMatcher(matcher=None, hooks=[self.post_tool],
                                            timeout=HOOK_TIMEOUT)],
            },
        )
        self.status = "running"
        self.refresh_view()
        try:
            async with ClaudeSDKClient(options=options) as client:
                self.client = client
                await client.query(self.args.prompt)
                async for msg in client.receive_response():
                    ev = stream_event(msg)
                    if ev:
                        self.events.append(ev)
                    if isinstance(msg, SystemMessage) and msg.subtype == "init":
                        sid = msg.data.get("session_id")
                        if sid and not self.transcript:
                            self.transcript = dp.project_dir(self.args.cwd) / f"{sid}.jsonl"
                    elif isinstance(msg, ResultMessage):
                        self.result = {
                            "total_cost_usd": msg.total_cost_usd,
                            "duration_ms": msg.duration_ms,
                            "num_turns": msg.num_turns,
                            "subtype": msg.subtype,
                            "modelUsage": msg.model_usage or {},
                        }
                    self.reload()
                    self.refresh_view()
            self.status = "finished"
        except Exception as e:  # noqa: BLE001 - show any SDK failure in the UI
            self.status = f"error: {e}"
        self.client = None
        self.reload()
        self.refresh_view()

    async def pre_tool(self, data, tool_use_id, _context):
        if data.get("transcript_path"):
            self.transcript = Path(data["transcript_path"])
        tool, tool_input = data.get("tool_name", "?"), data.get("tool_input") or {}
        await self.wait_for_step(tool_use_id)
        s = self.step_for_tool(tool_use_id)

        def why():
            return "step" if self.mode == "step" else self.hit(self.bp_vars(s, tool=tool))

        if not why():
            return {}
        kind, payload = await self.pause("before", why, tool, tool_input, s)
        if kind == "skip":
            return {"hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": "Skipped by the user in the prompt debugger.",
            }}
        if kind == "edit":
            return {"hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "allow",
                "permissionDecisionReason": "Input edited by the user in the prompt debugger.",
                "updatedInput": payload,
            }}
        if tool_use_id:
            self.approved.add(tool_use_id)  # the user has seen this call already
        return {}

    async def post_tool(self, data, tool_use_id, _context):
        if not self.breakpoints:
            return {}
        resp = data.get("tool_response")
        size = dp.est(resp if isinstance(resp, str) else json.dumps(resp, default=str))
        s = self.step_for_tool(tool_use_id)
        tool = data.get("tool_name", "?")

        def why():
            reason = self.hit(self.bp_vars(s, tool=tool, result=size), only_result=True)
            return reason and f"{reason} (~{dp.fmt(size)} tokens)"

        if why():
            await self.pause("after", why, tool, data.get("tool_input") or {}, s)
        return {}

    async def can_use_tool(self, tool, tool_input, context):
        tool_use_id = getattr(context, "tool_use_id", None)
        if tool_use_id and tool_use_id in self.approved:
            self.approved.discard(tool_use_id)
            return PermissionResultAllow()
        # Claude Code would ask about this call and the user has not seen it yet.
        kind, payload = await self.pause("before", "needs permission", tool, tool_input,
                                         self.step_for_tool(tool_use_id))
        if kind == "skip":
            return PermissionResultDeny(message="Denied by the user in the prompt debugger.")
        if kind == "edit":
            return PermissionResultAllow(updated_input=payload)
        return PermissionResultAllow()

    async def pause(self, where, reason, tool, tool_input, step):
        """Wait for the user. `reason` is a text, or a function that returns one
        (or None when there is no longer a reason to stop)."""
        async with self.pause_lock:  # parallel tool calls pause one at a time
            if callable(reason):
                # Parallel calls wait here while the user handles an earlier
                # one, and the user may have pressed 'c' or cleared the
                # breakpoints meanwhile. Check again now that it is our turn.
                reason = reason()
                if not reason:
                    return "go", None
            self.paused = {"where": where, "reason": reason, "tool": tool, "input": tool_input}
            self.fut = asyncio.get_running_loop().create_future()
            if step:
                self.selected = step["n"]
            self.refresh_view()
            self.bell()
            try:
                return await self.fut
            finally:
                self.paused, self.fut = None, None
                self.refresh_view()

    def resolve(self, kind, payload=None):
        if self.fut and not self.fut.done():
            self.fut.set_result((kind, payload))

    # ------------------------------------------------------------- actions

    def action_step(self):
        self.mode = "step"
        self.resolve("go")
        self.refresh_view()

    def action_cont(self):
        self.mode = "continue"
        self.resolve("go")
        self.refresh_view()

    def action_skip(self):
        if self.paused and self.paused["where"] == "before":
            self.resolve("skip")

    def action_edit(self):
        if not (self.paused and self.paused["where"] == "before"):
            return
        paused = self.paused

        def done(text):
            if text is None or self.paused is not paused:
                return
            try:
                self.resolve("edit", json.loads(text))
            except json.JSONDecodeError as e:
                self.notify(f"invalid JSON: {e}", severity="error")

        self.push_screen(EditScreen(paused["tool"], json.dumps(paused["input"], indent=2)), done)

    def action_add_break(self):
        def done(expr):
            if not expr or not expr.strip():
                return
            try:
                compile(expr, "<breakpoint>", "eval")
            except SyntaxError as e:
                self.notify(f"bad expression: {e.msg}", severity="error")
                return
            self.breakpoints.append(expr.strip())
            self.refresh_view()

        self.push_screen(AskScreen("Break when… (" + " ".join(BP_VARS) + ")",
                                   'delta > 5000 or tool == "Bash"'), done)

    def action_clear_breaks(self):
        self.breakpoints.clear()
        self.refresh_view()

    async def action_quit_dbg(self):
        self.resolve("skip")
        if self.client:
            try:
                await asyncio.wait_for(self.client.interrupt(), 3)
            except Exception:  # noqa: BLE001 - quitting anyway
                pass
        self.exit()

    # ------------------------------------------------------------- view

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted):
        if event.row_key is None or event.row_key.value is None:
            return
        if event.data_table.id == "steps":
            n = int(event.row_key.value)
            if n != self.selected:
                self.selected = n
                self.show_step()
        elif event.data_table.id == "context":
            i = int(event.row_key.value)
            if i < len(self.items):
                at, kind, label, tok, text = self.items[i]
                box = self.query_one("#inspect", TextArea)
                box.border_title = f"Inspect · {label} · ~{dp.fmt(tok)} tokens"
                box.load_text(text[:200_000] or "(empty)")

    def refresh_view(self):
        steps = self.run_data["steps"]
        table = self.query_one("#steps", DataTable)
        # Follow new steps only when the user was on the last one; a user who
        # moved back to an older step stays there.
        at_end = self.selected is None or self.selected == self.last_n
        if not self.paused and at_end and steps:
            self.selected = steps[-1]["n"]
        self.last_n = steps[-1]["n"] if steps else None
        table.clear()
        for s in steps:
            u = s["usage"]
            style = "bold red" if s["warn"] else ""
            table.add_row(
                str(s["n"]), self.threads.get(s["thread"], "?"), dp.fmt(s["ctx"]),
                dp.fmt_delta(s["delta"]), dp.fmt(u.get("cache_read_input_tokens", 0)),
                dp.fmt(u.get("cache_creation_input_tokens", 0)), dp.fmt(u.get("output_tokens", 0)),
                dp.money(s["cost"]),
                f"[{style}]{escape(dp.action(s))}[/]" if style else escape(dp.action(s)),
                key=str(s["n"]),
            )
        if self.selected is not None:
            idx = next((i for i, s in enumerate(steps) if s["n"] == self.selected), None)
            if idx is not None:
                table.move_cursor(row=idx)
        self.show_step()
        self.show_status()

    def show_step(self):
        s = self.step_by_n(self.selected) if self.selected is not None else None
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold cyan", no_wrap=True)
        grid.add_column()
        if self.paused:
            p = self.paused
            grid.add_row("[bold yellow]PAUSED[/]",
                         f"[bold yellow]{p['where']} {escape(p['tool'])} · "
                         f"{escape(p['reason'])}[/]")
            grid.add_row("tool input", escape(dp.clip(json.dumps(p["input"]), 300)))
            grid.add_row("", "")
        if s:
            u = s["usage"]
            grid.add_row("step", f"{s['n']}  ({self.threads.get(s['thread'], '?')}, {s['model']})")
            grid.add_row("context", f"{dp.fmt(s['ctx'])}  (Δ {dp.fmt_delta(s['delta'])})")
            grid.add_row("cache read", dp.fmt(u.get("cache_read_input_tokens", 0)))
            grid.add_row("cache write", dp.fmt(u.get("cache_creation_input_tokens", 0)))
            grid.add_row("input", dp.fmt(u.get("input_tokens", 0)))
            grid.add_row("output", dp.fmt(u.get("output_tokens", 0)))
            grid.add_row("cost", dp.money(s["cost"]) + ("" if s["cost"] is not None
                                                       else "  (at the end, or --price-in)"))
            grid.add_row("re-read by", f"{s['reads_left']} call(s) in this thread")
            for w in s["warn"]:
                grid.add_row("[red]warning[/]", f"[red]{escape(w)}[/]")
        grid.add_row("", "")
        grid.add_row("mode", self.mode)
        grid.add_row("breakpoints", escape(" | ".join(self.breakpoints)) or "none")
        if self.result:
            r = self.result
            grid.add_row("run total", f"{dp.money(r['total_cost_usd'])} · "
                                      f"{(r['duration_ms'] or 0) / 1000:.1f}s · "
                                      f"{r['num_turns']} turns")
        self.query_one("#vars", Static).update(grid)

        ctx = self.query_one("#context", DataTable)
        ctx.clear()
        self.items = context_items(self.run_data, s) if s else []
        total = max(s["ctx"], 1) if s else 1
        for i, (at, kind, label, tok, _text) in enumerate(self.items):
            big = kind == "tool" and tok >= dp.BIG_RESULT
            label_cell = f"[bold red]{escape(label)}[/]" if big else escape(label)
            ctx.add_row(str(at), kind, dp.fmt(tok), f"{100 * tok // total}%", label_cell,
                        key=str(i))
        if s:
            ctx.border_title = f"Context sent at step {s['n']} · {dp.fmt(s['ctx'])} tokens"

    def show_status(self):
        bar = self.query_one("#status", Static)
        n = len(self.run_data["steps"])
        if self.paused:
            p = self.paused
            bar.add_class("paused")
            keys = "n step · c continue" + (" · s skip · e edit" if p["where"] == "before" else "")
            bar.update(f"PAUSED {p['where']} {escape(p['tool'])} ({escape(p['reason'])}) · {keys}")
        else:
            bar.remove_class("paused")
            bar.update(f"{self.status} · mode {self.mode} · {n} calls · "
                       f"{len(self.breakpoints)} breakpoint(s)")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="*", help="prompt text (read from stdin when empty)")
    ap.add_argument("--break", dest="breaks", action="append", metavar="EXPR",
                    help="breakpoint expression (repeatable)")
    ap.add_argument("--continue", dest="cont", action="store_true",
                    help="start in continue mode (pause only on breakpoints)")
    ap.add_argument("--model")
    ap.add_argument("--max-turns", type=int)
    ap.add_argument("--allow-writes", action="store_true",
                    help="allow Edit/Write/NotebookEdit (blocked by default)")
    ap.add_argument("--cwd", default=os.getcwd(), help="directory to run the prompt in")
    ap.add_argument("--price-in", type=float,
                    help="base input price in USD per million tokens, for live cost per step")
    ap.add_argument("--session", nargs="?", const="", default=None, metavar="ID|PATH",
                    help="browse a finished session instead of running a prompt")
    args = ap.parse_args(argv)

    args.prompt = " ".join(args.prompt).strip()
    if args.session is None and not args.prompt and not sys.stdin.isatty():
        args.prompt = sys.stdin.read().strip()
    if args.session is None and not args.prompt:
        ap.error("give a prompt, or --session to browse a finished session")
    dp.CWD = args.cwd
    for expr in args.breaks or []:
        try:
            compile(expr, "<breakpoint>", "eval")
        except SyntaxError as e:
            ap.error(f"bad --break expression {expr!r}: {e.msg}")
    return args


def main():
    Debugger(parse_args()).run()


if __name__ == "__main__":
    main()
