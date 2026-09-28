"""Headless UI tests for skills/debug-prompt/debugger.py (browse mode, no live calls).

Run:
  uv run --with claude-agent-sdk --with textual --with pytest pytest tests/test_debugger.py -q

The browse test runs twice: once on a small hand-made session log in
tests/fixtures, and once on a real session log from ~/.claude/projects (the
smallest one with a few steps, or the file named in $DEBUGGER_SESSION). The
real-log run is skipped when no such log exists.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SKILL = ROOT / "skills" / "debug-prompt"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "debugger_session.jsonl"
sys.path.insert(0, str(SKILL))

import debug_prompt as dp  # noqa: E402
import debugger  # noqa: E402
from textual.widgets import DataTable, Input, Static, TextArea  # noqa: E402


def real_session():
    """A real session log with a few steps, or None."""
    env = os.environ.get("DEBUGGER_SESSION")
    if env:
        return Path(env).expanduser()
    logs = [p for p in dp.PROJECTS_DIR.glob("*/*.jsonl") if 5_000 < p.stat().st_size < 300_000]
    for p in sorted(logs, key=lambda f: f.stat().st_size):
        try:
            if len(dp.parse(dp.load_events(p))["steps"]) >= 3:
                return p
        except Exception:  # noqa: BLE001 - skip logs we cannot read
            continue
    return None


REAL = real_session()
SESSIONS = [
    pytest.param(FIXTURE, id="fixture"),
    pytest.param(REAL, id="real-log",
                 marks=pytest.mark.skipif(REAL is None, reason="no real session log found")),
]


def vars_text(app):
    """Plain text of the Variables pane (a rich Table)."""
    from rich.console import Console

    console = Console(width=200, record=True, file=open(os.devnull, "w"))  # noqa: SIM115
    console.print(app.query_one("#vars", Static).content)
    return console.export_text()


async def browse(path):
    args = debugger.parse_args(["--session", str(path), "--price-in", "1"])
    app = debugger.Debugger(args)
    async with app.run_test(size=(160, 50)) as pilot:
        await pilot.pause()
        steps = app.query_one("#steps", DataTable)
        ctx = app.query_one("#context", DataTable)
        inspect = app.query_one("#inspect", TextArea)
        n_steps = len(app.run_data["steps"])

        # The app mounts and the steps table fills, with the last step selected.
        assert app.status == "browsing"
        assert n_steps >= 3
        assert steps.row_count == n_steps
        last = app.run_data["steps"][-1]["n"]
        assert app.selected == last
        assert f"step        {last}" in vars_text(app) or f"step {last}" in " ".join(
            vars_text(app).split())
        assert ctx.row_count > 0

        # Moving the cursor up updates the Variables and Context panes.
        before_rows = ctx.row_count
        await pilot.press("up")
        await pilot.pause()
        prev = app.run_data["steps"][-2]["n"]
        assert app.selected == prev
        assert f"step {prev}" in " ".join(vars_text(app).split())
        assert ctx.border_title.startswith(f"Context sent at step {prev}")
        assert ctx.row_count <= before_rows

        # Highlighting a context row fills the Inspect pane.
        ctx.focus()
        await pilot.pause()
        ctx.move_cursor(row=ctx.row_count - 1)
        await pilot.pause()
        item = app.items[ctx.row_count - 1]
        assert inspect.border_title.startswith(f"Inspect · {item[2]}")
        assert inspect.text == (item[4][:200_000] or "(empty)")
        ctx.move_cursor(row=0)
        await pilot.pause()
        assert "system prompt" in inspect.border_title

        # 'b' opens the breakpoint modal and a valid expression is added.
        steps.focus()
        await pilot.press("b")
        await pilot.pause()
        assert isinstance(app.screen, debugger.AskScreen)
        app.screen.query_one(Input).value = "delta > 100"
        await pilot.press("enter")
        await pilot.pause()
        assert not isinstance(app.screen, debugger.AskScreen)
        assert app.breakpoints == ["delta > 100"]
        assert "1 breakpoint(s)" in str(app.query_one("#status", Static).content)

        # A bad expression is refused.
        await pilot.press("b")
        await pilot.pause()
        app.screen.query_one(Input).value = "delta >"
        await pilot.press("enter")
        await pilot.pause()
        assert app.breakpoints == ["delta > 100"]

        # Escape cancels the modal without adding anything.
        await pilot.press("b")
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, debugger.AskScreen)
        assert app.breakpoints == ["delta > 100"]

        # 'x' clears the breakpoints.
        await pilot.press("x")
        await pilot.pause()
        assert app.breakpoints == []

        await pilot.press("q")
        await pilot.pause()


@pytest.mark.parametrize("path", SESSIONS)
def test_browse_session(path):
    asyncio.run(browse(path))


def test_breakpoint_hits():
    args = debugger.parse_args(["--session", str(FIXTURE), "--break", 'tool == "Bash"',
                                "--break", "result > 3000"])
    app = debugger.Debugger(args)
    app.transcript = FIXTURE
    app.reload()
    s = app.run_data["steps"][0]
    assert app.hit(app.bp_vars(s, tool="Bash")) == 'breakpoint: tool == "Bash"'
    assert app.hit(app.bp_vars(s, tool="Read")) is None
    # Result breakpoints only count after the tool ran.
    assert app.hit(app.bp_vars(s, tool="Read", result=5000), only_result=True) == \
        "breakpoint: result > 3000"
    assert app.hit(app.bp_vars(s, tool="Read", result=10), only_result=True) is None


def test_context_items_fixture():
    run = dp.parse(dp.load_events(FIXTURE))
    dp.analyse(run, 1.0)
    items = debugger.context_items(run, run["steps"][2])
    kinds = [kind for _at, kind, *_ in items]
    assert kinds[0] == "fixed"
    assert "tool" in kinds and "model" in kinds
    # The fixed part plus everything added should roughly add up to the context.
    assert items[0][3] > 0


def test_parse_args_rejects_bad_break():
    with pytest.raises(SystemExit):
        debugger.parse_args(["--break", "delta >", "hello"])


def test_hook_timeout_is_long():
    # The default SDK hook timeout (60 s) would let a paused tool run on its own.
    assert debugger.HOOK_TIMEOUT >= 3600


def test_stream_events_make_steps():
    # Live mode builds steps from SDK messages, since the session log lags.
    from claude_agent_sdk import (
        AssistantMessage,
        TextBlock,
        ToolResultBlock,
        ToolUseBlock,
        UserMessage,
    )

    usage = {"input_tokens": 5, "cache_creation_input_tokens": 1000,
             "cache_read_input_tokens": 0, "output_tokens": 20}
    msgs = [
        AssistantMessage(content=[ToolUseBlock(id="toolu_a", name="Bash", input={"command": "ls"})],
                         model="claude-haiku-4-5", message_id="msg_a", usage=usage),
        UserMessage(content=[ToolResultBlock(tool_use_id="toolu_a", content="hello.txt")]),
        AssistantMessage(content=[TextBlock(text="done")], model="claude-haiku-4-5",
                         message_id="msg_b", usage={**usage, "cache_read_input_tokens": 1000}),
    ]
    events = [e for e in map(debugger.stream_event, msgs) if e]
    run = dp.parse(events, "list the files")
    assert [s["n"] for s in run["steps"]] == [1, 2]
    assert run["steps"][0]["blocks"][0]["id"] == "toolu_a"
    assert run["labels"]["toolu_a"] == "Bash(ls)"
    assert any(kind == "tool" and text == "hello.txt"
               for kind, _label, _tok, text in run["steps"][1]["fed"])


def test_server_blocks_keep_their_content():
    # Two server-side searches in one message must stay two blocks.
    from claude_agent_sdk import ServerToolResultBlock, ServerToolUseBlock

    a = debugger.block_dict(ServerToolUseBlock(id="srv_1", name="web_search",
                                               input={"query": "one"}))
    b = debugger.block_dict(ServerToolUseBlock(id="srv_2", name="web_search",
                                               input={"query": "two"}))
    assert a == {"type": "server_tool_use", "id": "srv_1", "name": "web_search",
                 "input": {"query": "one"}}
    assert a != b
    r = debugger.block_dict(ServerToolResultBlock(tool_use_id="srv_1", content={"x": 1}))
    assert r["type"] == "advisor_tool_result" and r["content"] == {"x": 1}
    events = [{"type": "assistant", "parent_tool_use_id": None,
               "message": {"id": "m1", "model": "m", "usage": {}, "content": [blk]}}
              for blk in (a, b)]
    assert len(dp.parse(events)["steps"][0]["blocks"]) == 2


def test_unknown_block_keeps_fields():
    import dataclasses

    @dataclasses.dataclass
    class NewBlock:
        text: str

    assert debugger.block_dict(NewBlock("a")) != debugger.block_dict(NewBlock("b"))


def test_uses_result():
    assert debugger.uses_result("result > 3000")
    assert not debugger.uses_result('tool == "result_x"')
    assert not debugger.uses_result("result_x > 1")
    assert not debugger.uses_result("delta >")


async def queued_pauses():
    """Parallel tool calls wait on the pause lock; 'c' at the first one lets all go."""
    app = debugger.Debugger(debugger.parse_args(["--session", str(FIXTURE)]))
    async with app.run_test(size=(160, 50)) as pilot:
        await pilot.pause()
        s = app.run_data["steps"][-1]
        rings = []
        app.bell = lambda: rings.append(1)

        def why():
            return "step" if app.mode == "step" else app.hit(app.bp_vars(s, tool="Read"))

        tasks = [asyncio.create_task(app.pause("before", why, "Read", {}, s)) for _ in range(3)]
        await pilot.pause()
        assert app.paused and "step" in app.paused["reason"]
        await pilot.press("c")
        results = await asyncio.wait_for(asyncio.gather(*tasks), 5)
        assert [k for k, _ in results] == ["go", "go", "go"]
        assert len(rings) == 1  # only the first call stopped
        assert app.paused is None

        # A plain text reason still always pauses (calls that need permission).
        task = asyncio.create_task(app.pause("before", "needs permission", "Bash", {}, s))
        await pilot.pause()
        assert app.paused and app.paused["reason"] == "needs permission"
        await pilot.press("c")
        assert (await asyncio.wait_for(task, 5))[0] == "go"
        await pilot.press("q")


def test_queued_pauses_recheck_mode():
    asyncio.run(queued_pauses())


async def time_travel():
    app = debugger.Debugger(debugger.parse_args(["--session", str(FIXTURE)]))
    async with app.run_test(size=(160, 50)) as pilot:
        await pilot.pause()
        steps = app.run_data["steps"]
        last = steps[-1]["n"]
        await pilot.press("up")
        await pilot.pause()
        assert app.selected == last - 1
        # Keys that refresh the view must not pull the user back to the end.
        for key in ("x", "n", "c"):
            await pilot.press(key)
            await pilot.pause()
            assert app.selected == last - 1, key
        # A new step does not move a user who is looking at an older step...
        steps.append({**steps[-1], "n": last + 1})
        app.refresh_view()
        await pilot.pause()
        assert app.selected == last - 1
        # ...but it is followed by a user who is on the last step.
        await pilot.press("down", "down")
        await pilot.pause()
        assert app.selected == last + 1
        steps.append({**steps[-1], "n": last + 2})
        app.refresh_view()
        await pilot.pause()
        assert app.selected == last + 2
        await pilot.press("q")


def test_time_travel_is_not_undone_by_refresh():
    asyncio.run(time_travel())
