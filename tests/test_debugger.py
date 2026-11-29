"""Headless UI tests for skills/debug-prompt/debugger.py (browse mode, no live calls).

Run:
  uv run --with claude-agent-sdk==0.2.175 --with textual==8.2.8 --with pytest==9.2.0 \
    pytest tests/test_debugger.py -q

The browse test runs on a small hand-made session log in tests/fixtures. To also
try one of your own logs, name it in $DEBUGGER_SESSION. Nothing reads
~/.claude/projects by itself: the tests use fake data only.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SKILL = ROOT / "skills" / "debug-prompt"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "debugger_session.jsonl"
sys.dont_write_bytecode = True  # keep the skill folder free of __pycache__
sys.path.insert(0, str(SKILL))

import debug_prompt as dp  # noqa: E402
import debugger  # noqa: E402
from textual.widgets import DataTable, Input, Static, TextArea  # noqa: E402


OWN_LOG = os.environ.get("DEBUGGER_SESSION")
SESSIONS = [
    pytest.param(FIXTURE, id="fixture"),
    pytest.param(OWN_LOG and Path(OWN_LOG).expanduser(), id="own-log",
                 marks=pytest.mark.skipif(not OWN_LOG, reason="DEBUGGER_SESSION is not set")),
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

        # Browse mode has no run, so the footer hides the keys that drive one.
        shown = {b.binding.action for b in app.screen.active_bindings.values()}
        assert "add_break" in shown
        assert not shown & {"step", "cont", "skip", "edit"}

        # Moving the cursor up updates the Variables and Context panes.
        before_rows = ctx.row_count
        await pilot.press("up")
        await pilot.pause()
        prev = app.run_data["steps"][-2]["n"]
        assert app.selected == prev
        assert f"step {prev}" in " ".join(vars_text(app).split())
        left = app.run_data["steps"][-2]["reads_left"]
        assert f"read by {left} call(s) in this thread, this one included" in " ".join(
            vars_text(app).split())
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


def test_context_items_show_what_is_not_in_the_log():
    # As in the text report: growth the log does not explain gets its own row.
    run = dp.parse(dp.load_events(FIXTURE))
    dp.analyse(run, 1.0)
    s2, s3 = run["steps"][1], run["steps"][2]
    assert s2["unexplained"] < 0 < s3["unexplained"]
    hidden = [x for x in debugger.context_items(run, s3) if x[1] == "hidden"]
    assert [(at, tok) for at, _kind, _label, tok, _text in hidden] == [(3, s3["unexplained"])]
    assert not [x for x in debugger.context_items(run, s2) if x[1] == "hidden"]


def test_context_items_show_what_was_removed():
    # When the context grew by less than the log shows, a 'removed' row takes it off,
    # so the rows add up to the context of the step and not to more.
    run = dp.parse(dp.load_events(FIXTURE))
    dp.analyse(run, 1.0)
    s2 = run["steps"][1]
    items = debugger.context_items(run, s2)
    removed = [x for x in items if x[1] == "removed"]
    assert [(at, tok) for at, _kind, _label, tok, _text in removed] == [(2, s2["unexplained"])]
    assert sum(x[3] for x in items) == s2["ctx"]


def test_parse_args_rejects_bad_break():
    with pytest.raises(SystemExit):
        debugger.parse_args(["--break", "delta >", "hello"])


def test_breakpoint_with_an_unknown_name_is_refused():
    assert debugger.break_error('tool == "Bash"') is None
    assert debugger.break_error('tool.startswith("B") and result > 1') is None
    assert "unknown name Bash" in debugger.break_error("tool == Bash")
    assert "unknown name tokens" in debugger.break_error("tokens > 5000")
    assert "bad expression" in debugger.break_error("delta >")
    with pytest.raises(SystemExit):
        debugger.parse_args(["--break", "tokens > 5000", "hello"])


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


def test_a_breakpoint_on_result_only_hits_after_the_tool():
    app = debugger.Debugger(debugger.parse_args(["--session", str(FIXTURE)]))
    app.breakpoints = ["result > 1"]
    env = app.bp_vars(None, tool="Read", result=5)
    assert app.hit(app.bp_vars(None, tool="Read")) is None  # before the tool: result unknown
    assert app.hit(env, only_result=True) == "breakpoint: result > 1"
    app.breakpoints = ["tool == 'Read'"]
    assert app.hit(env) == "breakpoint: tool == 'Read'"
    assert app.hit(env, only_result=True) is None


def test_a_call_whose_step_has_not_arrived_uses_no_other_step():
    """A late stream must not give a breakpoint the numbers of an older step."""
    app = debugger.Debugger(debugger.parse_args(["--session", str(FIXTURE)]))
    app.transcript = FIXTURE
    app.reload()
    assert app.run_data["steps"]
    assert app.step_for_tool("not-in-the-stream-yet") is None
    env = app.bp_vars(app.step_for_tool("not-in-the-stream-yet"), tool="Read", result=5)
    for expr in ("delta >= 0", "ctx >= 0", "step >= 0", "not miss", "thread == ''"):
        app.breakpoints = [expr]
        assert app.hit(env) is None, expr
    app.breakpoints = ["tool == 'Read' and result > 1"]
    assert app.hit(env, only_result=True) == "breakpoint: tool == 'Read' and result > 1"


def test_a_breakpoint_that_reads_an_unknown_value_does_not_hit():
    """Any part that reads `result` before the tool, or `cost` with no price, means no
    hit, even when a known part would decide on its own."""
    app = debugger.Debugger(debugger.parse_args(["--session", str(FIXTURE)]))
    errors = []
    app.notify = lambda text, **_: errors.append(text)
    s = {"n": 3, "ctx": 100, "delta": 6000, "usage": {}, "warn": [], "thread": None,
         "cost": None}
    before = app.bp_vars(s, tool="Bash")
    for expr in ("not result > 3000", "result is not None", "step >= 0 or result > 3000",
                 "delta > 5000 or result > 3000", "ctx > 0 if tool == 'Bash' else result > 5",
                 "not (result > 3000 or step > 5)", "ctx > 0 if result > 5 else ctx > 0",
                 "result > 3000 or out / delta > 2", "cost > 1 or ctx > 0"):
        app.breakpoints = [expr]
        assert app.hit(before) is None, expr
    assert errors == []


def test_after_the_tool_the_whole_breakpoint_decides():
    app = debugger.Debugger(debugger.parse_args(["--session", str(FIXTURE)]))
    s = {"n": 3, "ctx": 100, "delta": 6000, "usage": {}, "warn": [], "thread": None,
         "cost": None}
    for expr, size, hits in (("not result > 3000", 10, True), ("not result > 3000", 5000, False),
                             ("delta > 5000 or result > 3000", 10, True),
                             ("delta < 0 or result > 3000", 10, False),
                             ("delta < 0 or result > 3000", 5000, True),
                             ("ctx > 0 if result > 5 else ctx < 0", 1, False),
                             ("ctx > 0 if result > 5 else ctx < 0", 9, True)):
        app.breakpoints = [expr]
        got = app.hit(app.bp_vars(s, tool="Read", result=size), only_result=True)
        assert got == ("breakpoint: " + expr if hits else None), (expr, size)
    # cost is still unknown after the tool, so a breakpoint that reads it waits.
    app.breakpoints = ["cost > 1 or result > 5"]
    assert app.hit(app.bp_vars(s, tool="Read", result=6000), only_result=True) is None


def test_a_breakpoint_with_no_result_is_checked_only_before_the_tool():
    app = debugger.Debugger(debugger.parse_args(["--session", str(FIXTURE)]))
    s = {"n": 3, "ctx": 100, "delta": 6000, "usage": {}, "warn": [], "thread": None,
         "cost": None}
    app.breakpoints = ["delta > 5000", "delta < 0 or result > 3000"]
    assert app.hit(app.bp_vars(s, tool="Read")) == "breakpoint: delta > 5000"
    assert app.hit(app.bp_vars(s, tool="Read", result=10), only_result=True) is None
    assert app.hit(app.bp_vars(s, tool="Read", result=5000), only_result=True) == \
        "breakpoint: delta < 0 or result > 3000"


def test_an_error_in_a_breakpoint_is_reported():
    app = debugger.Debugger(debugger.parse_args(["--session", str(FIXTURE)]))
    errors = []
    app.notify = lambda text, **_: errors.append(text)
    s = {"n": 3, "ctx": 100, "delta": 0, "usage": {"output_tokens": 50}, "warn": [],
         "thread": None, "cost": None}
    app.breakpoints = ["result > 3000 or out / delta > 2"]
    assert app.hit(app.bp_vars(s, tool="Read", result=9000), only_result=True) \
        == "breakpoint: result > 3000 or out / delta > 2"
    assert errors == []
    app.hit(app.bp_vars(s, tool="Read", result=10), only_result=True)
    assert len(errors) == 1 and "division by zero" in errors[0]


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
        app.action_cont()  # browse mode hides the 'c' key, as it has no run
        results = await asyncio.wait_for(asyncio.gather(*tasks), 5)
        # Only the first call was seen by the user.
        assert [k for k, _ in results] == ["go", "none", "none"]
        assert len(rings) == 1  # only the first call stopped
        assert app.paused is None

        # A plain text reason still always pauses (calls that need permission).
        task = asyncio.create_task(app.pause("before", "needs permission", "Bash", {}, s))
        await pilot.pause()
        assert app.paused and app.paused["reason"] == "needs permission"
        app.action_cont()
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


# ---- the approval paths, with a fake SDK client


def live_app(*flags):
    return debugger.Debugger(debugger.parse_args([*flags, "say done"]))


class FakeClient:
    """Stands in for ClaudeSDKClient: records the options and plays a list of messages."""

    options = None
    messages = []
    connect_error = None

    def __init__(self, options=None):
        FakeClient.options = options

    async def __aenter__(self):
        if FakeClient.connect_error:
            raise FakeClient.connect_error
        return self

    async def __aexit__(self, *_exc):
        return False

    async def query(self, _prompt):
        return None

    async def interrupt(self):
        return None

    async def receive_messages(self):
        for m in FakeClient.messages:
            yield m


def result_message(is_error, text, subtype="success"):
    from claude_agent_sdk import ResultMessage

    return ResultMessage(subtype=subtype, duration_ms=1, duration_api_ms=1, is_error=is_error,
                         num_turns=1, session_id="s1", total_cost_usd=0.0, result=text)


async def run_drive(monkeypatch, messages=(), connect_error=None, flags=()):
    """Run the real drive() with the fake client; returns the status text on screen."""
    monkeypatch.setattr(debugger, "ClaudeSDKClient", FakeClient)
    FakeClient.messages, FakeClient.connect_error = list(messages), connect_error
    app = live_app(*flags)
    async with app.run_test(size=(160, 50)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.pause()
        status = str(app.query_one("#status", Static).content)
        await pilot.press("q")
    return status


def test_hook_timeout_reaches_the_sdk(monkeypatch):
    # The default SDK hook timeout (60 s) would let a paused tool run on its own.
    asyncio.run(run_drive(monkeypatch))
    hooks = FakeClient.options.hooks
    assert debugger.HOOK_TIMEOUT >= 3600
    assert hooks["PreToolUse"][0].timeout == debugger.HOOK_TIMEOUT
    assert hooks["PostToolUse"][0].timeout == debugger.HOOK_TIMEOUT


def test_the_write_tools_are_blocked_by_default(monkeypatch):
    asyncio.run(run_drive(monkeypatch))
    assert FakeClient.options.disallowed_tools == ["Edit", "Write", "NotebookEdit"]


def test_allow_writes_lifts_the_block(monkeypatch):
    asyncio.run(run_drive(monkeypatch, flags=["--allow-writes"]))
    assert FakeClient.options.disallowed_tools == []


def live_messages():
    """A stream with a placeholder output count, and a result with real totals."""
    from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock

    usage = {"input_tokens": 5, "cache_creation_input_tokens": 1000,
             "cache_read_input_tokens": 0, "output_tokens": 1}
    text = AssistantMessage(content=[TextBlock(text="x" * 400)], model="claude-haiku-4-5",
                            message_id="m1", usage=usage)

    def result(input_tokens):
        return ResultMessage(
            subtype="success", duration_ms=1, duration_api_ms=1, is_error=False, num_turns=1,
            session_id="s1", total_cost_usd=0.01, result="done",
            model_usage={"claude-haiku-4-5": {
                "inputTokens": input_tokens, "cacheCreationInputTokens": 1000,
                "cacheReadInputTokens": 0, "outputTokens": 300, "costUSD": 0.01}})

    return text, result


async def screen_of_run(monkeypatch, messages, flags=()):
    """The output and cost cells of the steps table, and the Variables pane, after a run."""
    monkeypatch.setattr(debugger, "ClaudeSDKClient", FakeClient)
    FakeClient.messages, FakeClient.connect_error = list(messages), None
    app = live_app(*flags)
    async with app.run_test(size=(160, 50)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.pause()
        table = app.query_one("#steps", DataTable)
        row = table.get_row_at(0)
        out = vars_text(app)
        await pilot.press("q")
    return row[6], row[7], out


def test_an_estimated_output_has_the_mark(monkeypatch):
    # A hidden call: modelUsage holds more input than the steps, so the estimate stays.
    text, result = live_messages()
    out, cost, pane = asyncio.run(screen_of_run(monkeypatch, [text, result(1478)]))
    assert out == "~100"
    assert cost.startswith("~$")
    assert "~100  (estimate)" in pane


def test_an_estimate_with_no_price_marks_only_the_output(monkeypatch):
    text, _ = live_messages()
    out, cost, _pane = asyncio.run(screen_of_run(monkeypatch, [text]))
    assert out == "~100"
    assert cost == "—"


def test_a_count_from_the_real_total_is_still_marked(monkeypatch):
    # The run's total is real, but its split over the steps is an estimate.
    text, result = live_messages()
    out, cost, pane = asyncio.run(screen_of_run(monkeypatch, [text, result(5)]))
    assert out == "~300"
    assert cost.startswith("~$")
    assert "~300  (estimate)" in pane


def assistant(mid, parent=None):
    from claude_agent_sdk import AssistantMessage, TextBlock

    usage = {"input_tokens": 5, "cache_creation_input_tokens": 10,
             "cache_read_input_tokens": 0, "output_tokens": 1}
    return AssistantMessage(content=[TextBlock(text="x")], model="claude-haiku-4-5",
                            message_id=mid, usage=usage, parent_tool_use_id=parent)


def task_started(task_id="t1"):
    from claude_agent_sdk import TaskStartedMessage

    return TaskStartedMessage(subtype="task_started", data={}, task_id=task_id, description="d",
                              uuid="u", session_id="s1")


def task_done(task_id="t1", status="completed"):
    from claude_agent_sdk import TaskNotificationMessage

    return TaskNotificationMessage(subtype="task_notification", data={}, task_id=task_id,
                                   status=status, output_file="", summary="", uuid="u",
                                   session_id="s1")


def task_updated(task_id="t1", status="killed"):
    from claude_agent_sdk import TaskUpdatedMessage

    return TaskUpdatedMessage(subtype="task_updated", data={}, task_id=task_id,
                              patch={"status": status}, status=status)


def state(name):
    """What the CLI sends when CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS is set."""
    from claude_agent_sdk import SystemMessage

    return SystemMessage(subtype="session_state_changed", data={"state": name})


class NeverEnds(FakeClient):
    """Like the real client: the stream stays open after the last message."""

    gate = None
    played = []

    async def receive_messages(self):
        for m in FakeClient.messages:
            if m == "gate":
                await NeverEnds.gate.wait()
                continue
            NeverEnds.played.append(m)
            yield m
        await asyncio.Event().wait()


def run_never_ends(monkeypatch, messages, body=None):
    monkeypatch.setattr(debugger, "ClaudeSDKClient", NeverEnds)
    FakeClient.messages, FakeClient.connect_error = list(messages), None
    NeverEnds.played = []

    async def go():
        NeverEnds.gate = asyncio.Event()
        app = live_app()
        async with app.run_test(size=(160, 50)) as pilot:
            if body:
                await body(app, pilot)
            NeverEnds.gate.set()
            await asyncio.wait_for(app.workers.wait_for_complete(), 10)
            await pilot.pause()
            ans = app.status, len(app.run_data["steps"]), vars_text(app)
            await pilot.press("q")
        return ans

    return asyncio.run(go())


def test_steps_after_the_first_result_are_kept(monkeypatch):
    # As in a live run with a background subagent: it ends after the main reply.
    def result(cost, turns):
        m = result_message(False, "done")
        m.total_cost_usd, m.num_turns, m.duration_ms = cost, turns, 1000
        return m

    status, steps, pane = run_never_ends(monkeypatch, [
        task_started(), assistant("m1"), result(0.01, 2), assistant("s1", parent="t"),
        task_done(), assistant("m2"), result(0.02, 3)])
    assert status == "finished"
    assert steps == 3
    assert "$0.020 · 2.0s · 5 turns" in " ".join(pane.split())


def test_a_run_with_no_task_ends_at_its_result(monkeypatch):
    # No wait for silence, and nothing after the result is read.
    status, steps, _ = run_never_ends(monkeypatch, [
        assistant("m1"), result_message(False, "done"), assistant("m2")])
    assert status == "finished"
    assert steps == 1


async def still_waiting(app, _pilot):
    """A silence longer than the poll of run_messages must not end the run."""
    await asyncio.sleep(1.3)
    assert app.status == "waiting for background work"
    assert app.workers._workers  # drive() has not ended


@pytest.mark.parametrize("end", [
    task_done(status="completed"), task_done(status="failed"), task_done(status="stopped"),
    task_updated(status="completed"), task_updated(status="failed"), task_updated(status="killed"),
], ids=lambda m: f"{type(m).__name__}-{m.status}")
def test_with_no_state_a_task_that_is_still_open_keeps_the_run_going(monkeypatch, end):
    # A CLI that reports no state: the end of a task can come in either message, and the
    # result after it is the end of the run. With the task still open it would wait for ever.
    status, steps, _ = run_never_ends(monkeypatch, [
        task_started(), assistant("m1"), result_message(False, "done"), "gate",
        assistant("s1", parent="t"), end, assistant("m2"), result_message(False, "done")],
        still_waiting)
    assert status == "finished"
    assert steps == 3


def test_with_no_state_the_end_of_a_task_alone_does_not_end_the_run(monkeypatch):
    # The follow-up turn comes after the end of the task, as in a live run.
    status, steps, _ = run_never_ends(monkeypatch, [
        task_started(), assistant("m1"), result_message(False, "done"), task_done(), "gate",
        assistant("m2"), result_message(False, "done")], still_waiting)
    assert status == "finished"
    assert steps == 2


def test_a_status_that_is_not_the_end_keeps_the_task_open(monkeypatch):
    # If "running" counted as the end, the second result would end the run too early.
    status, steps, _ = run_never_ends(monkeypatch, [
        task_started(), assistant("m1"), task_updated(status="running"),
        result_message(False, "done"), assistant("m2"), task_updated(status="completed"),
        result_message(False, "done")])
    assert status == "finished"
    assert steps == 2


def test_the_cli_is_asked_to_report_its_state(monkeypatch):
    # With no state from the CLI, a slow follow-up turn would be lost.
    asyncio.run(run_drive(monkeypatch))
    assert FakeClient.options.env["CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS"] == "1"


def test_a_slow_follow_up_turn_is_not_lost(monkeypatch):
    # The task has ended and a result has come, but the CLI still owes a turn.
    status, steps, _ = run_never_ends(monkeypatch, [
        state("running"), task_started(), assistant("m1"), task_done(),
        result_message(False, "done"), "gate", assistant("m2"),
        result_message(False, "done"), state("idle")], still_waiting)
    assert status == "finished"
    assert steps == 2


def test_idle_ends_the_run_at_once(monkeypatch):
    status, steps, _ = run_never_ends(monkeypatch, [
        state("running"), assistant("m1"), result_message(False, "done"), state("idle"),
        assistant("never")])
    assert status == "finished"
    assert steps == 1


def test_idle_just_before_the_result_ends_the_run(monkeypatch):
    status, steps, _ = run_never_ends(monkeypatch, [
        state("running"), assistant("m1"), state("idle"), result_message(False, "done"),
        assistant("never")])
    assert status == "finished"
    assert steps == 1


def test_idle_ends_the_run_with_a_background_bash_still_open(monkeypatch):
    # A server started in the background may never end. The CLI owes no turn for it.
    status, steps, _ = run_never_ends(monkeypatch, [
        state("running"), task_started(), assistant("m1"), result_message(False, "done"),
        state("idle")])
    assert status == "finished"
    assert steps == 1


def test_a_state_of_running_after_a_result_does_not_end_the_run(monkeypatch):
    status, _, _ = run_never_ends(monkeypatch, [
        state("running"), assistant("m1"), result_message(False, "done"), "gate",
        state("idle")], still_waiting)
    assert status == "finished"


def test_a_pause_that_starts_during_the_wait_holds_the_run_open(monkeypatch):
    # The pause starts after the result, and the CLI says idle during it. Only the answer
    # of the user may end the run.
    async def body(app, pilot):
        await asyncio.sleep(0.1)
        task = asyncio.create_task(app.pause("before", "needs permission", "Bash", {}, None))
        await pilot.pause()
        NeverEnds.gate.set()
        await asyncio.sleep(1.3)
        assert app.paused and app.workers._workers
        await pilot.press("c")
        await task

    status, steps, _ = run_never_ends(monkeypatch, [
        state("running"), task_started(), assistant("m1"), task_done(),
        result_message(False, "done"), "gate", state("idle")], body)
    assert status == "finished"
    assert steps == 1


def test_with_no_state_a_pause_holds_the_run_open(monkeypatch):
    async def body(app, pilot):
        await asyncio.sleep(0.1)
        task = asyncio.create_task(app.pause("before", "needs permission", "Bash", {}, None))
        await pilot.pause()
        NeverEnds.gate.set()
        await asyncio.sleep(1.3)
        assert app.paused and app.workers._workers
        await pilot.press("c")
        await task

    status, steps, _ = run_never_ends(monkeypatch, [
        task_started(), assistant("m1"), task_done(), "gate",
        result_message(False, "done")], body)
    assert status == "finished"
    assert steps == 1


def test_the_real_last_count_comes_from_the_live_result(monkeypatch):
    # The usage of the result event must reach the report code.
    text, result = live_messages()
    last = result(5)
    last.usage = {"iterations": [{"input_tokens": 5, "cache_creation_input_tokens": 1000,
                                  "cache_read_input_tokens": 0, "output_tokens": 77}]}
    out, _cost, _pane = asyncio.run(screen_of_run(monkeypatch, [text, last]))
    assert out == "77"


def test_max_turns_of_0_is_refused():
    with pytest.raises(SystemExit):
        debugger.parse_args(["--max-turns", "0", "say done"])


def test_an_out_breakpoint_warns_in_a_live_run():
    seen = []

    async def body(app, _hooks, _pilot):
        seen.extend(n.message for n in app._notifications)

    asyncio.run(with_hooks(body, "--break", "out > 50"))
    assert debugger.OUT_WARNING in seen
    seen.clear()
    asyncio.run(with_hooks(body, "--break", "delta > 1"))
    assert debugger.OUT_WARNING not in seen


def test_a_failed_run_is_not_shown_as_finished(monkeypatch):
    status = asyncio.run(run_drive(monkeypatch, [result_message(True, "Not logged in")]))
    assert status.startswith("failed: Not logged in")


def test_a_good_run_is_shown_as_finished(monkeypatch):
    status = asyncio.run(run_drive(monkeypatch, [result_message(False, "done")]))
    assert status.startswith("finished")


def test_a_stream_that_ends_with_no_result_is_not_shown_as_finished(monkeypatch):
    status = asyncio.run(run_drive(monkeypatch, [assistant("m1")]))
    assert status.startswith("stopped: the run ended with no result")


def test_a_later_good_result_does_not_hide_a_failed_one(monkeypatch):
    status = asyncio.run(run_drive(monkeypatch, [
        task_started(), assistant("m1"), result_message(True, "hit the turn limit"), task_done(),
        result_message(False, "done")]))
    assert status.startswith("failed: hit the turn limit")


def test_a_prompt_from_stdin_with_bad_bytes_does_not_crash(monkeypatch):
    import io

    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(b"bad \xff prompt")))
    monkeypatch.setattr(debugger, "keys_from_terminal", lambda: None)
    assert debugger.parse_args([]).prompt == "bad \ufffd prompt"


def test_a_piped_prompt_moves_the_keys_to_the_terminal(monkeypatch):
    # Textual reads keys from fd 0. After a piped prompt that is at its end, and no key works.
    import io

    calls = []
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(b"say done")))
    monkeypatch.setattr(debugger.os, "open", lambda path, _flags: calls.append(path) or 42)
    monkeypatch.setattr(debugger.os, "dup2", lambda a, b: calls.append((a, b)))
    monkeypatch.setattr(debugger.os, "close", lambda fd: calls.append(("close", fd)))
    assert debugger.parse_args([]).prompt == "say done"
    assert calls == ["/dev/tty", (42, 0), ("close", 42)]


def test_a_piped_prompt_with_no_terminal_stops_with_a_message(monkeypatch):
    import io

    def no_tty(_path, _flags):
        raise OSError(6, "Device not configured")

    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(b"say done")))
    monkeypatch.setattr(debugger.os, "open", no_tty)
    with pytest.raises(SystemExit) as e:
        debugger.parse_args([])
    assert "no terminal to read keys from" in str(e.value)


def test_a_closed_stdin_asks_for_a_prompt(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", None)
    with pytest.raises(SystemExit):
        debugger.parse_args([])
    assert "give a prompt" in capsys.readouterr().err


async def drive_app(monkeypatch, messages=(), connect_error=None):
    monkeypatch.setattr(debugger, "ClaudeSDKClient", FakeClient)
    FakeClient.messages, FakeClient.connect_error = list(messages), connect_error
    app = live_app()
    async with app.run_test(size=(160, 50)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.pause()
        await pilot.press("q")
    return app


@pytest.mark.parametrize("messages, error, failed", [
    ([result_message(False, "done")], None, False),
    ([result_message(True, "Not logged in")], None, True),
    ([assistant("m1")], None, True),
    ((), RuntimeError("sdk boom"), True),
], ids=["good", "failed", "no-result", "sdk-error"])
def test_a_run_that_ended_badly_is_marked_failed(monkeypatch, messages, error, failed):
    app = asyncio.run(drive_app(monkeypatch, messages, error))
    assert app.failed is failed


@pytest.mark.parametrize("failed, code", [(False, 0), (True, 1)])
def test_the_exit_code_says_if_the_run_failed(monkeypatch, failed, code):
    class Done:
        return_code = None

        def __init__(self, _args):
            self.failed = failed

        def run(self):
            return None

    monkeypatch.setattr(debugger, "Debugger", Done)
    monkeypatch.setattr(debugger, "parse_args", lambda: None)
    with pytest.raises(SystemExit) as e:
        debugger.main()
    assert e.value.code == code


def test_the_trace_debugger_exits_like_the_real_one(monkeypatch):
    # The test box runs docker/trace_debugger.py in place of debugger.py.
    import runpy

    class Failed:
        return_code = None

        def __init__(self, _args):
            self.failed = True

        def run(self):
            return None

    monkeypatch.setattr(debugger, "Debugger", Failed)
    monkeypatch.setattr(debugger, "parse_args", lambda: None)
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(ROOT / "docker" / "trace_debugger.py"), run_name="__main__")
    assert e.value.code == 1


def test_the_trace_records_the_background_bash_at_each_state(monkeypatch):
    import importlib.util

    from claude_agent_sdk import SystemMessage

    spec = importlib.util.spec_from_file_location("trace_debugger",
                                                  ROOT / "docker" / "trace_debugger.py")
    trace = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trace)
    monkeypatch.setattr(trace, "sleep_alive", lambda: True)
    app = trace.TracedDebugger(debugger.parse_args(["--session", str(FIXTURE)]))
    app.refresh_view = lambda: None  # no screen in this test
    app.on_message(SystemMessage(subtype="session_state_changed", data={"state": "idle"}))
    assert trace.short(app.events[-1]) == {"type": "system", "subtype": "session_state_changed",
                                           "task_id": None, "state": "idle", "sleep_600": True}


def test_a_task_that_never_ends_stops_after_the_quiet_limit(monkeypatch):
    # A CLI with no state, and a task that never reports its end: the SDK stops waiting too.
    monkeypatch.setattr(debugger, "QUIET_LIMIT", 1)
    status, steps, _ = run_never_ends(monkeypatch, [
        task_started(), assistant("m1"), result_message(False, "done")])
    assert status.startswith("stopped: no message for")
    assert steps == 1


def test_time_while_a_call_is_paused_does_not_count_as_quiet(monkeypatch):
    # The user keeps a call paused for longer than the quiet limit after the first result.
    # The run checks for quiet once a second, so the gap after the pause must be longer
    # than that to see a check, and shorter than the limit less one second.
    monkeypatch.setattr(debugger, "QUIET_LIMIT", 3)

    async def body(app, _pilot):
        while not app.result:
            await asyncio.sleep(0.05)
        async with app.pause_lock:
            await asyncio.sleep(5)
        await asyncio.sleep(1.2)  # the tool runs after the pause

    status, steps, _ = run_never_ends(monkeypatch, [
        task_started(), assistant("m1"), result_message(False, "done"), "gate",
        assistant("s1", parent="t"), task_done(), result_message(False, "done")], body)
    assert status == "finished"
    assert steps == 2


def test_a_call_with_no_id_does_not_wait_for_its_step():
    app = live_app()
    app.reload = lambda: None

    async def go():
        loop = asyncio.get_running_loop()
        start = loop.time()
        await app.wait_for_step(None)
        return loop.time() - start

    assert asyncio.run(go()) < 0.5


@pytest.mark.parametrize("text", ["bad [/bar] tag", "[[x]]", "ends with \\"])
def test_an_sdk_error_with_brackets_reaches_the_screen(monkeypatch, text):
    status = asyncio.run(run_drive(monkeypatch, connect_error=RuntimeError(text)))
    assert status.startswith(f"error: {text}")


def test_a_failed_result_is_kept_when_the_sdk_raises_too(monkeypatch):
    class Raises(FakeClient):
        async def receive_messages(self):
            # The open task keeps the run going past the result, so the raise is reached.
            yield task_started()
            yield result_message(True, "Not logged in")
            raise RuntimeError("Command failed with exit code 1")

    monkeypatch.setattr(debugger, "ClaudeSDKClient", Raises)
    FakeClient.messages, FakeClient.connect_error = [], None

    async def go():
        app = live_app()
        async with app.run_test(size=(160, 50)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert app.status == "failed: Not logged in"
            await pilot.press("q")

    asyncio.run(go())


def perm_context(tool_use_id):
    from types import SimpleNamespace

    return SimpleNamespace(tool_use_id=tool_use_id)


class Hooks:
    """Drives pre_tool and can_use_tool of an app with no model behind it."""

    def __init__(self, app, pilot):
        self.app, self.pilot = app, pilot

    async def paused_on(self, command):
        for _ in range(100):
            await self.pilot.pause()
            if self.app.paused and self.app.paused["input"].get("command") == command:
                return
            await asyncio.sleep(0.01)
        raise AssertionError(f"never paused on {command}: {self.app.paused}")

    def pre(self, command, tid):
        data = {"tool_name": "Bash", "tool_input": {"command": command}}
        return asyncio.create_task(self.app.pre_tool(data, tid, None))

    def perm(self, command, tid):
        return asyncio.create_task(
            self.app.can_use_tool("Bash", {"command": command}, perm_context(tid)))


async def with_hooks(body, *flags):
    from unittest import mock

    # drive() would start the real client; the hooks are what these tests are about.
    with mock.patch.object(debugger.Debugger, "drive", new=mock.AsyncMock()):
        app = live_app(*flags)
        async with app.run_test(size=(160, 50)) as pilot:
            await pilot.pause()
            app.wait_for_step = mock.AsyncMock()
            await body(app, Hooks(app, pilot), pilot)
            app.action_clear_breaks()
            await pilot.press("q")


def test_a_call_the_user_saw_does_not_pause_twice():
    from claude_agent_sdk import PermissionResultAllow

    async def body(app, hooks, pilot):
        pre = hooks.pre("touch a", "t1")
        await hooks.paused_on("touch a")
        await pilot.press("n")
        assert await asyncio.wait_for(pre, 5) == {}
        assert "t1" in app.approved
        allow = await asyncio.wait_for(hooks.perm("touch a", "t1"), 5)
        assert isinstance(allow, PermissionResultAllow)
        assert "t1" not in app.approved  # one approval is good for one call

    asyncio.run(with_hooks(body))


def test_a_queued_call_the_user_never_saw_is_not_approved():
    # In step mode 'touch a' pauses and 'rm b' waits behind it. 'c' answers only for
    # 'touch a'; 'rm b' still needs its own answer at the permission check.
    from claude_agent_sdk import PermissionResultDeny

    async def body(app, hooks, pilot):
        first, second = hooks.pre("touch a", "t1"), hooks.pre("rm b", "t2")
        await hooks.paused_on("touch a")
        await pilot.press("c")
        assert await asyncio.wait_for(asyncio.gather(first, second), 5) == [{}, {}]
        assert app.approved == {"t1"}
        perm = hooks.perm("rm b", "t2")
        await hooks.paused_on("rm b")
        assert app.paused["reason"] == "needs permission"
        await pilot.press("s")
        assert isinstance(await asyncio.wait_for(perm, 5), PermissionResultDeny)

    asyncio.run(with_hooks(body))


def test_a_call_with_no_pause_is_not_approved():
    async def body(app, hooks, _pilot):
        assert await asyncio.wait_for(hooks.pre("touch a", "t1"), 5) == {}
        assert app.approved == set()

    asyncio.run(with_hooks(body, "--continue"))


def test_skip_denies_in_the_hook():
    async def body(app, hooks, pilot):
        pre = hooks.pre("touch a", "t1")
        await hooks.paused_on("touch a")
        await pilot.press("s")
        spec = (await asyncio.wait_for(pre, 5))["hookSpecificOutput"]
        assert spec["permissionDecision"] == "deny"
        assert app.approved == set()

    asyncio.run(with_hooks(body))


def test_s_does_nothing_after_the_tool_ran():
    async def body(app, _hooks, pilot):
        task = asyncio.create_task(app.pause("after", "breakpoint", "Read", {}, None))
        await pilot.pause()
        assert app.paused
        await pilot.press("s")
        await pilot.pause()
        assert app.paused and not task.done()
        await pilot.press("n")
        assert (await asyncio.wait_for(task, 5))[0] == "go"

    asyncio.run(with_hooks(body))


def test_quit_while_paused_denies_the_call():
    # Otherwise the paused tool would run, or the hook would wait for ever.
    results = []

    async def body(app, hooks, _pilot):
        pre = hooks.pre("touch a", "t1")
        await hooks.paused_on("touch a")
        await app.action_quit_dbg()
        results.append(await asyncio.wait_for(pre, 5))

    asyncio.run(with_hooks(body))
    assert results[0]["hookSpecificOutput"]["permissionDecision"] == "deny"


def tool_call(tid, command):
    return {"type": "assistant", "parent_tool_use_id": None, "message": {
        "id": "m_" + tid, "model": "m", "usage": {"input_tokens": 1},
        "content": [{"type": "tool_use", "id": tid, "name": "Bash", "input": {"command": command}}]}}


def cell_text(cell):
    """What a table cell shows: the action cell holds markup, so its brackets are escaped."""
    from rich.text import Text

    return Text.from_markup(cell).plain


async def edit_paused_call(app, pilot, text):
    await pilot.press("e")
    await pilot.pause()
    app.screen.query_one(TextArea).load_text(text)
    await pilot.press("ctrl+s")
    await pilot.pause()


def test_the_steps_table_shows_the_edited_input():
    # The stream only ever has the old command, and the user would read back the wrong one.
    async def body(app, hooks, pilot):
        app.events.append(tool_call("t1", "touch old"))
        pre = hooks.pre("touch old", "t1")
        await hooks.paused_on("touch old")
        await edit_paused_call(app, pilot, '{"command": "touch new"}')
        await asyncio.wait_for(pre, 5)
        app.events.append({"type": "user", "parent_tool_use_id": None, "message": {"content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]}})
        app.events.append(tool_call("t2", "touch other"))
        app.reload()
        app.refresh_view()
        await pilot.pause()
        rows = [cell_text(r[-1]) for r in map(app.query_one("#steps", DataTable).get_row_at, range(2))]
        assert "Bash(touch new) [edited]" in rows[0]
        assert "touch old" not in rows[0]
        assert "[edited]" not in rows[1]  # only the call the user changed
        fed = app.run_data["steps"][1]["fed"]
        assert fed[0][1] == "Bash(touch new) [edited]"  # the result, in the Context pane

    asyncio.run(with_hooks(body))


def test_a_permission_edit_shows_in_the_steps_table_too():
    async def body(app, hooks, pilot):
        app.events.append(tool_call("t9", "touch old"))
        perm = hooks.perm("touch old", "t9")
        await hooks.paused_on("touch old")
        await edit_paused_call(app, pilot, '{"command": "touch new"}')
        await asyncio.wait_for(perm, 5)
        await pilot.pause()
        row = app.query_one("#steps", DataTable).get_row_at(0)
        assert "Bash(touch new) [edited]" in cell_text(row[-1])

    asyncio.run(with_hooks(body, "--continue"))


@pytest.mark.parametrize("text", ["null", "[1]", '"text"', "5"])
def test_an_edit_that_is_not_an_object_is_refused(text):
    # null would reach the SDK as "no change", and the old command would run.
    async def body(app, hooks, pilot):
        pre = hooks.pre("touch old", "t1")
        await hooks.paused_on("touch old")
        await edit_paused_call(app, pilot, text)
        assert app.paused and not pre.done()
        assert any("must be a JSON object" in n.message for n in app._notifications)
        await pilot.press("s")
        await asyncio.wait_for(pre, 5)

    asyncio.run(with_hooks(body))


def test_a_failed_interrupt_on_quit_is_reported(monkeypatch, capsys):
    class Stuck(FakeClient):
        async def interrupt(self):
            raise RuntimeError("fake interrupt failure")

    async def go():
        app = live_app()
        async with app.run_test(size=(160, 50)) as pilot:
            await pilot.pause()
            app.client = Stuck()
            await app.action_quit_dbg()
            await pilot.pause()

    from unittest import mock

    with mock.patch.object(debugger.Debugger, "drive", new=mock.AsyncMock()):
        asyncio.run(go())
    assert "could not stop the run while quitting" in capsys.readouterr().err


def test_edit_sends_the_new_input():
    async def body(app, hooks, pilot):
        pre = hooks.pre("touch a", "t1")
        await hooks.paused_on("touch a")
        await pilot.press("e")
        await pilot.pause()
        assert isinstance(app.screen, debugger.EditScreen)
        app.screen.query_one(TextArea).load_text('{"command": "touch b"}')
        await pilot.press("ctrl+s")
        spec = (await asyncio.wait_for(pre, 5))["hookSpecificOutput"]
        assert spec["permissionDecision"] == "allow"
        assert spec["updatedInput"] == {"command": "touch b"}

    asyncio.run(with_hooks(body))


def test_permission_check_pauses_and_edit_changes_the_input():
    from claude_agent_sdk import PermissionResultAllow

    async def body(app, hooks, pilot):
        perm = hooks.perm("touch a", "t9")
        await hooks.paused_on("touch a")
        await pilot.press("e")
        await pilot.pause()
        app.screen.query_one(TextArea).load_text('{"command": "touch b"}')
        await pilot.press("ctrl+s")
        allow = await asyncio.wait_for(perm, 5)
        assert isinstance(allow, PermissionResultAllow)
        assert allow.updated_input == {"command": "touch b"}

    asyncio.run(with_hooks(body, "--continue"))


def test_a_cost_breakpoint_warns_without_a_price():
    seen = []

    async def body(app, _hooks, _pilot):
        seen.extend(n.message for n in app._notifications)

    asyncio.run(with_hooks(body, "--break", "cost > 0.01"))
    assert debugger.COST_WARNING in seen
    seen.clear()
    asyncio.run(with_hooks(body, "--break", "cost > 0.01", "--price-in", "1"))
    assert debugger.COST_WARNING not in seen
    asyncio.run(with_hooks(body, "--break", "delta > 1"))
    assert debugger.COST_WARNING not in seen


def test_an_unknown_cost_hits_no_breakpoint():
    app = live_app()
    step = {"n": 1, "ctx": 10, "delta": 0, "usage": {}, "warn": [], "thread": "main", "cost": None}
    for expr in ("cost < 0.05", "cost > 0.05", "cost == 0", "0.05 > cost", "not cost > 1",
                 "not cost", "not (cost < 0.05)", "cost * 100 > 1",
                 "cost > 1 or not cost > 0.5", "cost is not None"):
        app.breakpoints = [expr]
        assert app.hit(app.bp_vars(step)) is None, expr
    app.breakpoints = ["cost < 0.05"]
    assert app.hit(app.bp_vars({**step, "cost": 0.01})) == "breakpoint: cost < 0.05"
    app.breakpoints = ["cost > 1 or not cost > 0.5"]
    assert app.hit(app.bp_vars({**step, "cost": 0.7})) is None
    assert app.hit(app.bp_vars({**step, "cost": 0.1})) == "breakpoint: cost > 1 or not cost > 0.5"


def test_a_breakpoint_with_result_pauses_only_after_the_tool():
    big = "x" * 20000

    async def body(app, hooks, pilot):
        # Before the tool, result is unknown, so the breakpoint does not pause.
        assert await asyncio.wait_for(hooks.pre("touch a", "t1"), 5) == {}
        data = {"tool_name": "Bash", "tool_input": {"command": "touch a"}, "tool_response": big}
        post = asyncio.create_task(app.post_tool(data, "t1", None))
        for _ in range(100):
            await pilot.pause()
            if app.paused:
                break
        assert app.paused and app.paused["where"] == "after"
        await pilot.press("c")
        await asyncio.wait_for(post, 5)

    asyncio.run(with_hooks(body, "--continue", "--break", 'tool == "Bash" or result > 3000'))


def test_a_refresh_keeps_the_context_row_the_user_reads():
    async def go():
        app = debugger.Debugger(debugger.parse_args(["--session", str(FIXTURE)]))
        async with app.run_test(size=(160, 50)) as pilot:
            await pilot.pause()
            ctx = app.query_one("#context", DataTable)
            assert ctx.row_count > 2
            ctx.focus()
            await pilot.press("down", "down")
            await pilot.pause()
            assert ctx.cursor_row == 2
            title = str(app.query_one("#inspect", TextArea).border_title)
            app.refresh_view()  # as a new message in a live run does
            await pilot.pause()
            assert ctx.cursor_row == 2
            assert str(app.query_one("#inspect", TextArea).border_title) == title
            await pilot.press("q")

    asyncio.run(go())


def test_a_breakpoint_that_fails_is_reported_once():
    async def body(app, _hooks, pilot):
        app.breakpoints.append("tool > 5")  # compares text with a number
        env = app.bp_vars(None, tool="Bash")
        assert app.hit(env) is None and app.hit(env) is None
        await pilot.pause()
        assert sum("failed" in n.message for n in app._notifications) == 1

    asyncio.run(with_hooks(body))


# ---- text with brackets must never kill the app


MARKUP_LOG = {"type": "assistant", "message": {
    "id": "m1", "model": "fake[1m]", "usage": {"input_tokens": 10},
    "content": [{"type": "tool_use", "id": "t1", "name": "Grep", "input": {"pattern": "foo[/bar]"}}]}}
MARKUP_RESULT = {"type": "user", "message": {"content": [
    {"type": "tool_result", "tool_use_id": "t1", "content": "[[x]] and [/] text"}]}}
MARKUP_NEXT = {"type": "assistant", "message": {
    "id": "m2", "model": "fake[1m]", "usage": {"input_tokens": 20},
    "content": [{"type": "text", "text": "done [/]"}]}}


def test_tool_labels_with_brackets_do_not_kill_the_app(tmp_path):
    log = tmp_path / "markup.jsonl"
    log.write_text("".join(json.dumps(e) + "\n" for e in (MARKUP_LOG, MARKUP_RESULT, MARKUP_NEXT)))

    async def go():
        app = debugger.Debugger(debugger.parse_args(["--session", str(log)]))
        async with app.run_test(size=(160, 50)) as pilot:
            await pilot.pause()
            ctx = app.query_one("#context", DataTable)
            ctx.focus()
            for row in range(ctx.row_count):
                ctx.move_cursor(row=row)
                await pilot.pause()
            ctx.move_cursor(row=[x[1] for x in app.items].index("tool"))
            await pilot.pause()
            # The getter gives the markup form; the plain text is what the user sees.
            assert "Grep(foo[/bar])" in app.query_one("#inspect", TextArea)._border_title.plain
            await pilot.press("q")

    asyncio.run(go())


def test_half_of_an_emoji_shows_as_a_question_mark(tmp_path):
    # As text, '\ud83d' takes 6 cells where the table counts 1, so the row would run too wide.
    log = tmp_path / "emoji.jsonl"
    cut = {"type": "assistant", "message": {"id": "cut", "usage": {}, "content": [
        {"type": "text", "text": "cut \ud83d here"}]}}
    log.write_text(json.dumps(cut) + "\n" + FIXTURE.read_text())
    assert "\\ud83d" in log.read_text()

    async def go():
        app = debugger.Debugger(debugger.parse_args(["--session", str(log)]))
        async with app.run_test(size=(160, 50)) as pilot:
            await pilot.pause()
            row = app.query_one("#steps", DataTable).get_row_at(0)
            assert "cut ? here" in cell_text(row[-1])
            await pilot.press("q")

    asyncio.run(go())


def test_half_of_an_emoji_in_a_live_message_shows_as_a_question_mark():
    app = live_app()
    app.refresh_view = lambda: None  # no screen in this test
    app.on_message(debugger.AssistantMessage(
        content=[debugger.TextBlock(text="cut \ud83d here")], model="m", message_id="cut",
        usage={"input_tokens": 1}, parent_tool_use_id=None))
    assert app.events[-1]["message"]["content"][0]["text"] == "cut ? here"

def test_a_paused_tool_with_brackets_does_not_kill_the_app():
    async def body(app, hooks, pilot):
        pre = hooks.pre("grep foo[/bar]", "t1")
        await hooks.paused_on("grep foo[/bar]")
        assert "PAUSED" in str(app.query_one("#status", Static).content)
        await pilot.press("s")
        await asyncio.wait_for(pre, 5)

    asyncio.run(with_hooks(body))


# ---- browse mode: bad session arguments


def test_missing_session_exits_with_a_message(capsys):
    async def go():
        app = debugger.Debugger(debugger.parse_args(["--session", "/no/such/file.jsonl"]))
        async with app.run_test(size=(160, 50)):
            pass
        return app

    app = asyncio.run(go())
    assert app.return_code == 1
    err = capsys.readouterr().err
    assert "session not found: /no/such/file.jsonl" in err
    assert ".jsonl.jsonl" not in err


def test_session_with_no_id_passes_over_a_log_with_no_calls(tmp_path, monkeypatch):
    project = tmp_path / "projects" / "-work"
    project.mkdir(parents=True)
    real = project / "real.jsonl"
    real.write_bytes(FIXTURE.read_bytes())
    os.utime(real, (1000, 1000))
    (project / "empty.jsonl").write_text(json.dumps(
        {"type": "assistant", "message": {"id": "a", "model": "<synthetic>", "usage": {},
                                          "content": []}}) + "\n")
    monkeypatch.setattr(dp, "project_dir", lambda _cwd: project)

    async def go():
        app = debugger.Debugger(debugger.parse_args(["--session"]))
        async with app.run_test(size=(160, 50)) as pilot:
            await pilot.pause()
            assert app.transcript == real
            assert len(app.run_data["steps"]) >= 3
            await pilot.press("q")

    asyncio.run(go())


def test_browsing_a_saved_run_keeps_its_result():
    stream = ROOT / "tests" / "fixtures" / "stream_run.jsonl"

    async def go():
        app = debugger.Debugger(debugger.parse_args(["--session", str(stream)]))
        async with app.run_test(size=(160, 50)) as pilot:
            await pilot.pause()
            assert all(s["cost"] is not None for s in app.run_data["steps"])
            assert "run total" in vars_text(app)
            await pilot.press("q")

    asyncio.run(go())


def test_browsing_a_session_reads_its_subagent_logs(tmp_path):
    log = tmp_path / "sess.jsonl"
    log.write_bytes(FIXTURE.read_bytes())
    folder = tmp_path / "sess" / "subagents"
    folder.mkdir(parents=True)
    (folder / "agent-a1.jsonl").write_text(json.dumps(
        {"type": "assistant", "isSidechain": True, "agentId": "a1", "message": {
            "id": "sub1", "model": "m", "usage": {"input_tokens": 1},
            "content": [{"type": "text", "text": "x"}]}}) + "\n")

    async def go():
        app = debugger.Debugger(debugger.parse_args(["--session", str(log)]))
        async with app.run_test(size=(160, 50)) as pilot:
            await pilot.pause()
            assert "side:a1" in {s["thread"] for s in app.run_data["steps"]}
            await pilot.press("q")

    asyncio.run(go())


def test_a_directory_as_session_shows_an_error(tmp_path):
    async def go():
        app = debugger.Debugger(debugger.parse_args(["--session", str(tmp_path)]))
        async with app.run_test(size=(160, 50)) as pilot:
            await pilot.pause()
            assert str(app.query_one("#status", Static).content).startswith("error: cannot read")
            await pilot.press("q")

    asyncio.run(go())


def test_the_debugger_writes_no_bytecode_into_the_skill_folder(tmp_path):
    # A plugin installed from a clone copies the skill folder, __pycache__ and all.
    import shutil
    import subprocess

    skill = tmp_path / "debug-prompt"
    shutil.copytree(SKILL, skill, ignore=shutil.ignore_patterns("__pycache__"))
    env = {k: v for k, v in os.environ.items() if k != "PYTHONDONTWRITEBYTECODE"}
    done = subprocess.run([sys.executable, str(skill / "debugger.py"), "--help"],
                          capture_output=True, text=True, env=env, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert not list(skill.rglob("__pycache__")), list(skill.rglob("*"))
