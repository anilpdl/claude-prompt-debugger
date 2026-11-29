"""The real debugger, which also writes what it received to /tmp/trace.jsonl when the run ends.

The trace holds ids, tool names and paths, not reply text. Stages use it to see the order of
the messages, which the screen cannot show. Usage is the same as debugger.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, "/repo/skills/debug-prompt")
import debugger  # noqa: E402

TRACE = Path("/tmp/trace.jsonl")


def short(ev):
    kind = ev.get("type")
    msg = ev.get("message") if isinstance(ev.get("message"), dict) else {}
    blocks = msg.get("content") if isinstance(msg.get("content"), list) else []
    if kind == "assistant":
        return {"type": kind, "id": msg.get("id"), "parent": ev.get("parent_tool_use_id"),
                "tools": [{"id": b.get("id"), "name": b.get("name"),
                           "path": (b.get("input") or {}).get("file_path"),
                           "background": (b.get("input") or {}).get("run_in_background")}
                          for b in blocks if b.get("type") == "tool_use"]}
    if kind == "user":
        return {"type": kind, "results": [{"id": b.get("tool_use_id"), "is_error": b.get("is_error")}
                                          for b in blocks if b.get("type") == "tool_result"]}
    if kind == "result":
        return {"type": kind, "cost": ev.get("total_cost_usd"), "turns": ev.get("num_turns")}
    return {"type": kind, "subtype": ev.get("subtype"), "task_id": ev.get("task_id"),
            "state": ev.get("state"), "sleep_600": ev.get("sleep_600")}


def sleep_alive():
    """True when the background Bash 'sleep 600' of the background stage still runs. Only
    a process that is sleep itself counts: the prompt text in the debugger's own argv and
    the shell around the command also hold 'sleep 600'."""
    for cmd in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = cmd.read_bytes().split(b"\0")
        except OSError:  # the process ended while we looked
            continue
        if len(argv) >= 2 and argv[0].rsplit(b"/", 1)[-1] == b"sleep" and argv[1] == b"600":
            return True
    return False


def dump(app):
    lines = [short(ev) for ev in app.events]
    lines.append({"type": "final", "steps": len(app.run_data["steps"]), "status": app.status})
    TRACE.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")


class TracedDebugger(debugger.Debugger):
    def on_message(self, msg):
        # When the CLI reports a state, look at once for the background Bash: a CLI that
        # stopped it before it went idle would pass a check on the screen, but not this one.
        state = isinstance(msg, debugger.SystemMessage) and msg.subtype == "session_state_changed"
        alive = sleep_alive() if state else None
        super().on_message(msg)
        if state and self.events and self.events[-1].get("subtype") == "session_state_changed":
            self.events[-1]["sleep_600"] = alive

    async def drive(self):
        try:
            await super().drive()
        finally:
            dump(self)


if __name__ == "__main__":
    debugger.Debugger = TracedDebugger  # main() builds this one and exits as debugger.py does
    debugger.main()
