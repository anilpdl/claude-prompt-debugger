"""The real debugger UI with a fake model, to rehearse the tmux key driver for free.

It plays the numbered steps of the prompt in order and runs the real hooks of
debugger.py (pre_tool, can_use_tool, post_tool). A pass here only shows that the
driver and the keys work. It does not replace a live run.
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, "/repo/skills/debug-prompt")
import debug_prompt as dp  # noqa: E402
import debugger  # noqa: E402
import trace_debugger  # noqa: E402

STEP = re.compile(r"^\d+\. (Bash|Read|Glob|Grep|Edit|Write|Parallel|Agent): (.+)$", re.M)
NEEDS_PERMISSION = ("Bash", "Edit", "Write")


def tool_input(tool, text):
    if tool == "Bash":
        return {"command": text, "description": "fake"}
    if tool == "Read":
        return {"file_path": text}
    if tool == "Glob":
        return {"pattern": text}
    if tool == "Grep":
        return {"pattern": text.split(" in ")[0], "path": text.split(" in ")[1]}
    if tool == "Edit":
        return {"file_path": text.split(" in ")[1], "old_string": "hello", "new_string": "changed"}
    return {"file_path": text.split(" with ")[0], "content": "hello"}


def run_tool(tool, inp, cwd):
    if tool == "Bash":
        done = subprocess.run(inp["command"], shell=True, cwd=cwd, capture_output=True, text=True)
        return done.stdout or "ok"
    if tool == "Read":
        return (Path(cwd) / inp["file_path"]).read_text()
    if tool == "Edit":
        path = Path(cwd) / inp["file_path"]
        path.write_text(path.read_text().replace(inp["old_string"], inp["new_string"]))
    elif tool == "Write":
        (Path(cwd) / inp["file_path"]).write_text(inp["content"])
    return "ok"


class FakeDebugger(debugger.Debugger):
    async def drive(self):
        self.status = "running"
        self.refresh_view()
        try:
            await self.play_all()
        finally:
            trace_debugger.dump(self)

    async def play_all(self):
        cwd, ctx = self.args.cwd, 20_000
        log = Path.home() / ".claude" / "projects" / "fake" / "fake.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
        allowed = [m for m in STEP.findall(self.args.prompt)
                   if self.args.allow_writes or m[0] not in ("Edit", "Write")]
        n = 0
        for tool, text in allowed:
            n += 1
            if tool == "Parallel":
                await self.play_parallel(n, ctx, text, cwd, log)
            elif tool == "Agent":
                n = await self.play_agent(n, ctx, cwd, log)
            else:
                inp, tid = tool_input(tool, text), f"toolu_{n}"
                self.emit(n, ctx, {"type": "tool_use", "id": tid, "name": tool, "input": inp})
                await asyncio.sleep(0.5)
                ctx += await self.play(tool, inp, tid, cwd, log)
            self.reload()
            self.refresh_view()
        self.emit(n + 1, ctx, {"type": "text", "text": "done"})
        self.status = "finished"
        self.reload()
        self.refresh_view()

    async def play(self, tool, inp, tid, cwd, log, parent=None):
        """The hooks and the tool of one call. Returns the tokens it added."""
        out = await self.pre_tool({"tool_name": tool, "tool_input": inp}, tid, None)
        spec = out.get("hookSpecificOutput", {})
        denied = None
        if spec.get("permissionDecision") == "deny":
            denied = spec["permissionDecisionReason"]
        inp = spec.get("updatedInput", inp)
        if not denied and tool in NEEDS_PERMISSION and "updatedInput" not in spec:
            # As in a real run: the answer decides if the tool runs, and with what input.
            answer = await self.can_use_tool(tool, inp, SimpleNamespace(tool_use_id=tid))
            if isinstance(answer, debugger.PermissionResultDeny):
                denied = answer.message
            else:
                inp = answer.updated_input or inp
        if denied:
            result = denied
            log.open("a").write(json.dumps({"tool_result": result}) + "\n")
        else:
            result = run_tool(tool, inp, cwd)
            await self.post_tool({"tool_name": tool, "tool_input": inp,
                                  "tool_response": result}, tid, None)
        self.events.append({"type": "user", "parent_tool_use_id": parent, "message": {"content": [
            {"type": "tool_result", "tool_use_id": tid, "content": result,
             "is_error": bool(denied)}]}})
        return dp.est(result) + 50

    async def play_parallel(self, n, ctx, text, cwd, log):
        """Two calls in one message, with their hooks running at the same time."""
        calls = [({"file_path": path}, f"toolu_{n}_{i}")
                 for i, path in enumerate(re.findall(r"Read (\S+\.py)", text))]
        for inp, tid in calls:
            self.emit(n, ctx, {"type": "tool_use", "id": tid, "name": "Read", "input": inp})
        await asyncio.sleep(0.5)
        await asyncio.gather(*(self.play("Read", inp, tid, cwd, log) for inp, tid in calls))

    async def play_agent(self, n, ctx, cwd, log):
        """A background subagent: its steps come after the first result."""
        tid = f"toolu_{n}"
        inp = {"prompt": "x", "run_in_background": True}
        self.emit(n, ctx, {"type": "tool_use", "id": tid, "name": "Agent", "input": inp})
        await asyncio.sleep(0.5)
        await self.play("Agent", inp, tid, cwd, log)
        self.events.append({"type": "system", "subtype": "task_started", "task_id": "t1"})
        self.emit(n + 1, ctx, {"type": "text", "text": "done"})
        self.add_result(1)
        inp, sub = {"file_path": "README.md"}, f"toolu_{n}_sub"
        self.emit(n + 2, 5000, {"type": "tool_use", "id": sub, "name": "Read", "input": inp}, tid)
        await asyncio.sleep(0.5)
        await self.play("Read", inp, sub, cwd, log, parent=tid)
        self.events.append({"type": "system", "subtype": "task_notification", "task_id": "t1"})
        self.emit(n + 3, ctx, {"type": "text", "text": "finished"})
        self.add_result(2)
        return n + 3

    def add_result(self, turns):
        self.result = {"type": "result", "parent_tool_use_id": None, "total_cost_usd": 0.01 * turns,
                       "duration_ms": 1000, "num_turns": turns, "subtype": "success",
                       "is_error": False, "result": "done"}
        self.events.append(self.result)

    def emit(self, n, ctx, block, parent=None):
        usage = {"input_tokens": 1, "cache_read_input_tokens": ctx - 100,
                 "cache_creation_input_tokens": 99, "output_tokens": 10}
        self.events.append({"type": "assistant", "parent_tool_use_id": parent, "message": {
            "id": f"msg_{n}", "model": "fake-model", "usage": usage, "content": [block]}})
        self.reload()
        self.refresh_view()


if __name__ == "__main__":
    FakeDebugger(debugger.parse_args()).run()
