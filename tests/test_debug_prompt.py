"""Offline tests for skills/debug-prompt/debug_prompt.py.

Run: python3 -m unittest tests/test_debug_prompt.py
  or: uv run --with pytest==9.2.0 pytest tests/test_debug_prompt.py
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "skills" / "debug-prompt" / "debug_prompt.py"
FIX = Path(__file__).resolve().parent / "fixtures"
sys.dont_write_bytecode = True  # keep the skill folder free of __pycache__
sys.path.insert(0, str(SCRIPT.parent))

import debug_prompt as dp  # noqa: E402


def load(name, prompt=None, price_in=None):
    run = dp.parse(dp.load_events(FIX / name), prompt)
    dp.analyse(run, price_in)
    return run


def step(run, n):
    return next(s for s in run["steps"] if s["n"] == n)


def report_text(name, last_n=None, min_tok=300, price_in=None, prompt=None):
    run = dp.parse(dp.load_events(FIX / name), prompt)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        dp.report(run, name, last_n, min_tok, price_in)
    return buf.getvalue()


class StreamRun(unittest.TestCase):
    """stream-json from `claude -p`, with modelUsage on the result event."""

    def setUp(self):
        # Paths under the current folder are shortened. The fixture uses /tmp/x, so these
        # tests must not depend on the folder pytest runs from.
        cwd = mock.patch.object(dp, "CWD", "/no-such-folder")
        cwd.start()
        self.addCleanup(cwd.stop)
        self.run = load("stream_run.jsonl", prompt="list the files")

    def test_steps_dedup_by_message_id(self):
        steps = self.run["steps"]
        self.assertEqual(len(steps), 5)
        self.assertTrue(self.run["stream"])
        self.assertIsNotNone(self.run["init"])
        # msg_1 came as three events (thinking + two parallel tool calls)
        self.assertEqual([b["type"] for b in step(self.run, 1)["blocks"]],
                         ["thinking", "tool_use", "tool_use"])

    def test_threads(self):
        self.assertEqual([s["thread"] for s in self.run["steps"]],
                         ["main", "main", "t4", "main", "main"])
        self.assertIsNone(step(self.run, 3)["delta"])  # first call of the subagent

    def test_context_and_deltas(self):
        self.assertEqual([s["ctx"] for s in self.run["steps"]],
                         [21010, 21405, 5003, 5005, 5005])
        self.assertIsNone(step(self.run, 1)["delta"])
        self.assertEqual(step(self.run, 2)["delta"], 395)
        self.assertIsNone(step(self.run, 4)["delta"])  # after compaction
        self.assertEqual(step(self.run, 5)["delta"], 0)

    def test_prompt_is_fed_to_first_step(self):
        fed = step(self.run, 1)["fed"]
        self.assertEqual(fed[0][0], "user")
        self.assertTrue(fed[0][1].startswith("prompt: "))

    def test_tool_results_string_list_and_error(self):
        fed = step(self.run, 2)["fed"]
        self.assertEqual([(k, lab, tok) for k, lab, tok, _ in fed],
                         [("tool", "Read(/tmp/x/a.txt)", 100),
                          ("tool", "Grep(foo) [error]", 200)])

    def test_compaction(self):
        s4 = step(self.run, 4)
        self.assertTrue(s4["compacted"])
        self.assertIn("context was compacted before this call", s4["warn"])
        self.assertFalse(any(w.startswith("cache miss") for w in s4["warn"]))

    def test_cache_miss_warning(self):
        warns = step(self.run, 5)["warn"]
        self.assertTrue(any(w.startswith("cache miss") for w in warns), warns)
        self.assertFalse(any(w.startswith("cache miss") for w in step(self.run, 2)["warn"]))

    def test_repeated_tool_call(self):
        self.assertEqual(self.run["dups"], [("Read(/tmp/x/a.txt)", [1, 2])])
        self.assertTrue(self.run["dup_output"])
        self.assertIn("repeated calls put the same output in the context twice",
                      report_text("stream_run.jsonl", prompt="list the files"))

    def test_a_repeat_with_a_short_note_gives_no_twice_hint(self):
        # Claude Code can answer a second Read of the same file with a short note.
        events = dp.load_events(FIX / "stream_run.jsonl")
        results = [b for ev in events if ev.get("type") == "user"
                   for b in (ev.get("message") or {}).get("content") or []
                   if isinstance(b, dict) and b.get("type") == "tool_result"
                   and str(b.get("content")).startswith("aaaa")]
        self.assertEqual(len(results), 2)
        results[1]["content"] = "File unchanged since last read."
        run = dp.parse(events, "list the files")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            dp.report(run, "stream_run.jsonl", None, 300, None)
        self.assertIn("repeated tool calls", buf.getvalue())
        self.assertNotIn("same output in the context twice", buf.getvalue())

    def test_same_label_with_other_input_is_not_a_repeat_output(self):
        # t1 reads a.txt with an offset, so only t3 and its real repeat t9 count.
        # t9 returns a short note, so no output went into the context twice.
        events = dp.load_events(FIX / "stream_run.jsonl")
        tool_uses = {b.get("id"): b for ev in events if ev.get("type") == "assistant"
                     for b in ev["message"]["content"] if isinstance(b, dict)}
        tool_uses["t1"]["input"] = {"file_path": "/tmp/x/a.txt", "offset": 1}
        i3 = next(i for i, ev in enumerate(events) if ev.get("type") == "user"
                  and any(isinstance(b, dict) and b.get("tool_use_id") == "t3"
                          for b in ev["message"]["content"]))
        a3 = next(ev for ev in events if ev.get("type") == "assistant"
                  and any(b.get("id") == "t3" for b in ev["message"]["content"]))
        a9 = copy.deepcopy(a3)
        a9["message"]["id"] = "msg_9"
        a9["message"]["content"][0]["id"] = "t9"
        u9 = copy.deepcopy(events[i3])
        u9["message"]["content"] = [{"type": "tool_result", "tool_use_id": "t9",
                                     "content": "File unchanged since last read."}]
        events[i3 + 1:i3 + 1] = [a9, u9]
        run = dp.parse(events, "list the files")
        dp.analyse(run, None)
        self.assertEqual(run["dups"], [("Read(/tmp/x/a.txt)", [2, 4])])
        self.assertFalse(run["dup_output"])

    def test_reads_left_stops_at_compaction(self):
        self.assertEqual({s["n"]: s["reads_left"] for s in self.run["steps"]},
                         {1: 2, 2: 1, 3: 1, 4: 2, 5: 1})

    def test_a_small_result_read_often_ranks_above_a_big_one_read_once(self):
        events, ctx = [], 1000
        texts = {1: "a" * 4000, 4: "b" * 8000}  # 1.0k tokens at step 2, 2.0k at step 5
        for n in range(1, 6):
            events.append(asst(f"m{n}", {"input_tokens": ctx, "output_tokens": 10}, [
                {"type": "tool_use", "id": f"t{n}", "name": "Read",
                 "input": {"file_path": f"/data/f{n}.txt"}}]))
            text = texts.get(n, "ok")
            events.append({"type": "user", "parent_tool_use_id": None, "message": {"content": [
                {"type": "tool_result", "tool_use_id": f"t{n}", "content": text}]}})
            ctx += 10 + len(text) // 4
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            dp.report(dp.parse(events), "t", None, 300, None)
        costly = buf.getvalue().split("most expensive tool results")[1].splitlines()[1:3]
        self.assertRegex(costly[0], r"step +2 +1\.0k × 4 += +4\.0k read +Read\(/data/f1\.txt\)")
        self.assertRegex(costly[1], r"step +5 +2\.0k × 1 += +2\.0k read +Read\(/data/f4\.txt\)")

    def test_output_placeholder_replaced(self):
        # The stream only has 1-2 token placeholders; modelUsage has the real 500.
        outs = [s["usage"]["output_tokens"] for s in self.run["steps"]]
        self.assertEqual(sum(outs), 500)
        self.assertTrue(all(o >= 1 for o in outs))
        # Only the sum is real: the split over the steps is still an estimate.
        self.assertTrue(all(s["out_est"] and s["out_scaled"] for s in self.run["steps"]))

    def test_cost_split_sums_to_reported_total(self):
        total = self.run["result"]["total_cost_usd"]
        self.assertAlmostEqual(sum(s["cost"] for s in self.run["steps"]), total, places=9)

    def test_analyse_twice_is_stable(self):
        before = [s["usage"]["output_tokens"] for s in self.run["steps"]]
        dp.analyse(self.run, None)
        self.assertEqual([s["usage"]["output_tokens"] for s in self.run["steps"]], before)

    def test_report_runs(self):
        out = report_text("stream_run.jsonl", prompt="list the files")
        self.assertIn("TOTAL 5 calls", out)
        self.assertIn("sub1 = subagent from Task(sub job)", out)
        self.assertIn("repeated tool calls", out)
        self.assertNotIn("spent in calls not in the stream", out)


class StreamFallbacks(unittest.TestCase):
    def test_no_model_usage_spreads_total(self):
        run = load("stream_no_model_usage.jsonl")
        self.assertAlmostEqual(sum(s["cost"] for s in run["steps"]), 0.05, places=9)
        # no real output total: estimates stay, and are marked
        self.assertTrue(all(s["out_est"] for s in run["steps"]))
        self.assertIn("~ = estimated", report_text("stream_no_model_usage.jsonl"))

    def test_hidden_calls_keep_estimates(self):
        run = load("stream_hidden_calls.jsonl")
        self.assertTrue(all(s["out_est"] for s in run["steps"]))
        step_cost = sum(s["cost"] for s in run["steps"])
        self.assertLess(step_cost, run["result"]["total_cost_usd"])
        self.assertGreater(step_cost, 0)

    def test_price_in_overrides(self):
        run = load("stream_run.jsonl", price_in=3)
        s = step(run, 5)
        self.assertAlmostEqual(s["cost"], dp.usage_units(s["usage"]) * 3e-6)


class SessionLog(unittest.TestCase):
    def setUp(self):
        self.run = load("session_log.jsonl")

    def test_steps_and_threads(self):
        self.assertFalse(self.run["stream"])
        # the <synthetic> message is not an API call
        self.assertEqual([(s["n"], s["thread"]) for s in self.run["steps"]],
                         [(1, "main"), (2, "main"), (3, "side")])

    def test_output_counts_are_kept(self):
        self.assertEqual([s["usage"]["output_tokens"] for s in self.run["steps"]], [120, 40, 30])
        self.assertFalse(any(s.get("out_est") for s in self.run["steps"]))

    def test_attachment_and_prompt_are_fed(self):
        labels = [lab for _, lab, _, _ in step(self.run, 1)["fed"]]
        self.assertEqual(labels, ["please look at a.txt", "attachment: date"])
        self.assertEqual(step(self.run, 1)["fed"][1][2], 500)

    def test_delta_and_sources(self):
        s2 = step(self.run, 2)
        self.assertEqual(s2["delta"], 2500)
        self.assertEqual([(k, tok) for k, _, tok, _ in s2["sources"]],
                         [("model", 120), ("tool", 2000)])
        self.assertEqual(s2["unexplained"], 2500 - 2120)
        self.assertFalse(any(w.startswith("large tool result") for w in s2["warn"]))

    def test_cost_from_cost_state(self):
        self.assertAlmostEqual(sum(s["cost"] for s in self.run["steps"]), 0.2, places=9)

    def test_price_in(self):
        run = load("session_log.jsonl", price_in=5)
        # 3 in + 25000 1h cache write (2x) + 120 out (5x) = 50603 units
        self.assertAlmostEqual(step(run, 1)["cost"], 50603 * 5e-6)

    def test_report_runs(self):
        out = report_text("session_log.jsonl", last_n=None)
        self.assertIn("TOTAL 3 calls", out)
        self.assertIn("cost-state entry in the log: $0.200", out)


class ToolLabel(unittest.TestCase):
    def test_an_edited_call_has_the_mark_and_others_do_not(self):
        call = {"name": "Bash", "input": {"command": "ls"}}
        self.assertEqual(dp.tool_label(call), "Bash(ls)")
        self.assertEqual(dp.tool_label({**call, "edited": True}), "Bash(ls) [edited]")
        self.assertEqual(dp.tool_label({"name": "X", "input": {}, "edited": True}), "X [edited]")


class Helpers(unittest.TestCase):
    def test_load_events_skips_bad_lines(self):
        evs = dp.load_events(FIX / "session_log.jsonl")
        self.assertTrue(all(isinstance(e, dict) for e in evs))

    def test_load_events_counts_bytes_that_are_not_text(self):
        good = (FIX / "stream_run.jsonl").read_bytes()
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "bad.jsonl"
            log.write_bytes(b"\xff\xfe not text\n" + good)
            run = dp.parse(dp.load_events(log))
            self.assertEqual(run["bad_events"], 1)
            self.assertEqual(len(run["steps"]), len(load("stream_run.jsonl")["steps"]))

    def test_events_with_a_strange_shape_are_counted_and_skipped(self):
        good = {"type": "assistant", "message": {"id": "a", "model": "m", "content": [],
                                                 "usage": {"input_tokens": 3}}}
        bad = [{"type": "assistant", "message": {"usage": "oops", "content": 7}},
               {"type": "user", "message": {"content": 7}},
               {"type": "system", "subtype": 5},
               {"type": "attachment", "rendered": 7},
               {"type": "assistant", "parent_tool_use_id": ["x"], "message": {}}]
        run = dp.parse([*bad, good])
        self.assertEqual(len(run["steps"]), 1)
        self.assertEqual(run["bad_events"], len(bad))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            dp.report(run, "t", None, 300, 1)
        self.assertIn(f"skipped {len(bad)} log line(s)", buf.getvalue())

    def test_usage_numbers_of_the_wrong_type_are_ignored(self):
        run = dp.parse([{"type": "assistant", "message": {
            "id": "a", "model": "m", "content": [],
            "usage": {"input_tokens": "many", "output_tokens": "many"}}}])
        dp.analyse(run, 1)
        self.assertEqual(run["steps"][0]["ctx"], 0)

    def test_tool_label_non_dict_input(self):
        self.assertEqual(dp.tool_label({"name": "X", "input": "file_path"}), "X")

    def test_string_assistant_content(self):
        run = dp.parse([{"type": "assistant", "message": {"id": "a", "model": "m",
                                                          "content": "hi", "usage": {}}}])
        self.assertEqual(run["steps"][0]["blocks"], [{"type": "text", "text": "hi"}])

    def test_same_model(self):
        self.assertTrue(dp.same_model("claude-haiku-4-5-20251001", "claude-haiku-4-5"))
        self.assertTrue(dp.same_model("claude-opus-4-6[1m]", "claude-opus-4-6"))
        self.assertFalse(dp.same_model("", "x"))

    def test_fmt(self):
        self.assertEqual(dp.fmt(999), "999")
        self.assertEqual(dp.fmt(1500), "1.5k")
        self.assertEqual(dp.fmt_delta(-2000), "-2.0k")
        self.assertEqual(dp.fmt_delta(None), "—")


class Cli(unittest.TestCase):
    def cli(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True,
                              text=True, check=True).stdout

    def fails(self, *args, env=None):
        """Run the script, expect a clean error; returns its stderr."""
        done = subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True,
                              stdin=subprocess.DEVNULL, env=env)
        self.assertNotEqual(done.returncode, 0, done.stderr)
        self.assertNotIn("Traceback", done.stderr)
        return done.stderr

    def test_replay_of_a_missing_file(self):
        self.assertIn("/no/such/file.jsonl", self.fails("replay", "/no/such/file.jsonl"))

    def test_replay_of_a_directory(self):
        self.assertIn("/tmp", self.fails("replay", "/tmp"))

    def test_session_of_a_directory(self):
        self.assertIn("/tmp", self.fails("session", "/tmp"))

    def test_missing_session_path_is_named_as_given(self):
        err = self.fails("session", "/no/such/file.jsonl")
        self.assertIn("/no/such/file.jsonl not found", err)
        self.assertNotIn(".jsonl.jsonl", err)

    def test_run_errors_leave_no_files(self):
        with tempfile.TemporaryDirectory() as home:
            runs = Path(home) / ".claude" / "debug-prompt" / "runs"
            env = {**os.environ, "HOME": home}
            err = self.fails("run", "--cwd", "/no/such/dir", "say done", env=env)
            self.assertIn("/no/such/dir", err)
            err = self.fails("run", "--cwd", home, "say done", env={**env, "PATH": "/nowhere"})
            self.assertIn("claude is not on the PATH", err)
            self.assertFalse(runs.exists() and list(runs.iterdir()))

    def test_replay_shows_paths_from_the_directory_of_the_run(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "r.jsonl"
            read = {"type": "tool_use", "id": "t1", "name": "Read",
                    "input": {"file_path": "/some/project/src/a.py"}}
            log.write_text("\n".join(map(json.dumps, [
                {"type": "system", "subtype": "init", "cwd": "/some/project"},
                asst("m1", {"input_tokens": 1}, [read])])))
            self.assertIn("Read(src/a.py)", self.cli("replay", str(log)))

    def test_session_and_replay(self):
        self.assertIn("TOTAL 3 calls", self.cli("session", str(FIX / "session_log.jsonl"),
                                                "--last", "0"))
        self.assertIn("TOTAL 5 calls", self.cli("replay", str(FIX / "stream_run.jsonl")))
        out = self.cli("session", str(FIX / "session_log.jsonl"), "--last", "1")
        self.assertIn("showing the last 1 of 3 calls", out)


def asst(mid, usage, content, **extra):
    """A stream-json assistant event."""
    return {"type": "assistant", "parent_tool_use_id": None, **extra,
            "message": {"id": mid, "model": "claude-haiku-4-5", "usage": usage,
                        "content": content}}


class PriceRatios(unittest.TestCase):
    """A wrong ratio moves cost between steps and keeps the total, so check each kind alone."""

    def cost(self, **usage):
        run = dp.parse([asst("m1", usage, [])])
        dp.analyse(run, 1)  # $1 per million input tokens
        return run["steps"][0]["cost"] * 1e6

    def test_each_kind_of_token_alone(self):
        self.assertAlmostEqual(self.cost(input_tokens=1000), 1000)
        self.assertAlmostEqual(self.cost(cache_read_input_tokens=1000), 100)
        self.assertAlmostEqual(self.cost(cache_creation_input_tokens=1000), 1250)
        self.assertAlmostEqual(self.cost(output_tokens=1000), 5000)
        self.assertAlmostEqual(self.cost(cache_creation_input_tokens=1000, cache_creation={
            "ephemeral_5m_input_tokens": 1000}), 1250)
        self.assertAlmostEqual(self.cost(cache_creation_input_tokens=1000, cache_creation={
            "ephemeral_1h_input_tokens": 1000}), 2000)

    def test_a_cost_from_model_usage_goes_to_the_right_step(self):
        # Priced at $1 per million by hand: a cache read step and an output step.
        reads = {"input_tokens": 0, "cache_read_input_tokens": 10_000, "output_tokens": 0}
        outs = {"input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 800}
        cost = (10_000 * 0.1 + 800 * 5) * 1e-6
        events = [asst("m1", reads, []), asst("m2", outs, []),
                  {"type": "result", "total_cost_usd": cost, "modelUsage": {"claude-haiku-4-5": {
                      "inputTokens": 0, "cacheCreationInputTokens": 0, "outputTokens": 800,
                      "cacheReadInputTokens": 10_000, "costUSD": cost}}}]
        run = dp.parse([{k: v for k, v in e.items() if k != "parent_tool_use_id"} for e in events])
        dp.analyse(run, None)
        self.assertAlmostEqual(run["steps"][0]["cost"], 1000e-6, places=12)
        self.assertAlmostEqual(run["steps"][1]["cost"], 4000e-6, places=12)


def mutations(node):
    """Every copy of a JSON value with one field changed to a value of the wrong type."""
    keys = node.keys() if isinstance(node, dict) else range(len(node))
    for key in keys:
        for wrong in (7, "oops", [], {}, None, True, ["x"], [7], {"a": 7}):
            yield {**node, key: wrong} if isinstance(node, dict) else [
                *node[:key], wrong, *node[key + 1:]]
        if isinstance(node[key], (dict, list)):
            for changed in mutations(node[key]):
                yield {**node, key: changed} if isinstance(node, dict) else [
                    *node[:key], changed, *node[key + 1:]]


class WrongShapes(unittest.TestCase):
    """A log from a future version, or a broken one, must never give a traceback."""

    def test_any_one_field_of_the_wrong_type(self):
        count = 0
        for log in sorted(FIX.glob("*.jsonl")):
            events = dp.load_events(log)
            for i, ev in enumerate(events):
                for changed in mutations(ev):
                    count += 1
                    run = dp.parse([*events[:i], changed, *events[i + 1:]])
                    with contextlib.redirect_stdout(io.StringIO()):
                        try:
                            dp.report(run, "t", None, 300, None)
                        except Exception as e:  # noqa: BLE001 - name the input that broke it
                            self.fail(f"{log.name} line {i}: {changed!r}: {e!r}")
        self.assertGreater(count, 1000)

    def test_a_result_with_a_wrong_field_keeps_the_good_ones_and_is_counted(self):
        run = dp.parse([{"type": "result", "is_error": True, "total_cost_usd": "oops",
                         "num_turns": 2}])
        self.assertEqual(run["bad_events"], 1)
        self.assertTrue(run["result"]["is_error"])
        self.assertEqual(run["result"]["num_turns"], 2)
        self.assertNotIn("total_cost_usd", run["result"])

    def test_a_message_with_a_wrong_model_is_counted_and_makes_no_step(self):
        run = dp.parse([{"type": "assistant", "message": {"id": "a", "model": 7, "usage": {},
                                                          "content": []}}])
        self.assertEqual(run["steps"], [])
        self.assertEqual(run["bad_events"], 1)


class FakeClaudeRun(unittest.TestCase):
    """`run` against a small script named claude; no model is involved."""

    def test_a_prompt_from_stdin_with_bad_bytes_does_not_crash(self):
        line = json.dumps({"type": "result", "is_error": False, "result": "done"})
        with tempfile.TemporaryDirectory() as d:
            claude = Path(d) / "claude"
            claude.write_text(f"#!/bin/sh\ncat >/dev/null; printf '%s\\n' '{line}'\n")
            claude.chmod(0o755)
            env = {**os.environ, "HOME": d, "PATH": f"{d}{os.pathsep}{os.environ['PATH']}"}
            done = subprocess.run([sys.executable, str(SCRIPT), "run", "--cwd", d],
                                  input=b"bad \xff prompt", capture_output=True, env=env)
        self.assertNotIn(b"Traceback", done.stderr)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_a_run_that_stops_with_no_result_says_so_and_fails(self):
        line = json.dumps(asst("m1", {"input_tokens": 5}, [{"type": "text", "text": "x"}]))
        done, _ = self.run_with(f"cat >/dev/null; printf '%s\\n' '{line}'; exit 0")
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertIn("the run stopped with no result event", done.stdout)
        self.assertNotIn("--price-in", done.stdout)

    def test_a_failed_first_result_gives_exit_1_after_a_good_second_one(self):
        bad = json.dumps({"type": "result", "is_error": True, "result": "error_max_turns"})
        good = json.dumps({"type": "result", "is_error": False, "result": "done"})
        done, _ = self.run_with(f"cat >/dev/null; printf '%s\\n' '{bad}' '{good}'; exit 0")
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertIn("the run failed: error_max_turns", done.stdout)

    def test_saved_runs_can_only_be_read_by_this_user(self):
        line = json.dumps({"type": "result", "is_error": False, "result": "done"})
        old = os.umask(0o022)
        self.addCleanup(os.umask, old)
        with tempfile.TemporaryDirectory() as d:
            bin_dir, home = Path(d) / "bin", Path(d) / "home"
            bin_dir.mkdir()
            home.mkdir()
            claude = bin_dir / "claude"
            claude.write_text(f"#!/bin/sh\ncat >/dev/null; printf '%s\\n' '{line}'\n")
            claude.chmod(0o755)
            env = {**os.environ, "HOME": home, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}
            subprocess.run([sys.executable, str(SCRIPT), "run", "--cwd", d], input="say done",
                           capture_output=True, text=True, env=env, check=True)
            runs = home / ".claude" / "debug-prompt" / "runs"
            self.assertEqual(runs.stat().st_mode & 0o777, 0o700)
            self.assertEqual(runs.parent.stat().st_mode & 0o777, 0o700)
            files = list(runs.iterdir())
            self.assertEqual(len(files), 2)
            for f in files:
                self.assertEqual(f.stat().st_mode & 0o777, 0o600, f.name)

    def run_with(self, script, prompt="say done"):
        with tempfile.TemporaryDirectory() as d:
            bin_dir, home = Path(d) / "bin", Path(d) / "home"
            bin_dir.mkdir()
            home.mkdir()
            claude = bin_dir / "claude"
            claude.write_text("#!/bin/sh\n" + script + "\n")
            claude.chmod(0o755)
            env = {**os.environ, "HOME": home, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}
            done = subprocess.run([sys.executable, str(SCRIPT), "run", "--cwd", d], input=prompt,
                                  capture_output=True, text=True, env=env)
            runs = home / ".claude" / "debug-prompt" / "runs"
            return done, sorted(f.name for f in runs.iterdir())

    def test_claude_exits_before_it_reads_a_large_prompt(self):
        done, files = self.run_with("exit 3", prompt="x" * 300_000)
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertNotIn("Traceback", done.stderr)
        self.assertNotIn("Exception ignored", done.stderr)
        self.assertIn("claude exited with code 3", done.stderr)
        self.assertEqual(files, [])

    def test_claude_that_wrote_nothing_is_a_failure_even_with_exit_0(self):
        done, files = self.run_with("cat >/dev/null; exit 0")
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertIn("claude exited with code 0", done.stderr)
        self.assertEqual(files, [])

    def test_bytes_that_are_not_text_do_not_crash_the_run(self):
        done, files = self.run_with(r"cat >/dev/null; printf '\377\376\n'; exit 0")
        self.assertNotIn("Traceback", done.stderr)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(len(files), 2)  # the stream and the prompt, to replay later

    def test_a_failed_result_gives_exit_1_when_claude_exits_0(self):
        line = json.dumps({"type": "result", "is_error": True, "result": "API Error: 500"})
        done, _ = self.run_with(f"cat >/dev/null; printf '%s\\n' '{line}'; exit 0")
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertIn("the run failed: API Error: 500", done.stdout)

    def test_a_good_result_gives_exit_0(self):
        line = json.dumps({"type": "result", "is_error": False, "result": "done"})
        done, _ = self.run_with(f"cat >/dev/null; printf '%s\\n' '{line}'; exit 0")
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_bytes_that_are_not_text_in_the_prompt_do_not_crash_the_run(self):
        line = json.dumps({"type": "result", "is_error": False, "result": "done"})
        with tempfile.TemporaryDirectory() as d:
            claude = Path(d) / "claude"
            claude.write_text(f"#!/bin/sh\ncat >/dev/null; printf '%s\\n' '{line}'\n")
            claude.chmod(0o755)
            env = {**os.environ, "HOME": d, "PATH": f"{d}{os.pathsep}{os.environ['PATH']}"}
            done = subprocess.run([sys.executable.encode(), str(SCRIPT).encode(), b"run", b"--cwd",
                                   d.encode(), b"bad \xff prompt"], capture_output=True, env=env)
        self.assertNotIn(b"Traceback", done.stderr)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_exit_code_of_claude_is_kept(self):
        line = json.dumps({"type": "result", "is_error": False, "result": "done"})
        done, _ = self.run_with(f"cat >/dev/null; printf '%s\\n' '{line}'; exit 4")
        self.assertEqual(done.returncode, 4, done.stderr)


class ReplayPromptFile(unittest.TestCase):
    def test_a_prompt_file_that_is_not_text_does_not_crash(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "x.jsonl"
            log.write_bytes((FIX / "stream_run.jsonl").read_bytes())
            (Path(d) / "x.prompt.txt").write_bytes(b"\xff\xfe")
            done = subprocess.run([sys.executable, str(SCRIPT), "replay", str(log)],
                                  capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("TOTAL 5 calls", done.stdout)


class LatestSession(unittest.TestCase):
    EMPTY = json.dumps({"type": "assistant", "message": {"id": "a", "model": "<synthetic>",
                                                         "usage": {}, "content": []}})
    REAL = json.dumps(asst("m1", {"input_tokens": 5}, []))

    def project(self, d, **logs):
        for i, (name, text) in enumerate(logs.items()):
            log = Path(d) / f"{name}.jsonl"
            log.write_text(text + "\n")
            os.utime(log, (1000 + i, 1000 + i))  # later in the list means newer
        return Path(d)

    def test_a_log_with_no_calls_is_passed_over(self):
        with tempfile.TemporaryDirectory() as d:
            project = self.project(d, real=self.REAL, empty=self.EMPTY)
            self.assertEqual(dp.latest_session(project).stem, "real")

    def test_the_newest_log_with_calls_wins(self):
        with tempfile.TemporaryDirectory() as d:
            project = self.project(d, old=self.REAL, new=self.REAL)
            self.assertEqual(dp.latest_session(project).stem, "new")

    def test_only_empty_logs_gives_the_newest(self):
        with tempfile.TemporaryDirectory() as d:
            project = self.project(d, old=self.EMPTY, new=self.EMPTY)
            self.assertEqual(dp.latest_session(project).stem, "new")

    def test_no_logs(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(dp.latest_session(Path(d)))

    def test_a_log_it_cannot_read_is_named(self):
        import io
        from contextlib import redirect_stderr

        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "broken.jsonl").mkdir()  # reading it raises an OSError
            err = io.StringIO()
            with redirect_stderr(err):
                self.assertFalse(dp.has_calls(Path(d) / "broken.jsonl"))
        self.assertIn("passing over", err.getvalue())
        self.assertIn("broken.jsonl", err.getvalue())


class SampleProject(unittest.TestCase):
    """The fake project the docker scenario stage works on."""

    ROOT = Path(__file__).resolve().parent / "fixtures" / "sample-project"

    def test_large_file_makes_a_costly_read(self):
        size = (self.ROOT / "data" / "large_log.txt").stat().st_size
        self.assertTrue(50_000 < size < 70_000, size)
        self.assertGreater(dp.est("x" * size), dp.BIG_RESULT)

    def test_only_fake_people(self):
        for path in self.ROOT.rglob("*"):
            if path.is_file():
                emails = set(re.findall(r"[\w.]+@[\w.]+", path.read_text()))
                self.assertLessEqual(emails, {"user@example.com"}, path)


class ClaudeCommand(unittest.TestCase):
    def test_a_turn_limit_reaches_claude(self):
        self.assertEqual(self.value(self.cmd(max_turns=1), "--max-turns"), ["1"])

    def cmd(self, **flags):
        base = {"model": None, "max_turns": None, "allow_writes": False, "allow_bash": False}
        return dp.claude_command(types.SimpleNamespace(**{**base, **flags}))

    @staticmethod
    def value(cmd, flag):
        """The words after a flag, up to the next flag."""
        if flag not in cmd:
            return []
        rest = cmd[cmd.index(flag) + 1:]
        return rest[:next((i for i, w in enumerate(rest) if w.startswith("--")), len(rest))]

    def test_default_blocks_writes_and_grants_nothing(self):
        cmd = self.cmd()
        self.assertEqual(self.value(cmd, "--disallowedTools"), ["Edit", "Write", "NotebookEdit"])
        self.assertNotIn("--allowedTools", cmd)

    def test_allow_writes_grants_the_write_tools(self):
        cmd = self.cmd(allow_writes=True)
        self.assertEqual(self.value(cmd, "--allowedTools"), ["Edit", "Write", "NotebookEdit"])
        self.assertNotIn("--disallowedTools", cmd)

    def test_allow_bash_grants_only_bash(self):
        cmd = self.cmd(allow_bash=True)
        self.assertEqual(self.value(cmd, "--allowedTools"), ["Bash"])
        self.assertEqual(self.value(cmd, "--disallowedTools"), ["Edit", "Write", "NotebookEdit"])

    def test_both_flags(self):
        cmd = self.cmd(allow_writes=True, allow_bash=True)
        self.assertEqual(self.value(cmd, "--allowedTools"),
                         ["Edit", "Write", "NotebookEdit", "Bash"])


class FmtOut(unittest.TestCase):
    def test_only_an_estimate_has_the_mark(self):
        self.assertEqual(dp.fmt_out({"usage": {"output_tokens": 29}, "out_est": True}), "~29")
        self.assertEqual(dp.fmt_out({"usage": {"output_tokens": 84}, "out_est": False}), "84")
        self.assertEqual(dp.fmt_out({"usage": {"output_tokens": 84}}), "84")


class ManyResults(unittest.TestCase):
    def test_turns_and_time_add_up_and_the_last_cost_is_kept(self):
        # Hand-made: the shape of a live stream with a background subagent is not confirmed.
        events = [asst("m1", {"input_tokens": 5}, [{"type": "text", "text": "x"}]),
                  {"type": "result", "subtype": "success", "num_turns": 7, "duration_ms": 18000,
                   "total_cost_usd": 0.005},
                  {"type": "result", "subtype": "success", "num_turns": 1, "duration_ms": 2000,
                   "total_cost_usd": 0.007}]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            dp.report(dp.parse(events), "t", None, 300, None)
        self.assertIn("reported: cost $0.0070 · 20.0s · 8 turns · success · 2 result events",
                      buf.getvalue())


class UnreadableLines(unittest.TestCase):
    def test_half_of_an_emoji_is_a_question_mark(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "emoji.jsonl"
            log.write_text('{"type": "x", "text": "cut \\ud83d here"}\n'
                           '{"type": "x", "text": "whole \\ud83d\\ude00 one"}\n')
            events = dp.load_events(log)
        self.assertEqual([e["text"] for e in events], ["cut ? here", "whole \U0001F600 one"])

    def report_of(self, lines):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "log.jsonl"
            good = (FIX / "stream_run.jsonl").read_text(encoding="utf-8")
            path.write_text("\n".join(lines) + "\n" + good, encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                dp.report(dp.parse(dp.load_events(path)), "t", None, 300, None)
            return buf.getvalue()

    def test_a_line_that_is_not_json_is_counted(self):
        self.assertIn("skipped 1 log line", self.report_of(['{"type":"assistant","mess']))

    def test_json_that_is_not_an_object_is_counted(self):
        self.assertIn("skipped 2 log line", self.report_of(["[1]", "5"]))

    def test_a_good_log_has_no_notice(self):
        self.assertNotIn("skipped", self.report_of([]))


class NewStream(unittest.TestCase):
    def test_a_name_in_use_is_never_truncated(self):
        # Two runs in the same second: even if the other run's file appeared after a check,
        # the name is taken when the file is made.
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(dp, "RUNS_DIR", Path(d)), \
                mock.patch.object(dp.time, "strftime", return_value="20260101-000000"), \
                mock.patch.object(Path, "exists", return_value=False):
            taken = Path(d) / "20260101-000000.jsonl"
            taken.write_text("other run\n")
            first, f1 = dp.new_stream()
            second, f2 = dp.new_stream()
            f1.close()
            f2.close()
            self.assertEqual(taken.read_text(), "other run\n")
            self.assertEqual([first.name, second.name],
                             ["20260101-000000-2.jsonl", "20260101-000000-3.jsonl"])


class RunSetup(unittest.TestCase):
    """`run` problems before claude starts end with a message, not a traceback."""

    def run_script(self, home, stdin_closed=False):
        with tempfile.TemporaryDirectory() as d:
            claude = Path(d) / "claude"
            claude.write_text("#!/bin/sh\nexit 1\n")
            claude.chmod(0o755)
            env = {**os.environ, "HOME": str(home), "PATH": f"{d}{os.pathsep}{os.environ['PATH']}"}
            cmd = [sys.executable, str(SCRIPT), "run", "--cwd", d]
            if stdin_closed:
                cmd = ["sh", "-c", '"$@" <&-', "sh", *cmd]
            else:
                cmd.append("say done")
            return subprocess.run(cmd, capture_output=True, text=True, env=env)

    def test_a_home_it_cannot_write_gives_a_message(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d) / "file"
            home.write_text("not a folder")  # so ~/.claude cannot be made
            done = self.run_script(home)
        self.assertNotIn("Traceback", done.stderr)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("cannot save the run", done.stderr)

    def test_a_closed_stdin_asks_for_a_prompt(self):
        with tempfile.TemporaryDirectory() as home:
            done = self.run_script(home, stdin_closed=True)
        self.assertNotIn("Traceback", done.stderr)
        self.assertIn("no prompt given", done.stderr)


class LiveProgress(unittest.TestCase):
    def test_a_line_with_an_odd_shape_gets_a_note_not_a_crash(self):
        import io
        from contextlib import redirect_stderr

        lines = [{"type": "assistant", "message": "text"},
                 {"type": "assistant", "message": {"id": "a", "usage": [1]}},
                 {"type": "assistant", "message": {"id": "b", "usage": {"input_tokens": None}}},
                 {"type": "assistant", "message": {"id": ["c"], "usage": {}}},
                 {"type": "assistant", "message": {"id": "d", "content": 5}}]
        for ev in lines:
            err = io.StringIO()
            with redirect_stderr(err):
                self.assertIsNone(dp.live_progress(json.dumps(ev), set()))
            self.assertIn("unknown shape", err.getvalue(), ev)

    def test_a_line_too_deep_to_read_does_not_stop_the_run(self):
        with mock.patch.object(dp.json, "loads", side_effect=RecursionError):
            self.assertIsNone(dp.live_progress("[[[", set()))

    def test_a_line_that_is_not_json_does_not_stop_the_run(self):
        self.assertIsNone(dp.live_progress("not json", set()))


class SubagentLogs(unittest.TestCase):
    """Claude Code keeps the calls of a subagent in <session>/subagents/*.jsonl."""

    @staticmethod
    def call(mid, stamp, **extra):
        usage = {"input_tokens": 10, "cache_read_input_tokens": 1000, "output_tokens": 5}
        return {"type": "assistant", "timestamp": stamp, **extra, "message": {
            "id": mid, "model": "claude-haiku-4-5", "usage": usage,
            "content": [{"type": "text", "text": mid}]}}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Path(tmp.name) / "sess.jsonl"
        self.subs = Path(tmp.name) / "sess" / "subagents"
        self.subs.mkdir(parents=True)
        self.write(self.log, self.call("m1", "2026-01-01T00:00:01Z"),
                   self.call("m2", "2026-01-01T00:00:05Z"))
        side = {"isSidechain": True}
        self.write(self.subs / "agent-a1.jsonl",
                   self.call("s1", "2026-01-01T00:00:02Z", agentId="a1", **side),
                   {"type": "attachment", **side, "agentId": "a1"},
                   self.call("s2", "2026-01-01T00:00:03Z", agentId="a1", **side))
        (self.subs / "workflows" / "w1").mkdir(parents=True)
        self.write(self.subs / "workflows" / "w1" / "agent-a2.jsonl",
                   self.call("s3", "2026-01-01T00:00:06Z", agentId="a2", **side))

    @staticmethod
    def write(path, *events):
        path.write_text("".join(json.dumps(e) + "\n" for e in events))

    def test_steps_of_all_logs_come_in_time_order(self):
        run = dp.parse(dp.load_session(self.log))
        self.assertEqual([b["text"] for s in run["steps"] for b in s["blocks"]],
                         ["m1", "s1", "s2", "m2", "s3"])
        self.assertEqual({s["thread"] for s in run["steps"]}, {"main", "side:a1", "side:a2"})

    def test_a_subagent_does_not_change_the_delta_of_the_main_thread(self):
        run = dp.parse(dp.load_session(self.log))
        dp.analyse(run, 1)
        self.assertEqual(next(s for s in run["steps"] if s["blocks"][0]["text"] == "m2")["delta"], 0)

    def test_the_session_command_counts_them_and_says_so(self):
        with tempfile.TemporaryDirectory() as home:
            done = subprocess.run([sys.executable, str(SCRIPT), "session", str(self.log)],
                                  capture_output=True, text=True, env={**os.environ, "HOME": home})
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("with 2 subagent log(s)", done.stdout)
        self.assertIn("TOTAL 5 calls", done.stdout)

    def test_a_session_with_no_folder_is_only_its_own_log(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "alone.jsonl"
            self.write(log, self.call("m1", "2026-01-01T00:00:01Z"))
            self.assertEqual(len(dp.load_session(log)), 1)
            self.assertEqual(dp.subagent_logs(log), [])

    def test_the_result_line_of_a_subagent_log_is_not_a_run_result(self):
        # Real subagent logs end with a result line that has no cost in it.
        self.write(self.subs / "agent-a1.jsonl",
                   self.call("s1", "2026-01-01T00:00:02Z", agentId="a1", isSidechain=True),
                   {"type": "result", "timestamp": "2026-01-01T00:00:03Z", "is_error": True,
                    "result": "fake"})
        run = dp.parse(dp.load_session(self.log))
        self.assertIsNone(run["result"])
        self.assertEqual(run["results"], [])

    def test_an_event_with_no_time_stays_after_its_own_timed_event(self):
        self.write(self.log, self.call("m1", "2026-01-01T00:00:09Z"),
                   {"type": "user", "message": {"content": "b"}})
        self.write(self.subs / "agent-a1.jsonl",
                   self.call("s1", "2026-01-01T00:00:05Z", agentId="a1", isSidechain=True))
        for f in (self.subs / "workflows" / "w1" / "agent-a2.jsonl",):
            f.unlink()
        events = dp.load_session(self.log)
        order = [e["message"].get("id") or e["message"]["content"] for e in events]
        self.assertEqual(order, ["s1", "m1", "b"])

    def test_events_with_no_time_keep_their_place(self):
        self.write(self.log, {"type": "user", "message": {"content": "a"}},
                   self.call("m1", "2026-01-01T00:00:09Z"),
                   {"type": "user", "message": {"content": "b"}})
        events = [e for e in dp.load_session(self.log) if e["type"] == "user"]
        self.assertEqual([e["message"]["content"] for e in events], ["a", "b"])


class Denials(unittest.TestCase):
    def text(self, *tools):
        events = [asst("m1", {"input_tokens": 5}, [{"type": "text", "text": "x"}]),
                  {"type": "result", "subtype": "success", "num_turns": 1,
                   "permission_denials": [{"tool_name": t} for t in tools]}]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            dp.report(dp.parse(events), "t", None, 300, 1)
        return buf.getvalue()

    def test_only_the_flags_that_grant_a_tool_are_named(self):
        self.assertIn("(--allow-bash grants Bash)", self.text("Bash"))
        self.assertIn("(--allow-writes grants Write, Edit)", self.text("Write", "Edit"))
        line = next(x for x in self.text("WebFetch", "mcp__x__y").splitlines() if "refused" in x)
        self.assertIn("no flag of this script grants WebFetch, mcp__x__y", line)
        self.assertNotIn("--allow", line)

    def test_refused_tools_are_listed(self):
        events = [asst("m1", {"input_tokens": 5}, [{"type": "text", "text": "x"}]),
                  {"type": "result", "subtype": "success", "num_turns": 1,
                   "permission_denials": [{"tool_name": "Bash"}, {"tool_name": "Write"}]}]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            dp.report(dp.parse(events), "t", None, 300, 1)
        self.assertIn("refused, needs permission: Bash, Write", buf.getvalue())


    def test_refusals_in_an_earlier_result_event_are_listed(self):
        # A background subagent makes a second result event, which has no refusals.
        events = [asst("m1", {"input_tokens": 5}, [{"type": "text", "text": "x"}]),
                  {"type": "result", "subtype": "success", "num_turns": 7,
                   "permission_denials": [{"tool_name": "Bash"}, {"tool_name": "Bash"}]},
                  {"type": "result", "subtype": "success", "num_turns": 1,
                   "permission_denials": []}]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            dp.report(dp.parse(events), "t", None, 300, 1)
        self.assertIn("refused, needs permission: Bash (", buf.getvalue())


class RunFailure(unittest.TestCase):
    def failure(self, result):
        return dp.run_failure(dp.parse([{"type": "result", **result}]))

    def test_a_later_good_result_does_not_hide_a_failed_one(self):
        events = [{"type": "result", "is_error": True, "result": "error_max_turns"},
                  {"type": "result", "is_error": False, "result": "done"}]
        self.assertIn("error_max_turns", dp.run_failure(dp.parse(events)))

    def test_a_later_good_result_does_not_make_the_status_success(self):
        events = [asst("m1", {"input_tokens": 5}, [{"type": "text", "text": "working"}]),
                  {"type": "result", "is_error": True, "subtype": "error_max_turns",
                   "result": "", "num_turns": 15, "total_cost_usd": 0.001},
                  {"type": "result", "is_error": False, "subtype": "success",
                   "result": "done", "num_turns": 1, "total_cost_usd": 0.002}]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            dp.report(dp.parse(events), "t", None, 300, None)
        self.assertIn("16 turns · error · 2 result events", buf.getvalue())
        self.assertIn("the run failed: error_max_turns", buf.getvalue())
        self.assertNotIn("success", buf.getvalue())

    def test_a_stream_with_no_result_is_a_failure(self):
        events = [asst("m1", {"input_tokens": 5}, [{"type": "text", "text": "x"}])]
        self.assertIn("no result event", dp.run_failure(dp.parse(events)))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            dp.report(dp.parse(events), "t", None, 300, None)
        self.assertIn("no result event", buf.getvalue())
        self.assertNotIn("--price-in", buf.getvalue())

    def test_a_session_log_with_no_result_is_not_a_failure(self):
        self.assertIsNone(dp.run_failure(load("session_log.jsonl")))

    def test_a_word_that_only_contains_log_or_auth_gets_no_hint(self):
        for text in ("could not read catalog", "the author left", "blog post missing"):
            self.assertNotIn("hint", self.failure({"is_error": True, "result": text}), text)

    def test_hint_covers_a_terminal_run(self):
        text = self.failure({"is_error": True, "result": "Invalid API key"})
        self.assertIn("In a terminal, log in with /login", text)

    def test_failure_after_some_steps_is_in_the_report(self):
        events = [asst("m1", {"input_tokens": 5}, [{"type": "text", "text": "working"}]),
                  {"type": "result", "is_error": True, "subtype": "success",
                   "result": "API Error: 500", "total_cost_usd": 0.001, "num_turns": 1}]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            dp.report(dp.parse(events), "t", None, 300, None)
        self.assertIn("the run failed: API Error: 500", buf.getvalue())
        # The subtype says success, but the reported line must not.
        self.assertIn("1 turns · error", buf.getvalue())
        self.assertNotIn("success", buf.getvalue())

    def test_login_failure_gets_a_hint(self):
        text = self.failure({"is_error": True, "result": "Not logged in · Please run /login"})
        self.assertIn("Not logged in", text)
        self.assertIn("CLAUDE_CODE_OAUTH_TOKEN", text)

    def test_other_failure_has_no_hint(self):
        text = self.failure({"is_error": True, "result": "rate limited"})
        self.assertIn("rate limited", text)
        self.assertNotIn("hint", text)

    def test_success_is_not_a_failure(self):
        self.assertIsNone(self.failure({"is_error": False, "result": "done"}))


class WebSearchFees(unittest.TestCase):
    """costUSD includes $0.01 per web search on top of the tokens."""

    def run_with(self, searches):
        usage = {"input_tokens": 10, "cache_creation_input_tokens": 0,
                 "cache_read_input_tokens": 0, "output_tokens": 100}
        token_cost = (10 + 100 * 5) * 1e-6  # $1/M input, so 510 units
        cost = token_cost + searches * dp.WEB_SEARCH_USD
        events = [asst("m1", usage, [{"type": "text", "text": "x" * 400}]),
                  {"type": "result", "parent_tool_use_id": None, "total_cost_usd": cost,
                   "num_turns": 1, "subtype": "success",
                   "modelUsage": {"claude-haiku-4-5": {
                       "inputTokens": 10, "outputTokens": 100, "cacheReadInputTokens": 0,
                       "cacheCreationInputTokens": 0, "webSearchRequests": searches,
                       "costUSD": cost}}}]
        return events, token_cost

    def test_search_fees_are_not_in_the_token_price(self):
        events, token_cost = self.run_with(10)
        run = dp.parse(events)
        dp.analyse(run, None)
        self.assertAlmostEqual(run["steps"][0]["cost"], token_cost, places=12)

    def test_search_fees_show_in_the_reported_gap(self):
        events, _ = self.run_with(10)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            dp.report(dp.parse(events), "t", None, 300, None)
        self.assertIn("$0.100 spent in calls not in the stream", buf.getvalue())

    def test_gap_with_estimated_output_does_not_blame_hidden_calls_alone(self):
        run_events, _ = self.run_with(10)
        run_events[-1]["modelUsage"]["claude-haiku-4-5"]["inputTokens"] = 999  # a hidden call
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            dp.report(dp.parse(run_events), "t", None, 300, None)
        self.assertIn("or output estimate error", buf.getvalue())
        self.assertNotIn("spent in calls not in the stream", buf.getvalue())

    def test_no_searches_unchanged(self):
        events, token_cost = self.run_with(0)
        run = dp.parse(events)
        dp.analyse(run, None)
        self.assertAlmostEqual(run["steps"][0]["cost"], token_cost, places=12)


class SideThreads(unittest.TestCase):
    """Session logs mark subagents with isSidechain and agentId only."""

    def events(self):
        usage = {"input_tokens": 1, "cache_creation_input_tokens": 0,
                 "cache_read_input_tokens": 1000, "output_tokens": 5}
        side = {"isSidechain": True}
        out = [{"type": "assistant", "message": {"id": "m0", "model": "m", "usage": usage,
                                                 "content": []}}]
        for i, agent in enumerate(["a1", "a2", "a1", "a2"]):
            u = {**usage, "cache_read_input_tokens": 1000 + 100 * i}
            out.append({"type": "assistant", **side, "agentId": agent,
                        "message": {"id": f"s{i}", "model": "m", "usage": u, "content": []}})
        out.append({"type": "assistant", **side,
                    "message": {"id": "old", "model": "m", "usage": usage, "content": []}})
        return out

    def test_agents_get_their_own_thread(self):
        run = dp.parse(self.events())
        dp.analyse(run, 1)
        self.assertEqual([s["thread"] for s in run["steps"]],
                         ["main", "side:a1", "side:a2", "side:a1", "side:a2", "side"])
        # a1's second call follows a1's first call, not a2's
        self.assertEqual(run["steps"][3]["delta"], 200)
        self.assertEqual(dp.thread_names(run["steps"]),
                         {"main": "main", "side:a1": "side", "side:a2": "side2",
                          "side": "side3"})

    def test_names_stay_stable(self):
        run = dp.parse(self.events())
        names = dp.thread_names(run["steps"][:2])
        dp.thread_names(run["steps"], names)
        self.assertEqual(names["side:a1"], "side")

    def test_report_lists_side_agents(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            dp.report(dp.parse(self.events()), "t", None, 300, 1)
        self.assertIn("side2 = sidechain agent a2", buf.getvalue())


class Iterations(unittest.TestCase):
    """result.usage.iterations gives the real output of the last call."""

    @staticmethod
    def usage(read):
        return {"input_tokens": 3, "cache_creation_input_tokens": 50,
                "cache_read_input_tokens": read, "output_tokens": 2}

    def steps(self, reads, results):
        events = [asst(f"m{i}", self.usage(r), [{"type": "text", "text": "a" * 40}])
                  for i, r in enumerate(reads)]
        run = dp.parse(events + [{"type": "result", "parent_tool_use_id": None,
                                  "usage": {"iterations": its}} for its in results])
        dp.analyse(run, None)
        return run["steps"]

    def test_only_the_step_with_the_same_input_counts_gets_the_real_count(self):
        s1, s2 = self.steps([100, 200], [[{**self.usage(100), "output_tokens": 48}]])
        self.assertEqual((s1["usage"]["output_tokens"], s1["out_est"]), (48, False))
        self.assertEqual((s2["usage"]["output_tokens"], s2["out_est"]), (10, True))

    def test_a_count_that_matches_no_step_is_not_used(self):
        steps = self.steps([100, 200], [[{**self.usage(999), "output_tokens": 48}]])
        self.assertTrue(all(s["out_est"] for s in steps))

    def test_when_two_steps_match_the_latest_one_gets_it(self):
        s1, s2 = self.steps([100, 100], [[{**self.usage(100), "output_tokens": 48}]])
        self.assertEqual((s1["out_est"], s2["out_est"]), (True, False))
        self.assertEqual(s2["usage"]["output_tokens"], 48)

    def test_a_real_count_in_an_earlier_result_is_kept(self):
        # A background subagent makes a second result, whose list does not have this step.
        s1, s2 = self.steps([100, 200], [[{**self.usage(100), "output_tokens": 48}],
                                         [{**self.usage(200), "output_tokens": 77}]])
        self.assertEqual((s1["usage"]["output_tokens"], s1["out_est"]), (48, False))
        self.assertEqual((s2["usage"]["output_tokens"], s2["out_est"]), (77, False))

    def test_iterations_of_the_wrong_type_are_ignored(self):
        for bad in (5, "x", {"a": 1}, [5]):
            steps = self.steps([100], [bad])
            self.assertTrue(steps[0]["out_est"], bad)

    def test_last_step_output_from_iterations(self):
        u1 = {"input_tokens": 3, "cache_creation_input_tokens": 500,
              "cache_read_input_tokens": 0, "output_tokens": 2}
        u2 = {"input_tokens": 4, "cache_creation_input_tokens": 50,
              "cache_read_input_tokens": 500, "output_tokens": 1}
        events = [
            asst("m1", u1, [{"type": "text", "text": "a" * 40}]),
            asst("m2", u2, [{"type": "text", "text": "b" * 40}]),
            # modelUsage has more than we can see (a hidden call), so the
            # estimates stay, except for the step that iterations covers.
            {"type": "result", "parent_tool_use_id": None, "total_cost_usd": 0.01,
             "usage": {"iterations": [{**u2, "output_tokens": 48}]},
             "modelUsage": {"claude-haiku-4-5": {
                 "inputTokens": 99, "outputTokens": 200, "cacheReadInputTokens": 500,
                 "cacheCreationInputTokens": 550, "costUSD": 0.01}}},
        ]
        run = dp.parse(events)
        dp.analyse(run, None)
        s1, s2 = run["steps"]
        self.assertTrue(s1["out_est"])
        self.assertEqual(s1["usage"]["output_tokens"], 10)
        self.assertFalse(s2["out_est"])
        self.assertEqual(s2["usage"]["output_tokens"], 48)


    def test_scaled_counts_keep_the_mark_and_add_up_with_the_real_one(self):
        u1 = {"input_tokens": 3, "cache_creation_input_tokens": 500,
              "cache_read_input_tokens": 0, "output_tokens": 2}
        u2 = {"input_tokens": 4, "cache_creation_input_tokens": 50,
              "cache_read_input_tokens": 500, "output_tokens": 1}
        events = [
            asst("m1", u1, [{"type": "text", "text": "a" * 40}]),
            asst("m2", u2, [{"type": "text", "text": "b" * 40}]),
            {"type": "result", "parent_tool_use_id": None, "total_cost_usd": 0.01,
             "usage": {"iterations": [{**u2, "output_tokens": 48}]},
             "modelUsage": {"claude-haiku-4-5": {
                 "inputTokens": 7, "outputTokens": 200, "cacheReadInputTokens": 500,
                 "cacheCreationInputTokens": 550, "costUSD": 0.01}}},
        ]
        run = dp.parse(events)
        dp.analyse(run, None)
        s1, s2 = run["steps"]
        self.assertEqual((s1["usage"]["output_tokens"], s1["out_est"]), (152, True))
        self.assertEqual((s2["usage"]["output_tokens"], s2["out_est"]), (48, False))
        self.assertEqual((dp.fmt_out(s1), dp.fmt_out(s2)), ("~152", "48"))
        self.assertTrue(dp.fmt_cost(s1).startswith("~$"))
        self.assertTrue(dp.fmt_cost(s2).startswith("$"))


class ScaledMarks(unittest.TestCase):
    def test_rows_are_marked_and_the_real_total_is_not(self):
        text = report_text("stream_run.jsonl")
        self.assertRegex(text, r"(?m)^\s+1\s+main.*~\d+\s+~\$")
        self.assertRegex(text, r"TOTAL 5 calls .* out 500 · cost \$")

    def test_an_estimated_total_is_marked(self):
        self.assertRegex(report_text("stream_hidden_calls.jsonl"), r"TOTAL .* out ~\S+ · cost ~\$")


class Warnings(unittest.TestCase):
    """The warnings and hints of a report, on hand-made steps."""

    def two_calls(self, read, tool_chars=4, ctx=1000):
        u1 = {"input_tokens": 0, "cache_creation_input_tokens": ctx, "cache_read_input_tokens": 0,
              "output_tokens": 1}
        u2 = {"input_tokens": 0, "cache_creation_input_tokens": ctx - read,
              "cache_read_input_tokens": read, "output_tokens": 1}
        tool = {"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "a"}}
        result = {"type": "tool_result", "tool_use_id": "t1", "content": "x" * tool_chars}
        return [asst("m1", u1, [tool]),
                {"type": "user", "parent_tool_use_id": None,
                 "message": {"role": "user", "content": [result]}},
                asst("m2", u2, [{"type": "text", "text": "done"}])]

    def warns(self, *args, **kw):
        run = dp.parse(self.two_calls(*args, **kw))
        dp.analyse(run, None)
        return run["steps"][1]["warn"]

    def text(self, *args, **kw):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            dp.report(dp.parse(self.two_calls(*args, **kw)), "t", None, 300, None)
        return buf.getvalue()

    def test_the_cache_miss_line_is_at_80_percent(self):
        self.assertFalse(any(w.startswith("cache miss") for w in self.warns(800)))
        self.assertTrue(any(w.startswith("cache miss") for w in self.warns(799)))

    def test_a_cache_miss_gets_a_warning_and_a_hint(self):
        text = self.text(100)
        self.assertIn("⚠ cache miss: reused 100 of 1.0k", text)
        self.assertIn("cache misses re-bill", text)
        self.assertNotIn("cache misses re-bill", self.text(900))

    def test_a_large_tool_result_gets_a_warning_and_a_hint(self):
        at_limit = dp.BIG_RESULT * 4
        text = self.text(900, tool_chars=at_limit)
        self.assertIn("⚠ large tool result: Read(a) ~5.0k", text)
        self.assertIn("large tool results are re-read", text)
        small = self.text(900, tool_chars=at_limit - 4)
        self.assertNotIn("large tool result", small)
        self.assertNotIn("large tool results", small)


    def test_a_large_result_that_is_not_ranked_first_still_gets_the_hint(self):
        """A smaller result read by more calls can rank above the large one."""
        u = {"input_tokens": 0, "cache_creation_input_tokens": 1000, "cache_read_input_tokens": 0,
             "output_tokens": 1}

        def call(mid, tid):
            return asst(mid, u, [{"type": "tool_use", "id": tid, "name": "Read",
                                  "input": {"file_path": tid}}])

        def result(tid, chars):
            return {"type": "user", "parent_tool_use_id": None, "message": {"role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": tid, "content": "x" * chars}]}}

        events = [call("m1", "t1"), result("t1", (dp.BIG_RESULT - 1) * 4),
                  call("m2", "t2"), result("t2", dp.BIG_RESULT * 4),
                  asst("m3", u, [{"type": "text", "text": "done"}])]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            dp.report(dp.parse(events), "t", None, 300, None)
        text = buf.getvalue()
        self.assertRegex(text, r"read it\):\n\s+step\s+2 ")  # the small one ranks first
        self.assertIn("large tool results are re-read", text)

    def test_a_large_result_just_before_a_compaction_still_gets_the_hint(self):
        u = {"input_tokens": 0, "cache_creation_input_tokens": 1000, "cache_read_input_tokens": 0,
             "output_tokens": 1}
        tool = {"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "a"}}
        result = {"type": "tool_result", "tool_use_id": "t1", "content": "x" * dp.BIG_RESULT * 4}
        events = [asst("m1", u, [tool]),
                  {"type": "user", "parent_tool_use_id": None,
                   "message": {"role": "user", "content": [result]}},
                  {"type": "system", "subtype": "compact_boundary"},
                  asst("m2", u, [{"type": "text", "text": "done"}])]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            dp.report(dp.parse(events), "t", None, 300, None)
        text = buf.getvalue()
        self.assertIn("large tool result: Read(a)", text)
        self.assertIn("large tool results are re-read", text)
        self.assertNotIn("where the context growth came from", text)

class BadInput(unittest.TestCase):
    """Text that Python cannot print, and JSON nested too deep to read."""

    def script(self, *args):
        # No claude on the PATH and a throwaway home: if a check here ever stops working, the
        # script must not reach a real claude, with the real login, on the machine of the tester.
        with tempfile.TemporaryDirectory() as d:
            return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True,
                                  env={**os.environ, "HOME": d, "PATH": d})

    def replay(self, lines):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "run.jsonl"
            good = (FIX / "stream_run.jsonl").read_text(encoding="utf-8")
            path.write_text("\n".join(lines) + "\n" + good, encoding="utf-8")
            return self.script("replay", str(path))

    def assert_report(self, done):
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertNotIn(b"Traceback", done.stderr)
        self.assertIn(b"TOTAL", done.stdout)

    def test_half_of_an_emoji_does_not_stop_the_report(self):
        line = json.dumps(asst("m0", {}, [{"type": "text", "text": "x"}])).replace(
            '"text": "x"', '"text": "cut \\ud83d here"')
        done = self.replay([line])
        self.assert_report(done)
        self.assertIn(b"cut ? here", done.stdout)

    def test_nesting_too_deep_does_not_stop_the_report(self):
        for depth in (500, 900, 1000, 2000, 5000):
            wrapped = '{"type":"assistant","parent_tool_use_id":null,"message":{"id":"d",' \
                      '"usage":{},"content":[{"type":"tool_use","name":"Read","input":' \
                      + "[" * depth + "]" * depth + "}]}}"
            with self.subTest(depth=depth):
                done = self.replay(["[" * depth, wrapped])
                self.assert_report(done)
                # Both lines count: the first one is not JSON, the second is too deep to use.
                self.assertIn(b"skipped 2 log line", done.stdout)

    def test_an_unfinished_line_nested_very_deep_is_skipped(self):
        self.assert_report(self.replay(["[" * 200_000]))

    def test_max_turns_of_0_is_refused(self):
        done = self.script("run", "--max-turns", "0", "say done")
        self.assertEqual(done.returncode, 2)
        self.assertIn(b"must be 1 or more", done.stderr)


class ServerToolUse(unittest.TestCase):
    def test_server_tool_use_is_kept_and_shown(self):
        a = {"type": "server_tool_use", "id": "srv_1", "name": "web_search",
             "input": {"query": "one"}}
        b = {**a, "id": "srv_2", "input": {"query": "two"}}
        run = dp.parse([asst("m1", {}, [a]), asst("m1", {}, [b])])
        self.assertEqual(len(run["steps"][0]["blocks"]), 2)
        self.assertIn("[server_tool_use web_search]", dp.blocks_text([a]))


if __name__ == "__main__":
    unittest.main()
