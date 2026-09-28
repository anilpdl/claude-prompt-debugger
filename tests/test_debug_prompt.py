"""Offline tests for skills/debug-prompt/debug_prompt.py.

Run: python3 -m unittest tests/test_debug_prompt.py
  or: uv run --with pytest pytest tests/test_debug_prompt.py
"""

from __future__ import annotations

import contextlib
import io
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "skills" / "debug-prompt" / "debug_prompt.py"
FIX = Path(__file__).resolve().parent / "fixtures"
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

    def test_reads_left_stops_at_compaction(self):
        self.assertEqual({s["n"]: s["reads_left"] for s in self.run["steps"]},
                         {1: 2, 2: 1, 3: 1, 4: 2, 5: 1})

    def test_output_placeholder_replaced(self):
        # The stream only has 1-2 token placeholders; modelUsage has the real 500.
        outs = [s["usage"]["output_tokens"] for s in self.run["steps"]]
        self.assertEqual(sum(outs), 500)
        self.assertTrue(all(o >= 1 for o in outs))
        self.assertFalse(any(s["out_est"] for s in self.run["steps"]))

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
        self.assertIn("~out = estimated", report_text("stream_no_model_usage.jsonl"))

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


class Helpers(unittest.TestCase):
    def test_load_events_skips_bad_lines(self):
        evs = dp.load_events(FIX / "session_log.jsonl")
        self.assertTrue(all(isinstance(e, dict) for e in evs))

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
