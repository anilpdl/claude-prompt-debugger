#!/usr/bin/env python3
"""debug-prompt - step-by-step token and cost trace for a Claude Code prompt.

  run [opts] [PROMPT...]   run PROMPT (or stdin) in a fresh headless session and trace it
  replay FILE              trace a stream saved by an earlier `run`
  session [ID|PATH]        trace an interactive session log (default: latest in this project)

Every API call is one "step". For each step the report shows how big the
context was, how much of it came from the prompt cache, what it cost, and
what was added since the previous step in the same thread.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

RUNS_DIR = Path.home() / ".claude" / "debug-prompt" / "runs"
PROJECTS_DIR = Path.home() / ".claude" / "projects"

# Price of each token kind relative to the model's base input price
# (Anthropic's published multipliers). The base price itself is derived from
# the cost the run reports, so no per-model price table is needed.
MULT_IN, MULT_CW5M, MULT_CW1H, MULT_CR, MULT_OUT = 1.0, 1.25, 2.0, 0.1, 5.0

# Web search is billed per search on top of the tokens, and modelUsage.costUSD
# includes it. Keep it out of the per-token price.
WEB_SEARCH_USD = 0.01

BIG_RESULT = 5_000  # tool result size that earns a warning
CACHE_MISS_RATIO = 0.8  # cache read below this share of the previous context = miss
BIG_BASELINE = 30_000
MAX_DEPTH = 200  # JSON nested deeper than this is not a real event
UNREADABLE = "unreadable-line"  # the type of the event that stands for a line we cannot read
USAGE_KEYS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
KIND = {"tool": "tool result:", "user": "user/system:", "model": "model output:"}
WRITE_TOOLS = ("Edit", "Write", "NotebookEdit")

# Fields the report does sums on or loops over, and the types it can use.
NUMBER = (int, float)
INIT_SHAPE = {"mcp_servers": list, "tools": list}
RESULT_SHAPE = {"total_cost_usd": NUMBER, "duration_ms": NUMBER, "num_turns": NUMBER,
                "modelUsage": dict, "usage": dict, "permission_denials": list}
COST_STATE_SHAPE = {"modelUsage": dict, "totalCostUSD": NUMBER}
MODEL_USAGE_FIELDS = ("inputTokens", "outputTokens", "cacheReadInputTokens",
                      "cacheCreationInputTokens", "webSearchRequests", "costUSD")
BLOCK_TEXT_FIELDS = ("text", "thinking", "name", "id")

CWD = os.getcwd()


# ------------------------------------------------------------------ helpers


def fmt(n):
    if n is None:
        return "—"
    sign, n = ("-" if n < 0 else ""), abs(n)
    return f"{sign}{n}" if n < 1000 else f"{sign}{n / 1000:.1f}k"


def fmt_delta(n):
    return "—" if n is None else ("+" if n >= 0 else "") + fmt(n)


def money(x):
    if x is None:
        return "—"
    return f"${x:.4f}" if x < 0.01 else f"${x:.3f}"


def fmt_out(s):
    """The output count of a step; ~ marks an estimate."""
    return ("~" if s.get("out_est") else "") + fmt(s["usage"].get("output_tokens", 0))


def fmt_cost(s):
    """The cost of a step; ~ marks a cost that rests on an estimated output count."""
    return ("~" if s.get("out_est") and s["cost"] is not None else "") + money(s["cost"])


def clip(s, n):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1] + "…"


def est(text):
    """Rough token count for text (~4 characters per token)."""
    return (len(text) + 3) // 4 if text else 0


def content_tokens(content):
    """Rough token count for message content (a string or a list of blocks)."""
    if content is None:
        return 0
    if isinstance(content, str):
        return est(content)
    total = 0
    for b in content:
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t == "text":
            total += est(b.get("text", ""))
        elif t == "thinking":
            total += est(b.get("thinking", ""))
        elif t == "tool_use":
            total += est(json.dumps(b.get("input", {}))) + 10
        elif t == "tool_result":
            total += content_tokens(b.get("content"))
        elif t == "image":
            total += 1500
        else:
            total += est(json.dumps(b))
    return total


def content_text(content):
    """Readable text of message content (a string or a list of blocks)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for b in content:
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t == "text":
            parts.append(b.get("text", ""))
        elif t == "tool_result":
            parts.append(content_text(b.get("content")))
        elif t == "image":
            parts.append("[image]")
        else:
            parts.append(json.dumps(b, indent=2))
    return "\n".join(parts)


def blocks_text(blocks):
    """Readable text of an assistant message's content blocks."""
    parts = []
    for b in blocks:
        t = b.get("type")
        if t == "text":
            parts.append(b.get("text", ""))
        elif t == "thinking":
            parts.append("[thinking]\n" + b.get("thinking", ""))
        elif t in ("tool_use", "server_tool_use"):
            parts.append(f"[{t} {b.get('name')}]\n" + json.dumps(b.get("input"), indent=2))
    return "\n\n".join(parts)


def project_dir(cwd):
    """Where Claude Code keeps the session logs for a working directory."""
    return PROJECTS_DIR / re.sub(r"[^A-Za-z0-9]", "-", str(Path(cwd).resolve()))


def session_file(arg, cwd):
    """The log file a session argument names: a path, or a session id of this project."""
    path = Path(arg).expanduser()
    if path.exists() or os.sep in arg or arg.endswith(".jsonl"):
        return path
    return project_dir(cwd) / f"{arg}.jsonl"


def short_path(p):
    try:
        return str(Path(p).resolve().relative_to(Path(CWD).resolve()))
    except (ValueError, OSError):
        return p


def tool_label(b):
    """A short name for a tool call. The debugger sets `edited` on a call the user changed."""
    name, inp = b.get("name", "?"), b.get("input") or {}
    mark = " [edited]" if b.get("edited") else ""
    if not isinstance(inp, dict):
        return name + mark
    for key in ("file_path", "path", "pattern", "command", "query", "url",
                "skill", "description", "prompt"):
        if key in inp:
            v = str(inp[key])
            if key in ("file_path", "path"):
                v = short_path(v)
            return f"{name}({clip(v, 50)}){mark}"
    return name + mark


def same_model(a, b):
    a, b = (a or "").split("[")[0], (b or "").split("[")[0]
    return bool(a and b) and (a.startswith(b) or b.startswith(a))


def thread_key(ev):
    """Which thread an event belongs to: main, a subagent, or a sidechain.

    Stream events mark subagent messages with parent_tool_use_id. Session logs
    only mark them isSidechain, plus agentId, which keeps parallel subagents
    that are logged in one file apart.
    """
    parent = ev.get("parent_tool_use_id")
    if parent:
        if not isinstance(parent, str):
            raise TypeError("parent_tool_use_id is not text")
        return parent
    if ev.get("isSidechain"):
        return "side:" + ev["agentId"] if ev.get("agentId") else "side"
    return "main"


def thread_names(steps, names=None):
    """Short names for threads: main, side, side2, ..., sub1, sub2, ...

    Pass the dict from an earlier call to keep the names stable as steps arrive.
    """
    names = {} if names is None else names
    for s in steps:
        t = s["thread"]
        if t in names:
            continue
        if t == "main":
            names[t] = "main"
        elif t == "side" or t.startswith("side:"):
            n = sum(1 for v in names.values() if v.startswith("side"))
            names[t] = "side" if n == 0 else f"side{n + 1}"
        else:
            n = sum(1 for v in names.values() if v.startswith("sub"))
            names[t] = f"sub{n + 1}"
    return names


def merge_usage(dst, u):
    """Stream and log entries repeat one message per content block; keep the latest counts."""
    for k in USAGE_KEYS:
        if isinstance(u.get(k), int):
            dst[k] = u[k]
    out = u.get("output_tokens")
    dst["output_tokens"] = max(dst.get("output_tokens", 0), out if isinstance(out, int) else 0)
    cc = u.get("cache_creation")
    if isinstance(cc, dict):
        for key, field in (("cw5m", "ephemeral_5m_input_tokens"),
                           ("cw1h", "ephemeral_1h_input_tokens")):
            n = cc.get(field)
            dst[key] = n if isinstance(n, int) else 0


def usage_units(u):
    """Cost of a call in 'base input tokens'."""
    cw5m, cw1h = u.get("cw5m"), u.get("cw1h") or 0
    if cw5m is None:
        cw5m = u.get("cache_creation_input_tokens", 0)
    return (u.get("input_tokens", 0) * MULT_IN + cw5m * MULT_CW5M + cw1h * MULT_CW1H
            + u.get("cache_read_input_tokens", 0) * MULT_CR
            + u.get("output_tokens", 0) * MULT_OUT)


def has_calls(path):
    try:
        return bool(parse(load_events(path))["steps"])
    except OSError as e:
        print(f"debug-prompt: passing over {path}: {e.strerror or e}", file=sys.stderr)
        return False


def latest_session(project):
    """The newest log of a project, or None. A run that failed at the start leaves a log
    with no API calls in it, so the newest log that has calls comes first."""
    logs = sorted(project.glob("*.jsonl"), key=lambda f: f.stat().st_mtime, reverse=True)
    return next((f for f in logs if has_calls(f)), logs[0] if logs else None)


def load_events(path):
    """The events of a log. A line we cannot read stays as a marker, so the report counts it."""
    events = []
    # Bad bytes turn into a character that json.loads refuses, so that line is counted.
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
                if SURROGATE.search(line):
                    ev = no_half_emoji(ev)
            except (json.JSONDecodeError, RecursionError):  # not JSON, or nested too deep to read
                ev = None
            events.append(ev if isinstance(ev, dict) else {"type": UNREADABLE})
    return events


SURROGATE = re.compile(r"\\u[dD][89a-fA-F]")


def no_half_emoji(ev):
    """Log text can hold half of an emoji (a lone surrogate), which UTF-8 cannot show:
    the debugger screen would print it as '\\ud83d'. It becomes '?', as in the report."""
    text = json.dumps(ev, ensure_ascii=False)
    try:
        text.encode("utf-8")
        return ev  # whole emoji only
    except UnicodeEncodeError:
        return json.loads(text.encode("utf-8", "replace").decode("utf-8"))


def subagent_logs(path):
    """The logs of a session's subagents. Claude Code keeps them in <session>/subagents/."""
    return sorted((path.with_suffix("") / "subagents").rglob("*.jsonl"))


def load_session(path):
    """The events of a session log and its subagent logs, in time order, so that a step number
    and --last mean the same across all threads. An event with no time stays after the one
    before it in its own log. A subagent log ends with its own result line, which has no cost
    and is not a result of the session, so it is left out."""
    stamped = []
    for log in [path, *subagent_logs(path)]:
        stamp = ""
        for ev in load_events(log):
            if log != path and ev.get("type") == "result":
                continue
            if isinstance(ev.get("timestamp"), str):
                stamp = ev["timestamp"]
            stamped.append((stamp, ev))
    stamped.sort(key=lambda item: item[0])
    return [ev for _stamp, ev in stamped]


# ------------------------------------------------------------------ parsing


def parse(events, prompt=None):
    run = {"init": None, "result": None, "results": [], "cost_state": None, "stream": False,
           "steps": [], "labels": {}, "outputs": {}, "bad_events": 0}
    by_id = {}
    # thread -> items added since its last step, as (kind, label, tokens, text)
    pending = defaultdict(list)
    compacted = set()
    if prompt:
        pending["main"].append(("user", "prompt: " + clip(prompt, 40), est(prompt), prompt))

    for ev in events:
        try:
            if ev.get("type") == UNREADABLE:
                raise ValueError("not JSON")
            if too_deep(ev):
                raise ValueError("nested too deep")
            parse_event(ev, run, by_id, pending, compacted)
        except (AttributeError, KeyError, TypeError, ValueError):
            run["bad_events"] += 1  # valid JSON with a shape we do not know; the report counts it
    return run


def too_deep(value, limit=MAX_DEPTH):
    """True for JSON nested so deep that the report could not write it out again later."""
    stack = [(value, 1)]
    while stack:
        item, depth = stack.pop()
        if isinstance(item, (dict, list)):
            if depth > limit:
                return True
            kids = item.values() if isinstance(item, dict) else item
            stack.extend((kid, depth + 1) for kid in kids)
    return False


def good_fields(ev, shape, run):
    """A copy of an event without the fields of the wrong type; the report counts the event."""
    bad = {k for k, want in shape.items() if ev.get(k) is not None and not isinstance(ev[k], want)}
    if bad:
        run["bad_events"] += 1
    good = {k: v for k, v in ev.items() if k not in bad}
    if good.get("modelUsage"):
        good["modelUsage"] = {
            model: m for model, m in good["modelUsage"].items()
            if isinstance(m, dict)
            and all(isinstance(m.get(k, 0), NUMBER) for k in MODEL_USAGE_FIELDS)}
    return good


def check_assistant(msg, usage, content):
    """Raise TypeError for a message the report could not read later on."""
    if (not isinstance(usage, dict) or not isinstance(content, (list, str))
            or not isinstance(msg.get("model") or "", str)):
        raise TypeError("assistant message with an unknown shape")
    for b in content if isinstance(content, list) else []:
        if isinstance(b, dict) and any(k in b and not isinstance(b[k], str)
                                       for k in BLOCK_TEXT_FIELDS):
            raise TypeError("content block with an unknown shape")


def parse_event(ev, run, by_id, pending, compacted):
    typ = ev.get("type")
    # Only `claude -p --output-format stream-json` events carry this key.
    if "parent_tool_use_id" in ev:
        run["stream"] = True
    thread = thread_key(ev)
    if typ == "system":
        sub = ev.get("subtype") or ""
        if sub == "init":
            run["init"] = good_fields(ev, INIT_SHAPE, run)
        elif "compact" in sub:
            compacted.add(thread)
        return
    if typ == "result":
        result = good_fields(ev, RESULT_SHAPE, run)
        run["result"] = result
        run["results"].append(result)
        return
    if typ == "cost-state":
        # Session logs keep the per-model cost here; used to price steps.
        run["cost_state"] = good_fields(ev, COST_STATE_SHAPE, run)
        return
    if typ == "attachment":
        # Text Claude Code adds to the next request (reminders, skill list, ...).
        for r in ev.get("rendered") or []:
            c = r.get("content") if isinstance(r, dict) else None
            if c:
                kind = (ev.get("attachment") or {}).get("type", "?")
                pending[thread].append(("user", f"attachment: {kind}",
                                        content_tokens(c), content_text(c)))
        return
    msg = ev.get("message")
    if not isinstance(msg, dict):
        return

    if typ == "assistant":
        if msg.get("model") == "<synthetic>":
            return
        usage, content = msg.get("usage") or {}, msg.get("content") or []
        # Check the shape first, so that a bad line does not leave an empty step.
        check_assistant(msg, usage, content)
        mid = msg.get("id") or ev.get("uuid")
        step = by_id.get(mid)
        if step is None:
            step = {"n": len(run["steps"]) + 1, "thread": thread,
                    "model": msg.get("model") or "", "usage": {}, "blocks": [],
                    "fed": pending.pop(thread, []), "compacted": thread in compacted}
            compacted.discard(thread)
            by_id[mid] = step
            run["steps"].append(step)
        merge_usage(step["usage"], usage)
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        for b in content:
            if isinstance(b, dict) and b not in step["blocks"]:
                step["blocks"].append(b)
                if b.get("type") == "tool_use":
                    run["labels"][b.get("id")] = tool_label(b)

    elif typ == "user":
        content = msg.get("content")
        if isinstance(content, str):
            pending[thread].append(("user", clip(content, 40), est(content), content))
            return
        for b in content or []:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "tool_result":
                label = run["labels"].get(b.get("tool_use_id"), "tool_result")
                if b.get("is_error"):
                    label += " [error]"
                c = b.get("content")
                run["outputs"][b.get("tool_use_id")] = content_text(c)
                pending[thread].append(("tool", label, content_tokens(c), content_text(c)))
            elif b.get("type") == "text":
                text = b.get("text", "")
                pending[thread].append(("user", clip(text, 40), est(text), text))
            else:
                pending[thread].append(("user", f"[{b.get('type')}]", content_tokens([b]),
                                        content_text([b])))


# ------------------------------------------------------------------ analysis


MU_KEYS = (("input_tokens", "inputTokens"),
           ("cache_creation_input_tokens", "cacheCreationInputTokens"),
           ("cache_read_input_tokens", "cacheReadInputTokens"))


def fix_stream_output(run):
    """Put better output counts on the steps of a `claude -p` stream.

    The stream sends each message before it is finished, so its usage holds a
    placeholder output count (often 1-3 tokens). We use a size estimate of the
    content instead. result.usage.iterations gives the real count of the last
    call(s), in each result event of the run. When the run's modelUsage covers
    exactly the calls we can see (same input, cache read and cache write totals),
    we scale the other estimates so the steps add up to the real output total of
    that model. A scaled count is still an estimate for its own step, so it keeps
    out_est; only the sum is real.
    """
    if not run.get("stream"):
        return
    todo = [s for s in run["steps"] if "out_est" not in s]
    if not todo:
        return
    for s in todo:
        u = s["usage"]
        u["output_tokens"] = max(u.get("output_tokens", 0), content_tokens(s["blocks"]))
        s["out_est"], s["out_scaled"] = True, False

    # Use a real count when the input counts of a step match it exactly.
    # A background subagent makes more than one result event, and each one has its own list.
    lists = [(r.get("usage") or {}).get("iterations") for r in run["results"]]
    for it in [it for one in lists if isinstance(one, list) for it in one]:
        if not isinstance(it, dict) or not isinstance(it.get("output_tokens"), int):
            continue
        for s in reversed(run["steps"]):
            if s.get("out_est") and all(s["usage"].get(k, 0) == (it.get(k) or 0)
                                        for k in USAGE_KEYS):
                s["usage"]["output_tokens"] = it["output_tokens"]
                s["out_est"] = False
                break

    model_usage = (run["result"] or {}).get("modelUsage") or {}
    for model, m in model_usage.items():
        mine = [s for s in run["steps"] if same_model(s["model"], model)]
        if not mine or not m.get("outputTokens"):
            continue
        if any(sum(s["usage"].get(k, 0) for s in mine) != (m.get(mk) or 0)
               for k, mk in MU_KEYS):
            continue  # calls we cannot see share this model: keep the estimates
        rest = [s for s in mine if s["out_est"]]
        target = m["outputTokens"] - sum(s["usage"].get("output_tokens", 0)
                                         for s in mine if not s["out_est"])
        if not rest or target <= 0:
            continue
        weights = [max(s["usage"].get("output_tokens", 0), 1) for s in rest]
        total_w, left = sum(weights), target
        for s, w in zip(rest[:-1], weights[:-1]):
            share = target * w // total_w
            s["usage"]["output_tokens"] = share
            left -= share
        rest[-1]["usage"]["output_tokens"] = left
        for s in rest:
            s["out_scaled"] = True


def analyse(run, price_in):
    fix_stream_output(run)
    steps = run["steps"]
    last = {}
    for s in steps:
        u = s["usage"]
        s["ctx"] = sum(u.get(k, 0) for k in USAGE_KEYS)
        s["warn"] = []
        prev = None if s["compacted"] else last.get(s["thread"])
        if prev is None:
            s["delta"], s["sources"] = None, list(s["fed"])
        else:
            s["delta"] = s["ctx"] - prev["ctx"]
            s["sources"] = [("model", f"step {prev['n']}", prev["usage"].get("output_tokens", 0),
                             blocks_text(prev["blocks"]))] + s["fed"]
            read = u.get("cache_read_input_tokens", 0)
            if read < CACHE_MISS_RATIO * prev["ctx"]:
                s["warn"].append(
                    f"cache miss: reused {fmt(read)} of {fmt(prev['ctx'])}, "
                    f"re-wrote {fmt(u.get('cache_creation_input_tokens', 0))}")
        if s["compacted"]:
            s["warn"].append("context was compacted before this call")
        s["unexplained"] = (None if s["delta"] is None
                            else s["delta"] - sum(x[2] for x in s["sources"]))
        for kind, label, tok, _ in s["sources"]:
            if kind == "tool" and tok >= BIG_RESULT:
                s["warn"].append(f"large tool result: {label} ~{fmt(tok)}")
        last[s["thread"]] = s

    # How many calls (this one included) re-read what was added at each step.
    # A compaction drops the old context, so counting stops there.
    by_thread = defaultdict(list)
    for s in steps:
        by_thread[s["thread"]].append(s)
    for ts in by_thread.values():
        left = 0
        for s in reversed(ts):
            left += 1
            s["reads_left"] = left
            if s["compacted"]:
                left = 0

    calls = defaultdict(list)
    for s in steps:
        for b in s["blocks"]:
            if b.get("type") == "tool_use":
                calls[(b.get("name"), json.dumps(b.get("input"), sort_keys=True))].append(
                    (s["n"], b.get("id")))
    repeats = {k: c for k, c in calls.items() if len(c) > 1}
    run["dups"] = [(tool_label({"name": k[0], "input": json.loads(k[1])}), [n for n, _ in c])
                   for k, c in repeats.items()]
    # A repeat can return a short 'unchanged' note instead of the same output again.
    # Compare the outputs of the same call, not of calls that only share a label.
    outputs = run.get("outputs", {})
    seen = [[outputs[i] for _, i in c if i in outputs] for c in repeats.values()]
    run["dup_output"] = any(len(set(texts)) < len(texts) for texts in seen)

    rate = price_rates(run, price_in)
    for s in steps:
        r = rate(s["model"])
        s["cost"] = None if r is None else usage_units(s["usage"]) * r


def price_rates(run, price_in):
    if price_in:
        return lambda _model: price_in / 1e6
    rates = {}
    # A run has modelUsage on its result event; a session log may keep it in
    # a cost-state entry.
    model_usage = ((run["result"] or {}).get("modelUsage")
                   or (run.get("cost_state") or {}).get("modelUsage") or {})
    for model, m in model_usage.items():
        mine = [s for s in run["steps"] if same_model(s["model"], model)]
        s5 = sum(s["usage"].get("cw5m") or 0 for s in mine)
        s1 = sum(s["usage"].get("cw1h") or 0 for s in mine)
        cw_mult = (s5 * MULT_CW5M + s1 * MULT_CW1H) / (s5 + s1) if s5 + s1 else MULT_CW5M
        units = (m.get("inputTokens", 0) * MULT_IN
                 + m.get("cacheCreationInputTokens", 0) * cw_mult
                 + m.get("cacheReadInputTokens", 0) * MULT_CR
                 + m.get("outputTokens", 0) * MULT_OUT)
        # Leave the search fees out; they show up in the "reported" gap instead.
        cost = (m.get("costUSD") or 0) - (m.get("webSearchRequests") or 0) * WEB_SEARCH_USD
        if cost > 0 and units:
            rates[model] = cost / units

    total = (run["result"] or {}).get("total_cost_usd")
    if not rates and total:
        # No per-model split: spread the total over the calls we can see
        # (slightly high, since background calls are included in the total).
        all_units = sum(usage_units(s["usage"]) for s in run["steps"])
        if all_units:
            return lambda _model: total / all_units

    def rate(model):
        return next((r for k, r in rates.items() if same_model(model, k)), None)

    return rate


# ------------------------------------------------------------------ report


def action(s):
    tools = [tool_label(b) for b in s["blocks"] if b.get("type") == "tool_use"]
    if tools:
        return clip("→ " + ", ".join(tools), 70)
    text = " ".join(b.get("text", "") for b in s["blocks"] if b.get("type") == "text")
    if text:
        return clip("reply: " + text, 70)
    if any(b.get("type") == "thinking" for b in s["blocks"]):
        return "(thinking only)"
    return ""


LOGIN_ERROR = re.compile(r"not logged in|/login|\blog ?in\b|authenticat|unauthori[sz]ed|oauth"
                         r"|invalid api key", re.I)


def failed_result(run):
    """The last result event that failed, or None. A later good result does not undo it: after a
    background subagent ends, a run that stopped at its turn limit can still send one."""
    return next((r for r in reversed(run.get("results") or []) if r.get("is_error")), None)


def run_failure(run):
    """Why a run failed, with a hint when the headless session had no login."""
    result = failed_result(run)
    if not result:
        # Only a live stream must end with a result. A session log has none.
        if run["result"] or not (run.get("stream") or run.get("init")):
            return None
        return ("the run stopped with no result event, so it may have been killed: "
                "the totals only cover the calls above")
    text = result.get("result") or result.get("subtype") or "unknown error"
    line = f"the run failed: {clip(text, 200)}"
    if LOGIN_ERROR.search(str(text)):
        line += ("\nhint: Claude Code removes CLAUDE_CODE_OAUTH_TOKEN from commands it runs. "
                 "If you started this from /debug-prompt, run the script from a terminal.\n"
                 "In a terminal, log in with /login or set CLAUDE_CODE_OAUTH_TOKEN.")
    return line


def refused_line(denied):
    """The tools a run refused, and only the flags that really grant them."""
    grants = []
    writes = [t for t in denied if t in WRITE_TOOLS]
    other = [t for t in denied if t not in WRITE_TOOLS and t != "Bash"]
    if "Bash" in denied:
        grants.append("--allow-bash grants Bash")
    if writes:
        grants.append(f"--allow-writes grants {', '.join(writes)}")
    if other:
        grants.append(f"no flag of this script grants {', '.join(other)}")
    return f"refused, needs permission: {', '.join(denied)} ({'; '.join(grants)})"


def report(run, source, last_n, min_tok, price_in):
    analyse(run, price_in)
    init, result, steps = run["init"], run["result"], run["steps"]
    out = []
    p = out.append

    p(f"debug-prompt · {source}")
    if run["bad_events"]:
        p(f"skipped {run['bad_events']} log line(s) that were not JSON or had an unexpected shape")
    if init:
        mcp = [m for m in init.get("mcp_servers") or [] if isinstance(m, dict)]
        names = ", ".join(
            f"{m.get('name')}" + ("" if m.get("status") == "connected" else f"({m.get('status')})")
            for m in mcp)
        p(f"model {init.get('model')} · tools {len(init.get('tools') or [])} · "
          f"MCP servers {len(mcp)}" + (f" ({clip(names, 90)})" if names else ""))
        extras = [f"{k.replace('_', ' ')} {len(init[k])}"
                  for k in ("slash_commands", "skills", "agents", "plugins")
                  if isinstance(init.get(k), list)]
        if extras:
            p(" · ".join(extras))
    if not steps:
        p("no API calls found")
        failure = run_failure(run)
        if failure:
            p(failure)
        print("\n".join(out))
        return

    threads = thread_names(steps)
    subs = [f"{v} = subagent from {run['labels'].get(k, k)}"
            for k, v in threads.items() if v.startswith("sub")]
    sides = [k for k in threads if k.startswith("side:")]
    if len(sides) > 1:
        subs += [f"{threads[k]} = sidechain agent {k[5:]}" for k in sides]
    if subs:
        p("threads: " + "; ".join(subs))

    first = next((s for s in steps if s["thread"] == "main"), steps[0])
    p(f"baseline context {fmt(first['ctx'])} at step {first['n']} — paid on every call "
      "(system prompt, tools, CLAUDE.md, memory, skills); run /context for a breakdown")
    p("")

    p(f"{'#':>3}  {'thr':<5} {'context':>7} {'Δ':>7} {'c.read':>7} {'c.write':>7} "
      f"{'in':>5} {'out':>6} {'cost':>8}  action")
    shown = steps[-last_n:] if last_n else steps
    if len(shown) < len(steps):
        p(f"     (showing the last {len(shown)} of {len(steps)} calls; --last 0 shows all)")
    pad = " " * 12
    for s in shown:
        u = s["usage"]
        p(f"{s['n']:>3}  {threads[s['thread']]:<5} {fmt(s['ctx']):>7} {fmt_delta(s['delta']):>7} "
          f"{fmt(u.get('cache_read_input_tokens', 0)):>7} "
          f"{fmt(u.get('cache_creation_input_tokens', 0)):>7} "
          f"{fmt(u.get('input_tokens', 0)):>5} "
          f"{fmt_out(s):>6} "
          f"{fmt_cost(s):>8}  {action(s)}")
        small = [x for x in s["sources"] if x[2] < min_tok]
        for kind, label, tok, _ in s["sources"]:
            if tok >= min_tok:
                p(f"{pad}+ {fmt(tok):>6}  {KIND[kind]} {label}")
        if small:
            p(f"{pad}+ {fmt(sum(x[2] for x in small)):>6}  {len(small)} smaller item(s)")
        ux = s["unexplained"]
        if ux is not None and abs(ux) >= min_tok:
            if ux > 0:
                p(f"{pad}+ {fmt(ux):>6}  not in the log (system reminders, hook output, "
                  "attachments) or estimate error")
            else:
                p(f"{pad}- {fmt(-ux):>6}  removed (old thinking, cleared tool results) "
                  "or estimate error")
        for w in s["warn"]:
            p(f"{pad}⚠ {w}")
    p("")

    tot = defaultdict(int)
    for s in steps:
        for k in (*USAGE_KEYS, "output_tokens"):
            tot[k] += s["usage"].get(k, 0)
    priced = [s["cost"] for s in steps if s["cost"] is not None]
    step_cost = sum(priced) if priced else None
    # Scaled steps still add up to the real total. Only estimates that were not scaled do not.
    total_est = any(s.get("out_est") and not s.get("out_scaled") for s in steps)
    mark = "~" if total_est else ""
    p(f"TOTAL {len(steps)} calls · in {fmt(tot['input_tokens'])} · "
      f"cache read {fmt(tot['cache_read_input_tokens'])} · "
      f"cache write {fmt(tot['cache_creation_input_tokens'])} · "
      f"out {mark}{fmt(tot['output_tokens'])} · "
      f"cost {mark if step_cost is not None else ''}{money(step_cost)}")
    if result:
        rep = result.get("total_cost_usd")
        # A background subagent can make a run send more than one result event. Turns and
        # time count per event; the cost in the last event covers the whole run.
        events = run["results"] or [result]
        turns = sum(r.get("num_turns") or 0 for r in events)
        secs = sum(r.get("duration_ms") or 0 for r in events) / 1000
        # A failed run can still say 'success' as its subtype, in any event: show 'error' then.
        status = "error" if any(r.get("is_error") for r in events) else result.get("subtype")
        line = f"reported: cost {money(rep)} · {secs:.1f}s · {turns} turns · {status}"
        if len(events) > 1:
            line += f" · {len(events)} result events"
        if rep is not None and step_cost is not None and rep - step_cost > 0.0005:
            if total_est:
                # Estimated output makes the step costs too low or too high.
                line += (f" · {money(rep - step_cost)} not in the steps: calls not in the stream "
                         "(background/title calls, web search) or output estimate error")
            else:
                line += (f" · {money(rep - step_cost)} spent in calls not in the stream "
                         "(background/title calls, web search)")
        p(line)
        failure = run_failure(run)
        if failure:
            p(failure)
        # Each result event lists its own refusals; the last one can have none.
        denied = list(dict.fromkeys(str(d.get("tool_name", "?")) for r in events
                                    for d in r.get("permission_denials") or []
                                    if isinstance(d, dict)))
        if denied:
            p(refused_line(denied))
    elif run.get("cost_state") and run["cost_state"].get("totalCostUSD") is not None:
        p(f"cost-state entry in the log: {money(run['cost_state']['totalCostUSD'])} "
          "(written by Claude Code; may miss calls made after it)")
    elif run.get("stream") or run.get("init"):
        p(run_failure(run))
    elif step_cost is None:
        p("cost: pass --price-in <USD per million input tokens> to price a session log")

    grow = defaultdict(int)
    tool_hits = []
    for s in steps:
        # A large result fed in right after a compaction is still read by the later calls.
        for kind, label, tok, _ in s["sources"]:
            if kind == "tool":
                tool_hits.append((tok * s["reads_left"], tok, label, s["n"], s["reads_left"]))
        if s["delta"] is None:  # the first call, or a compaction: no growth to split
            continue
        for kind, _, tok, _ in s["sources"]:
            grow[kind] += tok
        if s["unexplained"] and s["unexplained"] > 0:
            grow["hidden"] += s["unexplained"]
    total_growth = sum(grow.values())
    if total_growth:
        p("")
        p("where the context growth came from:")
        for kind, name in (("tool", "tool results"), ("model", "model output"),
                           ("user", "user/system messages"), ("hidden", "not in the log")):
            if grow[kind]:
                p(f"  {name:<22}{fmt(grow[kind]):>7}  {100 * grow[kind] // total_growth:>3}%")
    tool_hits.sort(reverse=True)
    if tool_hits:
        p("")
        p("most expensive tool results (size × calls that read it):")
        for carry, tok, label, n, left in tool_hits[:5]:
            p(f"  step {n:>3}  {fmt(tok):>6} × {left:<3} = {fmt(carry):>7} read   {label}")
    if run["dups"]:
        p("")
        p("repeated tool calls (same tool, same input):")
        for label, ns in run["dups"]:
            p(f"  {label} at steps {', '.join(map(str, ns))}")

    hints = []
    if first["ctx"] >= BIG_BASELINE:
        hints.append(f"baseline is {fmt(first['ctx'])} per call: disable unused MCP servers, "
                     "trim CLAUDE.md, the memory index and the skills list")
    if any(w.startswith("cache miss") for s in steps for w in s["warn"]):
        hints.append("cache misses re-bill the whole prompt at 1.25–2×: avoid changing tools, "
                     "MCP servers or CLAUDE.md in the middle of a session")
    if any(tok >= BIG_RESULT for _, tok, *_ in tool_hits):
        hints.append("large tool results are re-read by every later call: use Read offset/limit, "
                     "narrower Grep, `| head`, or hand the search to a subagent")
    if run["dup_output"]:
        hints.append("repeated calls put the same output in the context twice")
    if hints:
        p("")
        p("hints:")
        for h in hints:
            p(f"  • {h}")
    p("")
    p("legend: context = input + cache read + cache write of the call · Δ = change from the "
      "previous call in the same thread · + lines = what was added (~4 chars per token)")
    if any(s.get("out_est") for s in steps):
        p("        ~ = estimated from the reply text (the stream only has a placeholder output "
          "count); when possible the steps are scaled to add up to the run's real total")
    print("\n".join(out))


# ------------------------------------------------------------------ commands


def live_progress(line, seen):
    """One progress line for a stream line. The report reads the stream again at the end, so a
    line it cannot show here only gets a note."""
    try:
        ev = json.loads(line)
    except (json.JSONDecodeError, RecursionError):
        return
    if not isinstance(ev, dict):
        return
    try:
        show_progress(ev, seen)
    except (AttributeError, KeyError, TypeError, ValueError) as e:
        print(f"  (a stream line with an unknown shape, counted in the report: {e})",
              file=sys.stderr)


def show_progress(ev, seen):
    if ev.get("type") == "assistant":
        msg = ev.get("message") or {}
        if msg.get("id") not in seen:
            seen.add(msg.get("id"))
            u = msg.get("usage") or {}
            print(f"  step {len(seen)}  context {fmt(sum(u.get(k, 0) for k in USAGE_KEYS))}",
                  file=sys.stderr)
        for b in msg.get("content") or []:
            if isinstance(b, dict) and b.get("type") == "tool_use":
                print(f"    → {tool_label(b)}", file=sys.stderr)
    elif ev.get("type") == "result":
        print("  done", file=sys.stderr)


def claude_command(a):
    """The headless claude command for a run. The prompt goes through stdin."""
    cmd = ["claude", "-p", "--output-format", "stream-json", "--verbose"]
    if a.model:
        cmd += ["--model", a.model]
    if a.max_turns is not None:
        cmd += ["--max-turns", str(a.max_turns)]
    # Headless mode has nobody to ask, so a tool that needs permission is refused
    # unless it is granted here.
    allowed = (list(WRITE_TOOLS) if a.allow_writes else []) + (["Bash"] if a.allow_bash else [])
    if allowed:
        cmd += ["--allowedTools", *allowed]
    if not a.allow_writes:
        cmd += ["--disallowedTools", *WRITE_TOOLS]
    return cmd


def send_prompt(stdin, prompt):
    """Write the prompt to claude. It may exit before it reads it; its exit code tells why."""
    try:
        stdin.write(prompt)
        stdin.close()
    except BrokenPipeError:
        print("debug-prompt: claude stopped before it read the whole prompt", file=sys.stderr)
        with contextlib.suppress(BrokenPipeError):  # the close tries to send the rest again
            stdin.close()


def read_stdin():
    """The prompt from stdin. Bad bytes turn into a replacement character, as in a prompt file."""
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    return sys.stdin.read().strip()


def private_open(path, new=False):
    """Open a file for writing that only this user can read. A saved run holds full tool results,
    which Claude Code protects in the same way in its own session logs. With `new`, a file that
    already exists raises FileExistsError and stays as it is."""
    flags = os.O_WRONLY | os.O_CREAT | (os.O_EXCL if new else os.O_TRUNC)
    fd = os.open(path, flags, 0o600)
    return os.fdopen(fd, "w", encoding="utf-8", errors="replace")  # a prompt may hold bad bytes


def new_stream():
    """A new stream file in RUNS_DIR, and its open file. The name is taken when the file is made,
    so runs started in the same second never share or truncate one."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    n = 1
    while True:
        stream = RUNS_DIR / (stamp + (f"-{n}" if n > 1 else "") + ".jsonl")
        try:
            return stream, private_open(stream, new=True)
        except FileExistsError:
            n += 1


def cmd_run(a):
    prompt = " ".join(a.prompt).strip()
    if not prompt and sys.stdin and not sys.stdin.isatty():  # stdin is None when it is closed
        prompt = read_stdin()
    if not prompt:
        sys.exit("debug-prompt: no prompt given")
    if not Path(a.cwd).is_dir():
        sys.exit(f"debug-prompt: --cwd {a.cwd} is not a directory")
    if not shutil.which("claude"):
        sys.exit("debug-prompt: claude is not on the PATH (install Claude Code first)")

    try:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        for folder in (RUNS_DIR.parent, RUNS_DIR):
            folder.chmod(0o700)
        stream, out = new_stream()
        prompt_file = stream.with_suffix(".prompt.txt")
        with private_open(prompt_file) as f:
            f.write(prompt)
    except OSError as e:
        sys.exit(f"debug-prompt: cannot save the run in {RUNS_DIR}: {e.strerror or e}")

    env = dict(os.environ)
    env.pop("CLAUDECODE", None)  # allow running from inside a Claude Code session

    live = sys.stderr.isatty()
    seen = set()
    try:
        proc = subprocess.Popen(claude_command(a), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                encoding="utf-8", errors="replace", cwd=a.cwd, env=env)
    except OSError as e:
        out.close()
        stream.unlink(missing_ok=True)
        prompt_file.unlink(missing_ok=True)
        sys.exit(f"debug-prompt: cannot start claude: {e}")
    send_prompt(proc.stdin, prompt)
    with out as f:
        for line in proc.stdout:
            f.write(line)
            if live:
                live_progress(line, seen)
    rc = proc.wait()
    if stream.stat().st_size == 0:  # nothing to replay later, so keep no files
        stream.unlink()
        prompt_file.unlink(missing_ok=True)
        sys.exit(f"debug-prompt: claude exited with code {rc} and wrote nothing")
    print(f"raw stream saved: {stream}", file=sys.stderr)
    run = parse(load_events(stream), prompt)
    report(run, f"run {stream.name} · prompt: {clip(prompt, 60)}",
           a.last or None, a.min, a.price_in)
    # claude can exit with 0 after a run that failed.
    return rc or (1 if run_failure(run) else 0)


def cmd_replay(a):
    global CWD
    path = Path(a.file).expanduser()
    prompt_file = path.with_suffix(".prompt.txt")
    prompt = prompt_file.read_text(encoding="utf-8", errors="replace") if prompt_file.exists() else None
    source = f"replay {path.name}" + (f" · prompt: {clip(prompt, 60)}" if prompt else "")
    events = load_events(path)
    # Show paths the way the run did: relative to the directory it ran in.
    CWD = next((e["cwd"] for e in events if e.get("type") == "system"
                and e.get("subtype") == "init" and isinstance(e.get("cwd"), str)), CWD)
    report(parse(events, prompt), source, a.last or None, a.min, a.price_in)


def cmd_session(a):
    if a.id:
        path = session_file(a.id, CWD)
    else:
        project = project_dir(CWD)
        path = latest_session(project)
        if path is None:
            sys.exit(f"debug-prompt: no session logs in {project}")
    if not path.exists():
        sys.exit(f"debug-prompt: {path} not found")
    last = 30 if a.last is None else a.last
    source = f"session {path.stem}"
    subs = len(subagent_logs(path))
    if subs:
        source += f" · with {subs} subagent log(s)"
    report(parse(load_session(path)), source, last or None, a.min, a.price_in)


def positive_int(text):
    """An argparse type. 0 would turn the turn limit off without saying so."""
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if n < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return n


def main():
    global CWD
    # Log text can hold half of an emoji (a lone surrogate), which UTF-8 cannot print.
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--min", type=int, default=300,
                        help="fold added items smaller than this many tokens (default 300)")
    common.add_argument("--last", type=int,
                        help="show only the last N calls, 0 = all (session default 30)")
    common.add_argument("--price-in", type=float,
                        help="base input price in USD per million tokens (for session logs)")

    r = sub.add_parser("run", parents=[common], help="run a prompt headless and trace it")
    r.add_argument("prompt", nargs="*", help="prompt text (read from stdin when empty)")
    r.add_argument("--model")
    r.add_argument("--max-turns", type=positive_int)
    r.add_argument("--allow-writes", action="store_true",
                   help="allow Edit/Write/NotebookEdit (blocked by default)")
    r.add_argument("--allow-bash", action="store_true",
                   help="allow Bash commands that need permission (refused by default)")
    r.add_argument("--cwd", default=os.getcwd(), help="directory to run the prompt in")

    rp = sub.add_parser("replay", parents=[common], help="trace a saved run stream")
    rp.add_argument("file")

    ss = sub.add_parser("session", parents=[common], help="trace an interactive session log")
    ss.add_argument("id", nargs="?", help="session id or path (default: latest)")

    a = ap.parse_args()
    if a.cmd == "run":
        CWD = a.cwd
        sys.exit(cmd_run(a))
    try:
        if a.cmd == "replay":
            cmd_replay(a)
        else:
            cmd_session(a)
    except OSError as e:
        sys.exit(f"debug-prompt: cannot read {e.filename or a.cmd}: {e.strerror or e}")


if __name__ == "__main__":
    main()
