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
import json
import os
import re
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
USAGE_KEYS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
KIND = {"tool": "tool result:", "user": "user/system:", "model": "model output:"}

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


def short_path(p):
    try:
        return str(Path(p).resolve().relative_to(Path(CWD).resolve()))
    except (ValueError, OSError):
        return p


def tool_label(b):
    name, inp = b.get("name", "?"), b.get("input") or {}
    if not isinstance(inp, dict):
        return name
    for key in ("file_path", "path", "pattern", "command", "query", "url",
                "skill", "description", "prompt"):
        if key in inp:
            v = str(inp[key])
            if key in ("file_path", "path"):
                v = short_path(v)
            return f"{name}({clip(v, 50)})"
    return name


def same_model(a, b):
    a, b = (a or "").split("[")[0], (b or "").split("[")[0]
    return bool(a and b) and (a.startswith(b) or b.startswith(a))


def thread_key(ev):
    """Which thread an event belongs to: main, a subagent, or a sidechain.

    Stream events mark subagent messages with parent_tool_use_id. Session logs
    only mark them isSidechain, plus agentId, which keeps parallel subagents
    that are logged in one file apart.
    """
    if ev.get("parent_tool_use_id"):
        return ev["parent_tool_use_id"]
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
        if u.get(k) is not None:
            dst[k] = u[k]
    dst["output_tokens"] = max(dst.get("output_tokens", 0), u.get("output_tokens") or 0)
    cc = u.get("cache_creation")
    if isinstance(cc, dict):
        dst["cw5m"] = cc.get("ephemeral_5m_input_tokens") or 0
        dst["cw1h"] = cc.get("ephemeral_1h_input_tokens") or 0


def usage_units(u):
    """Cost of a call in 'base input tokens'."""
    cw5m, cw1h = u.get("cw5m"), u.get("cw1h") or 0
    if cw5m is None:
        cw5m = u.get("cache_creation_input_tokens", 0)
    return (u.get("input_tokens", 0) * MULT_IN + cw5m * MULT_CW5M + cw1h * MULT_CW1H
            + u.get("cache_read_input_tokens", 0) * MULT_CR
            + u.get("output_tokens", 0) * MULT_OUT)


def load_events(path):
    events = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(ev, dict):
                events.append(ev)
    return events


# ------------------------------------------------------------------ parsing


def parse(events, prompt=None):
    run = {"init": None, "result": None, "cost_state": None, "stream": False,
           "steps": [], "labels": {}}
    by_id = {}
    # thread -> items added since its last step, as (kind, label, tokens, text)
    pending = defaultdict(list)
    compacted = set()
    if prompt:
        pending["main"].append(("user", "prompt: " + clip(prompt, 40), est(prompt), prompt))

    for ev in events:
        typ = ev.get("type")
        # Only `claude -p --output-format stream-json` events carry this key.
        if "parent_tool_use_id" in ev:
            run["stream"] = True
        thread = thread_key(ev)
        if typ == "system":
            sub = ev.get("subtype") or ""
            if sub == "init":
                run["init"] = ev
            elif "compact" in sub:
                compacted.add(thread)
            continue
        if typ == "result":
            run["result"] = ev
            continue
        if typ == "cost-state":
            # Session logs keep the per-model cost here; used to price steps.
            run["cost_state"] = ev
            continue
        if typ == "attachment":
            # Text Claude Code adds to the next request (reminders, skill list, ...).
            for r in ev.get("rendered") or []:
                c = r.get("content") if isinstance(r, dict) else None
                if c:
                    kind = (ev.get("attachment") or {}).get("type", "?")
                    pending[thread].append(("user", f"attachment: {kind}",
                                            content_tokens(c), content_text(c)))
            continue
        msg = ev.get("message")
        if not isinstance(msg, dict):
            continue

        if typ == "assistant":
            if msg.get("model") == "<synthetic>":
                continue
            mid = msg.get("id") or ev.get("uuid")
            step = by_id.get(mid)
            if step is None:
                step = {"n": len(run["steps"]) + 1, "thread": thread,
                        "model": msg.get("model") or "", "usage": {}, "blocks": [],
                        "fed": pending.pop(thread, []), "compacted": thread in compacted}
                compacted.discard(thread)
                by_id[mid] = step
                run["steps"].append(step)
            merge_usage(step["usage"], msg.get("usage") or {})
            content = msg.get("content") or []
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
                continue
            for b in content or []:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "tool_result":
                    label = run["labels"].get(b.get("tool_use_id"), "tool_result")
                    if b.get("is_error"):
                        label += " [error]"
                    c = b.get("content")
                    pending[thread].append(("tool", label, content_tokens(c), content_text(c)))
                elif b.get("type") == "text":
                    text = b.get("text", "")
                    pending[thread].append(("user", clip(text, 40), est(text), text))
                else:
                    pending[thread].append(("user", f"[{b.get('type')}]", content_tokens([b]),
                                            content_text([b])))
    return run


# ------------------------------------------------------------------ analysis


MU_KEYS = (("input_tokens", "inputTokens"),
           ("cache_creation_input_tokens", "cacheCreationInputTokens"),
           ("cache_read_input_tokens", "cacheReadInputTokens"))


def fix_stream_output(run):
    """Put real output counts on the steps of a `claude -p` stream.

    The stream sends each message before it is finished, so its usage holds a
    placeholder output count (often 1-3 tokens). We use a size estimate of the
    content instead. When the run's modelUsage covers exactly the calls we can
    see (same input, cache read and cache write totals), we scale the
    estimates so they add up to the real output total of that model.
    """
    if not run.get("stream"):
        return
    todo = [s for s in run["steps"] if "out_est" not in s]
    if not todo:
        return
    for s in todo:
        u = s["usage"]
        u["output_tokens"] = max(u.get("output_tokens", 0), content_tokens(s["blocks"]))
        s["out_est"] = True
    model_usage = (run["result"] or {}).get("modelUsage") or {}
    for model, m in model_usage.items():
        mine = [s for s in run["steps"] if same_model(s["model"], model)]
        target = m.get("outputTokens")
        if not mine or not target:
            continue
        if any(sum(s["usage"].get(k, 0) for s in mine) != (m.get(mk) or 0)
               for k, mk in MU_KEYS):
            continue  # calls we cannot see share this model: keep the estimates
        weights = [max(s["usage"].get("output_tokens", 0), 1) for s in mine]
        total_w, left = sum(weights), target
        for s, w in zip(mine[:-1], weights[:-1]):
            share = target * w // total_w
            s["usage"]["output_tokens"] = share
            left -= share
        mine[-1]["usage"]["output_tokens"] = left
        for s in mine:
            s["out_est"] = False

    # result.usage.iterations holds the real usage of the last call(s). Use it
    # for a step that is still an estimate when its input counts match exactly.
    for it in ((run["result"] or {}).get("usage") or {}).get("iterations") or []:
        if not isinstance(it, dict) or it.get("output_tokens") is None:
            continue
        for s in reversed(run["steps"]):
            if s.get("out_est") and all(s["usage"].get(k, 0) == (it.get(k) or 0)
                                        for k in USAGE_KEYS):
                s["usage"]["output_tokens"] = it["output_tokens"]
                s["out_est"] = False
                break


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
                calls[(b.get("name"), json.dumps(b.get("input"), sort_keys=True))].append(s["n"])
    run["dups"] = [(tool_label({"name": k[0], "input": json.loads(k[1])}), ns)
                   for k, ns in calls.items() if len(ns) > 1]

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


def report(run, source, last_n, min_tok, price_in):
    analyse(run, price_in)
    init, result, steps = run["init"], run["result"], run["steps"]
    out = []
    p = out.append

    p(f"debug-prompt · {source}")
    if init:
        mcp = init.get("mcp_servers") or []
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
          f"{('~' if s.get('out_est') else '') + fmt(u.get('output_tokens', 0)):>6} "
          f"{money(s['cost']):>8}  {action(s)}")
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
    p(f"TOTAL {len(steps)} calls · in {fmt(tot['input_tokens'])} · "
      f"cache read {fmt(tot['cache_read_input_tokens'])} · "
      f"cache write {fmt(tot['cache_creation_input_tokens'])} · "
      f"out {fmt(tot['output_tokens'])} · cost {money(step_cost)}")
    if result:
        rep = result.get("total_cost_usd")
        line = (f"reported: cost {money(rep)} · {(result.get('duration_ms') or 0) / 1000:.1f}s · "
                f"{result.get('num_turns')} turns · {result.get('subtype')}")
        if rep is not None and step_cost is not None and rep - step_cost > 0.0005:
            line += (f" · {money(rep - step_cost)} spent in calls not in the stream "
                     "(background/title calls, web search)")
        p(line)
    elif run.get("cost_state") and run["cost_state"].get("totalCostUSD") is not None:
        p(f"cost-state entry in the log: {money(run['cost_state']['totalCostUSD'])} "
          "(written by Claude Code; may miss calls made after it)")
    elif step_cost is None:
        p("cost: pass --price-in <USD per million input tokens> to price a session log")

    grow = defaultdict(int)
    tool_hits = []
    for s in steps:
        if s["delta"] is None:
            continue
        for kind, label, tok, _ in s["sources"]:
            grow[kind] += tok
            if kind == "tool":
                tool_hits.append((tok * s["reads_left"], tok, label, s["n"], s["reads_left"]))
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
        p("most expensive tool results (size × calls that re-read it):")
        for carry, tok, label, n, left in tool_hits[:5]:
            p(f"  step {n:>3}  {fmt(tok):>6} × {left:<3} = {fmt(carry):>7} re-read   {label}")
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
    if tool_hits and tool_hits[0][1] >= BIG_RESULT:
        hints.append("large tool results are re-read by every later call: use Read offset/limit, "
                     "narrower Grep, `| head`, or hand the search to a subagent")
    if run["dups"]:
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
        p("        ~out = estimated from the reply text (the stream only has a placeholder "
          "output count)")
    print("\n".join(out))


# ------------------------------------------------------------------ commands


def live_progress(line, seen):
    try:
        ev = json.loads(line)
    except json.JSONDecodeError:
        return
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


def cmd_run(a):
    prompt = " ".join(a.prompt).strip()
    if not prompt and not sys.stdin.isatty():
        prompt = sys.stdin.read().strip()
    if not prompt:
        sys.exit("debug-prompt: no prompt given")

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    stream = RUNS_DIR / (stamp + ".jsonl")
    n = 1
    while stream.exists():  # two runs in the same second must not share a file
        n += 1
        stream = RUNS_DIR / f"{stamp}-{n}.jsonl"
    stream.with_suffix(".prompt.txt").write_text(prompt, encoding="utf-8")

    cmd = ["claude", "-p", "--output-format", "stream-json", "--verbose"]
    if a.model:
        cmd += ["--model", a.model]
    if a.max_turns:
        cmd += ["--max-turns", str(a.max_turns)]
    if not a.allow_writes:
        cmd += ["--disallowedTools", "Edit", "Write", "NotebookEdit"]
    env = dict(os.environ)
    env.pop("CLAUDECODE", None)  # allow running from inside a Claude Code session

    live = sys.stderr.isatty()
    seen = set()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            text=True, cwd=a.cwd, env=env)
    proc.stdin.write(prompt)
    proc.stdin.close()
    with open(stream, "w", encoding="utf-8") as f:
        for line in proc.stdout:
            f.write(line)
            if live:
                live_progress(line, seen)
    rc = proc.wait()
    print(f"raw stream saved: {stream}", file=sys.stderr)
    run = parse(load_events(stream), prompt)
    report(run, f"run {stream.name} · prompt: {clip(prompt, 60)}",
           a.last or None, a.min, a.price_in)
    return rc


def cmd_replay(a):
    path = Path(a.file).expanduser()
    prompt_file = path.with_suffix(".prompt.txt")
    prompt = prompt_file.read_text(encoding="utf-8") if prompt_file.exists() else None
    source = f"replay {path.name}" + (f" · prompt: {clip(prompt, 60)}" if prompt else "")
    report(parse(load_events(path), prompt), source, a.last or None, a.min, a.price_in)


def cmd_session(a):
    path = Path(a.id).expanduser() if a.id else None
    if path is None or not path.exists():
        project = project_dir(CWD)
        if a.id:
            path = project / f"{a.id}.jsonl"
        else:
            logs = sorted(project.glob("*.jsonl"), key=lambda f: f.stat().st_mtime, reverse=True)
            if not logs:
                sys.exit(f"debug-prompt: no session logs in {project}")
            path = logs[0]
    if not path.exists():
        sys.exit(f"debug-prompt: {path} not found")
    last = 30 if a.last is None else a.last
    report(parse(load_events(path)), f"session {path.stem}", last or None, a.min, a.price_in)


def main():
    global CWD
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
    r.add_argument("--max-turns", type=int)
    r.add_argument("--allow-writes", action="store_true",
                   help="allow Edit/Write/NotebookEdit (blocked by default)")
    r.add_argument("--cwd", default=os.getcwd(), help="directory to run the prompt in")

    rp = sub.add_parser("replay", parents=[common], help="trace a saved run stream")
    rp.add_argument("file")

    ss = sub.add_parser("session", parents=[common], help="trace an interactive session log")
    ss.add_argument("id", nargs="?", help="session id or path (default: latest)")

    a = ap.parse_args()
    if a.cmd == "run":
        CWD = a.cwd
        sys.exit(cmd_run(a))
    if a.cmd == "replay":
        cmd_replay(a)
    else:
        cmd_session(a)


if __name__ == "__main__":
    main()
