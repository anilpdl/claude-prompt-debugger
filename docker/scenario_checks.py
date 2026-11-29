"""Checks on the text of a debug_prompt.py report. Usage: scenario_checks.py REPORT CHECK

Each check prints what it saw, and exits 0 only when the report really shows it.
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys

import fake_config

ROW = re.compile(r"^\s*(\d+)\s+(main|sub\d+|side\d*)\s+([\d.]+k?)\s")


def tokens(text):
    return float(text[:-1]) * 1000 if text.endswith("k") else float(text)


def section(text, title):
    """The lines under a heading, up to the next empty line."""
    lines = text.split(title, 1)
    return lines[1].split("\n\n", 1)[0] if len(lines) == 2 else ""


def rows(text):
    return [m.groups() for m in map(ROW.match, text.splitlines()) if m]


def calls(text):
    m = re.search(r"TOTAL (\d+) calls", text)
    n = int(m.group(1)) if m else 0
    print(f"calls in TOTAL line: {n}")
    return n > 3


def growth(text):
    main = [tokens(r[2]) for r in rows(text) if r[1] == "main"]
    print(f"main thread context per call: {main}")
    return len(main) > 1 and main[-1] > main[0]


def costly(text):
    part = section(text, "most expensive tool results")
    print(part)
    return "large_log" in part


def repeated(text):
    part = section(text, "repeated tool calls")
    print(part)
    return bool(re.search(r"large_log\S* at steps \d+, \d+", part))


def subagent(text):
    line = next((x for x in text.splitlines() if x.startswith("threads:")), "")
    sub_rows = [r for r in rows(text) if r[1].startswith("sub")]
    print(f"{line!r}, {len(sub_rows)} table row(s) in a sub thread")
    return "subagent from" in line and bool(sub_rows)


def parallel(text):
    lines = [x for x in text.splitlines() if re.search(r"→ \w+\([^)]*\), \w+\(", x)]
    print("\n".join(lines) or "no call with two tools")
    return bool(lines)


def cost(text):
    total = re.search(r"TOTAL .* cost ~?\$([\d.]+)", text)
    rep = re.search(r"reported: cost \$([\d.]+)", text)
    if not (total and rep):
        print("no TOTAL cost or no reported cost")
        return False
    a, b = float(total.group(1)), float(rep.group(1))
    gap = abs(b - a) / b if b else 1
    print(f"step costs ${a}, reported ${b}, gap {100 * gap:.1f}%")
    return gap <= 0.10


def warned(text):
    """The large read must get its warning and its hint."""
    lines = [x.strip() for x in text.splitlines() if "large tool result" in x]
    print("\n".join(lines) or "no large tool result warning")
    return any(x.startswith("⚠ large tool result: Read(") for x in lines) \
        and "large tool results are re-read" in text


# Number, thread, context, delta, cache read, cache write, in, out, cost.
FULL_ROW = re.compile(r"^\s*(\d+)\s+(?:main|sub\d+|side\d*)\s+\S+\s+\S+\s+\S+\s+\S+\s+\S+"
                      r"\s+(~?)([\d.]+k?)\s+(~?)\$([\d.]+)\s")


def stream_steps(path):
    """(message id, usage) of each step of a saved stream, in the order of the report."""
    steps = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        ev = json.loads(line)
        if ev.get("type") == "assistant":
            msg = ev["message"]
            steps.setdefault(msg["id"], msg["usage"])
    return steps


def session_outputs():
    """The real output count of each message, from the session logs of this container."""
    outs = {}
    for path in glob.glob(os.path.expanduser("~/.claude/projects/**/*.jsonl"), recursive=True):
        for line in open(path, encoding="utf-8", errors="replace"):
            try:
                ev = json.loads(line)
                msg, usage = ev["message"], ev["message"]["usage"]
                outs[msg["id"]] = max(outs.get(msg["id"], 0), usage["output_tokens"])
            except (ValueError, KeyError, TypeError):
                continue
    return outs


def units(usage, output):
    """The cost of a call in base input tokens. A 1 hour cache write costs 2x, a 5 minute one 1.25x."""
    split = usage.get("cache_creation") or {}
    write_1h = split.get("ephemeral_1h_input_tokens") or 0
    write_5m = usage.get("cache_creation_input_tokens", 0) - write_1h
    return (usage.get("input_tokens", 0) + write_5m * 1.25 + write_1h * 2
            + usage.get("cache_read_input_tokens", 0) * 0.1 + output * 5)


def step_costs(text, stream=None):
    """Each row against the session log: an unmarked count must be the real one, and each cost
    must be near the cost worked out from the real count. The sum alone cannot show this."""
    stream = stream or sys.argv[3]
    steps, outs = stream_steps(stream), session_outputs()
    rows_found = [m.groups() for m in map(FULL_ROW.match, text.splitlines()) if m]
    ids = list(steps)
    if not rows_found or len(rows_found) != len(ids) or not all(i in outs for i in ids):
        print(f"{len(rows_found)} rows, {len(ids)} steps, {len(outs)} messages in the logs")
        return False
    costs = [float(r[4]) for r in rows_found]
    real_units = [units(steps[i], outs[i]) for i in ids]
    rate = sum(costs) / sum(real_units)
    good = True
    for mid, u, (n, out_mark, out, cost_mark, cost) in zip(ids, real_units, rows_found):
        want = u * rate
        print(f"step {n}: out {out_mark}{out}, real {outs[mid]}; "
              f"cost {cost_mark}{cost}, from real count {want:.5f}")
        if not out_mark and abs(tokens(out) - outs[mid]) > max(50, outs[mid] * 0.05):
            print(f"  step {n}: an unmarked count is not the real one")
            good = False
        if not cost_mark and abs(float(cost) - want) > max(0.0002, want * 0.05):
            print(f"  step {n}: an unmarked cost is not the real one")
            good = False
        if abs(float(cost) - want) > max(0.0005, want * 0.35):
            print(f"  step {n}: the cost is too far from the real one")
            good = False
    return good


def write_block(text, want):
    """want "with": the CLI blocks all the write tools. "without": it blocks none of them."""
    write_tools = {"Edit", "Write", "NotebookEdit"}
    found = set()
    for value in re.findall(r"--disallowedTools[ =](\S+)", text):
        found |= write_tools & set(value.split(","))
    print(f"write tools blocked: {sorted(found)}")
    return found == write_tools if want == "with" else not found


def trace(text):
    return [json.loads(x) for x in text.splitlines() if x.strip()]


def assistants(events):
    """Tool calls of each assistant message, joined by message id, in order."""
    found = {}
    for ev in events:
        if ev.get("type") == "assistant":
            item = found.setdefault(ev["id"], {"parent": ev.get("parent"), "tools": []})
            item["tools"] += [t for t in ev["tools"] if t not in item["tools"]]
    return found


def parallel_pair(events):
    """The two Read calls of one message, in the main thread, or None."""
    for item in assistants(events).values():
        reads = [t for t in item["tools"] if t["name"] == "Read"]
        if not item["parent"] and len(reads) >= 2:
            return reads
    return None


def trace_parallel(text):
    pair = parallel_pair(trace(text))
    print(f"two tools in one message: {pair}")
    return bool(pair)


def trace_skip(text):
    """The user stepped over one call of the pair and skipped the other."""
    events = trace(text)
    pair = parallel_pair(events) or []
    # A result with no is_error field is not an error; a call with no result at all is
    # "missing", so the check fails when the stepped call never got its result.
    errors = {r["id"]: bool(r["is_error"]) for ev in events for r in ev.get("results", [])}
    state = [errors.get(t["id"], "missing") for t in pair]
    print(f"is_error of the pair: {state}")
    return sorted(state, key=str) == [False, True]


def trace_sub(text):
    subs = [i for i in assistants(trace(text)).values() if i["parent"]]
    print(f"{len(subs)} messages in a subagent thread: {[t['name'] for i in subs for t in i['tools']]}")
    return any(t["name"] == "Read" for i in subs for t in i["tools"])


def trace_results(text):
    """The first result was not the end of the run. With nothing after it, this run did not
    test what happens past the first result, whatever else passed."""
    events = trace(text)
    kinds = [ev["type"] for ev in events]
    print(f"result events: {kinds.count('result')}")
    if "result" not in kinds:
        return False
    after = events[kinds.index("result") + 1:]
    late = {ev["id"] for ev in after if ev["type"] == "assistant"}
    print(f"assistant messages after the first result: {len(late)}")
    print("receive_response would have " + (f"lost {len(late)} steps" if late else "lost nothing"))
    return bool(late)


def trace_background(text, tool):
    """The model really asked for a background call, and did not choose a normal one."""
    names = tool.split(",")
    calls = [t for i in assistants(trace(text)).values() for t in i["tools"] if t["name"] in names]
    print(f"{tool} calls, run_in_background: {[t.get('background') for t in calls]}")
    return any(t.get("background") is True for t in calls)


def trace_idle(text):
    """The run ended on the state the CLI reports. If not, this run only tested the fallback."""
    events = trace(text)
    states = [(i, ev.get("state")) for i, ev in enumerate(events)
              if ev.get("subtype") == "session_state_changed"]
    last = max((i for i, ev in enumerate(events) if ev["type"] == "result"), default=None)
    print(f"states: {[st for _i, st in states]}, last result at {last} of {len(events)} events")
    # The idle that ends the run comes after the last result.
    return (bool(states) and states[-1][1] == "idle" and last is not None
            and states[-1][0] > last)


def trace_sleep_at_idle(text):
    """sleep 600 still ran when the CLI reported the idle state that ended the run, so a
    live background Bash did not hold the run open."""
    events = trace(text)
    states = [ev for ev in events if ev.get("subtype") == "session_state_changed"]
    print(f"states and sleep 600: {[(ev.get('state'), ev.get('sleep_600')) for ev in states]}")
    return trace_idle(text) and states[-1].get("sleep_600") is True


def trace_complete(text, logs=None):
    """The debugger shows every step of this run: the session logs have no other message."""
    events = trace(text)
    seen = set(assistants(events))
    final = next((ev for ev in events if ev["type"] == "final"), {})
    print(f"debugger steps: {final.get('steps')}, messages in its stream: {len(seen)}, "
          f"status: {final.get('status')}")
    missing = set(session_outputs() if logs is None else logs) - seen
    print(f"messages in the session logs that the debugger did not get: {sorted(missing)}")
    return (final.get("steps") == len(seen) and bool(seen) and not missing
            and str(final.get("status")).startswith("finished"))


def config_loaded(text, project=None):
    """The run read the fake config and the fake project (see fake_config.py): it ran in the
    project, it saw the fake skill, and its answer names the code word of each part. A report
    prints a baseline for any config, or for none, so the number alone cannot show this."""
    project = project if project is not None else os.environ.get("PROJECT", "")
    events = trace(text)
    init = next((ev for ev in events if ev.get("subtype") == "init"), {})
    answer = " ".join(str(ev.get("result")) for ev in events if ev.get("type") == "result")
    print(f"the run's folder: {init.get('cwd')}, wanted: {project}")
    print(f"memory paths: {init.get('memory_paths')}")
    good = bool(project) and init.get("cwd") == project
    seen = fake_config.SKILL in (init.get("skills") or [])
    print(f"the run saw the fake skill: {seen}")
    print(f"the answer: {answer[:300]!r}")
    for part, word in fake_config.WORDS.items():
        found = word in answer
        print(f"the code word of the {part} is in the answer: {found}")
        good = good and found
    return good and seen


if __name__ == "__main__":
    report = open(sys.argv[1], encoding="utf-8").read()
    check = globals()[sys.argv[2]]
    extra = sys.argv[3:] if check in (write_block, trace_background) else []
    sys.exit(0 if check(report, *extra) else 1)
