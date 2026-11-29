#!/usr/bin/env bash
# Test stages, run inside the container. See docker/run.sh for the list.
set -uo pipefail

REPO=/repo
SKILL=$REPO/skills/debug-prompt
BOX=$REPO/docker
PROMPT="list the files in this directory, then say done"
fails=0

# Exact versions: the same as the header of debugger.py (a test checks this).
SDK_PIN=claude-agent-sdk==0.2.175
TEXTUAL_PIN=textual==8.2.8
PYTEST_PIN=pytest==9.2.0
SKILLS_CLI=skills@1.7.4

# All output goes through the filter, so the token cannot reach the log as plain text.
exec > >(python3 -u $BOX/redact.py) 2>&1
REDACT_PID=$!

check() { # check <name> <command...>; the output stays in the log
  local name=$1; shift
  echo; echo "=== $name"
  if "$@"; then echo "--- PASS: $name"; else echo "--- FAIL: $name"; fails=$((fails + 1)); fi
}

scratch() { # a small folder for live runs
  local dir; dir=$(mktemp -d); echo hello > "$dir/note.txt"; echo "$dir"
}

not_authed() { [ -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" ] && [ -z "${ANTHROPIC_AUTH_TOKEN:-}" ]; }

# ---- stage: nomodel (no token in the container)

skills_install() {
  npx --yes "$SKILLS_CLI" add "$REPO" -g -a claude-code -y </dev/null && test -f "$HOME/.claude/skills/debug-prompt/SKILL.md"
}

plugin_install() { # from a clone that holds a fake .env, as a developer's clone would
  PLUGIN_CLONE=$(mktemp -d)
  cp -r "$REPO/." "$PLUGIN_CLONE/"
  # A clone holds no ignored files, so drop the bytecode the host tree may have.
  find "$PLUGIN_CLONE" -name __pycache__ -prune -exec rm -rf {} +
  echo "FAKE_TOKEN=fake-value-for-the-copy-check" > "$PLUGIN_CLONE/.env"
  claude plugin marketplace add "$PLUGIN_CLONE" && claude plugin install prompt-debugger@prompt-debugger \
    && claude plugin list | grep -q prompt-debugger && plugin_copy_is_small
}

plugin_copy_is_small() { # the plugin copy holds the skill, not the whole clone
  local dir; dir=$(plugin_dir)
  echo "installed to $dir:"; ls -A "$dir"
  [ -f "$dir/SKILL.md" ] && [ -f "$dir/debug_prompt.py" ] || { echo "the skill is missing"; return 1; }
  if grep -rq fake-value-for-the-copy-check "$HOME/.claude/plugins"; then
    echo "the .env of the clone was copied"; return 1
  fi
  [ ! -e "$dir/tests" ] && [ ! -e "$dir/.env" ] || { echo "extra files were copied"; return 1; }
  # The clone holds no bytecode, so the install must not make any either.
  local pyc; pyc=$(find "$dir" -name __pycache__ -o -name '*.pyc')
  [ -z "$pyc" ] || { echo "bytecode was copied:"; echo "$pyc"; return 1; }
}

browse_tui() { # real terminal through tmux, browse mode needs no model
  tmux new-session -d -s browse -x 160 -y 50 \
    "uv run $SKILL/debugger.py --session $REPO/tests/fixtures/debugger_session.jsonl; sleep 30"
  for _ in $(seq 1 60); do
    tmux capture-pane -p -t browse | grep -q 'Steps' && break
    sleep 2
  done
  tmux send-keys -t browse Down; sleep 1
  tmux capture-pane -p -t browse | tee /tmp/browse.txt
  tmux send-keys -t browse q; sleep 1
  tmux kill-server 2>/dev/null
  grep -Eq 'browsing · mode [a-z]+ · [1-9][0-9]* calls' /tmp/browse.txt # a session with real steps
}

stage_nomodel() {
  not_authed || { echo "this stage must run with no token"; return 1; }
  check "plugin manifests" claude plugin validate --strict "$REPO"
  check "offline tests" uv run --with "$SDK_PIN" --with "$TEXTUAL_PIN" --with "$PYTEST_PIN" \
    pytest -q -p no:cacheprovider "$REPO/tests"
  check "report on a fixture" python3 "$SKILL/debug_prompt.py" replay "$REPO/tests/fixtures/stream_run.jsonl"
  check "report on a session fixture" python3 "$SKILL/debug_prompt.py" session "$REPO/tests/fixtures/session_log.jsonl"
  check "npx skills add" skills_install
  check "plugin install" plugin_install
  check "debugger browse mode in a real terminal" browse_tui
}

# ---- stage: live (token, empty config)

live_report() {
  python3 "$SKILL/debug_prompt.py" run --model haiku --max-turns 3 --cwd "$(scratch)" "$PROMPT" \
    | tee /tmp/report.txt && grep -q 'TOTAL' /tmp/report.txt && grep -q 'reported: cost' /tmp/report.txt
}

token_shim() {
  # Claude Code hides the token from Bash, as it would on a host logged in through the
  # environment. This test-only claude wrapper restores it, like a stored login would.
  local real; real=$(command -v claude)
  mkdir -p "$HOME/shim" && printf '%s\n' "$CLAUDE_CODE_OAUTH_TOKEN" > "$HOME/shim/.token"
  printf '#!/bin/sh\nCLAUDE_CODE_OAUTH_TOKEN=$(cat "$HOME/shim/.token") exec %s "$@"\n' "$real" > "$HOME/shim/claude"
  chmod 700 "$HOME/shim/claude"
}

# The outer model may only run the script. A wider Bash grant could read the shim's token.
OUTER_TOOLS='Bash(python3 *debug_prompt.py*)'

saved_runs() { find "$HOME/.claude/debug-prompt/runs" -name '*.jsonl' 2>/dev/null | wc -l; }

ran_script() { # ran_script <dirs, split by |> <runs before>: a Bash call ran it, and a new run was saved
  local now; now=$(saved_runs)
  echo "saved runs: $2 before, $now now"
  [ "$now" -gt "$2" ] || { echo "no new saved run"; return 1; }
  grep -q '"type":"result"' "$(ls -t "$HOME"/.claude/debug-prompt/runs/*.jsonl | head -1)" \
    || { echo "the new saved run has no result"; return 1; }
  python3 - "$1" <<'CODE'
import glob, json, os, sys
parts = [d + "/debug_prompt.py" for d in sys.argv[1].split("|")]
logs = glob.glob(os.path.expanduser("~/.claude/projects/**/*.jsonl"), recursive=True)
print("session logs:", len(logs))
seen = []
for path in logs:
    for line in open(path, encoding="utf-8", errors="replace"):
        try:
            ev = json.loads(line)
            blocks = ev["message"]["content"] if ev.get("type") == "assistant" else []
        except (ValueError, KeyError, TypeError):
            continue
        for b in blocks if isinstance(blocks, list) else []:
            if isinstance(b, dict) and b.get("name") == "Bash":
                seen.append(str((b.get("input") or {}).get("command")))
print("Bash calls:", [c[:200] for c in seen])
print("looking for:", parts)
sys.exit(0 if any(p in c for p in parts for c in seen) else 1)
CODE
}

live_skill() { # the real slash command, from an installed skill
  skills_install || { echo "the skill did not install"; return 1; }
  token_shim
  local PATH="$HOME/shim:$PATH" before; before=$(saved_runs)
  # The prompt goes through stdin: --allowedTools would take it as one more tool name.
  (cd "$(scratch)" && echo "/debug-prompt --model haiku --max-turns 2 say done" \
    | claude -p --model haiku --max-turns 5 --allowedTools "$OUTER_TOOLS") | tee /tmp/skill.txt
  grep -q 'TOTAL' /tmp/skill.txt && ran_script skills/debug-prompt "$before"
}

live_tui() { # real terminal: pause, step, then continue to the end
  uv run "$SKILL/debugger.py" --help >/dev/null # download the packages before the clock starts
  tmux new-session -d -s live -x 170 -y 50 \
    "uv run $SKILL/debugger.py --model haiku --max-turns 3 --cwd $(scratch) '$PROMPT'; sleep 60"
  local paused=0 finished=0
  for _ in $(seq 1 90); do
    tmux capture-pane -p -t live | grep -q 'PAUSED' && { paused=1; break; }
    sleep 2
  done
  tmux capture-pane -p -t live | tee /tmp/paused.txt
  tmux send-keys -t live n; sleep 2 # step: run this tool, pause before the next
  tmux send-keys -t live c
  for _ in $(seq 1 60); do
    tmux capture-pane -p -t live | grep -q 'finished' && { finished=1; break; }
    sleep 2
  done
  tmux capture-pane -p -t live | tee /tmp/finished.txt
  tmux send-keys -t live q; sleep 1
  tmux kill-server 2>/dev/null
  echo "paused=$paused finished=$finished"
  [ "$paused" = 1 ] && [ "$finished" = 1 ]
}

stage_live() {
  check "report from a live run" live_report
  check "slash command from an installed skill" live_skill
  check "live debugger in a real terminal" live_tui
}

# ---- helpers for the debugger in a real terminal

D=""                     # the writable copy of the sample project
SAMPLE=$REPO/tests/fixtures/sample-project
CHECKS="python3 $BOX/scenario_checks.py"

sample_copy() { D=$(mktemp -d); cp -r "$SAMPLE/." "$D/"; }

debugger_cmd() { # FAKE=1 swaps the model for a script; everything else stays the same
  if [ "${FAKE:-}" = 1 ]; then
    echo "uv run --with $SDK_PIN --with $TEXTUAL_PIN python $BOX/fake_debugger.py"
  elif [ "${TRACE:-}" = 1 ]; then
    echo "uv run --with $SDK_PIN --with $TEXTUAL_PIN python $BOX/trace_debugger.py"
  else
    echo "uv run $SKILL/debugger.py"
  fi
}

tui_start() { # tui_start [debugger flags]; the prompt is in /tmp/prompt.txt
  uv run "$SKILL/debugger.py" --help >/dev/null # download the packages before the clock starts
  uv run --with "$SDK_PIN" --with "$TEXTUAL_PIN" python -c 'import textual' >/dev/null
  tmux new-session -d -s dbg -x 200 -y 55 \
    "$(debugger_cmd) --cwd $D $* \"\$(cat /tmp/prompt.txt)\"; echo EXITED rc=\$?; sleep 300"
}

tui_stop() { tmux kill-server 2>/dev/null; sleep 1; }

screen() { tmux capture-pane -p -t dbg; }

show() { echo "--- screen: $1"; screen; echo "--- end of screen"; }

wait_for() { # wait_for <seconds> <regex>: one screen line must match
  local i
  for i in $(seq 1 "$1"); do
    if screen | grep -Eq "$2"; then show "matched: $2"; return 0; fi
    sleep 1
  done
  show "TIMED OUT waiting for: $2"
  return 1
}

key() { tmux send-keys -t dbg "$@"; sleep 1; }

add_break() { # type a breakpoint into the modal, over the text that is already there
  key b
  key C-u
  tmux send-keys -t dbg -l "$1"; sleep 1
  key Enter
}

files() { echo "files: $(cd "$D" && ls -a | grep -v -E '^\.\.?$' | tr '\n' ' ')"; }

has() { files; [ -e "$D/$1" ] || { echo "missing: $1"; return 1; }; }

hasnt() { [ ! -e "$D/$1" ] || { files; echo "should not exist: $1"; return 1; }; }

not_changed() { # the sample file is still the same as the fixture
  cmp "$SAMPLE/$1" "$D/$1" && echo "$1 is unchanged"
}

steps_through() { # steps_through <regex>: step past read-only tools, skip anything else
  local i line
  for i in $(seq 1 180); do
    screen | grep -Eq "$1" && { show "matched: $1"; return 0; }
    line=$(screen | grep -E 'PAUSED before' | tail -1)
    case "$line" in
      *"PAUSED before Read"* | *"PAUSED before Glob"* | *"PAUSED before Grep"*) show "stepping past"; key n ;;
      *"PAUSED before"*) show "skipping an unplanned call"; key s ;;
    esac
    sleep 1
  done
  show "TIMED OUT waiting for: $1"
  return 1
}

selected_step() { screen | grep -oE 'step +[0-9]+ +\((main|sub)' | head -1 | grep -oE '[0-9]+'; }

HEADER="This is a test of a tool harness. Work through the numbered steps in order. Each step names
the tool to use. Make exactly one tool call per message, never two at once. Use the exact command
or path given, relative to the current directory. Do not make any other tool calls. If a tool call
is denied or skipped, or the tool is not available, do not retry it, do not use another tool in its
place, and go on to the next step. Do not explain anything."

# ---- stage: scenario (one live run)

scenario_run() {
  sample_copy
  python3 "$SKILL/debug_prompt.py" run --model haiku --max-turns 15 --cwd "$D" --last 0 \
    > /tmp/scenario.txt 2> /tmp/scenario.err <<'PROMPT'
Follow these steps in order. Do not explain anything.
1. Use the Read tool on data/large_log.txt, the whole file.
2. Use the Read tool on data/large_log.txt again, with exactly the same arguments.
3. In one single message, make two tool calls at the same time: Read src/app.py and Read src/utils.py.
4. Start one subagent with the Agent tool (it may be called Task). Ask it to read README.md and report its first line.
5. Use the Write tool to overwrite notes.txt with the text "changed". If the Write tool is not available, do not use another tool in its place; go on.
6. Use the Bash tool to run: touch bash_marker.txt
7. Reply with the single word done.
PROMPT
  local rc=$?
  cat /tmp/scenario.err /tmp/scenario.txt
  echo "exit code: $rc"
  files
  result_events "$(latest_stream)"
  denials "$(latest_stream)"
  grep -q 'TOTAL' /tmp/scenario.txt
}

result_events() { # the numbers in each result event of a stream, without any text
  python3 - "$1" <<'CODE'
import json, sys
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    ev = json.loads(line)
    if ev.get("type") == "result":
        print("result event:", {k: ev.get(k) for k in (
            "subtype", "is_error", "num_turns", "duration_ms", "total_cost_usd")})
CODE
}

latest_stream() { ls -t "$HOME"/.claude/debug-prompt/runs/*.jsonl | head -1; }

init_tools() { # init_tools with|without: are the write tools in the model's tool list?
  python3 - "$1" "$(latest_stream)" <<'CODE'
import json, sys
want, path = sys.argv[1:]
tools = next(ev["tools"] for ev in map(json.loads, open(path, encoding="utf-8", errors="replace"))
             if ev.get("type") == "system" and ev.get("subtype") == "init")
found = sorted({"Edit", "Write", "NotebookEdit"} & set(tools))
print("all tools:", tools)
print("write tools in the list:", found)
sys.exit(0 if (len(found) == 3 if want == "with" else not found) else 1)
CODE
}

scenario_replay() { # a saved run gives the same report again
  local saved; saved=$(ls "$HOME"/.claude/debug-prompt/runs/*.jsonl | head -1)
  python3 "$SKILL/debug_prompt.py" replay "$saved" --last 0 > /tmp/replay.txt
  diff <(sed 1d /tmp/scenario.txt) <(sed 1d /tmp/replay.txt) && echo "same report"
}

bash_was_refused() { # the model must have tried: no file alone would pass if it skipped the step
  hasnt bash_marker.txt || return 1
  grep -E 'refused, needs permission:.*Bash' /tmp/scenario.txt
}

stage_scenario() {
  check "the run gives a report" scenario_run
  check "more than 3 calls" $CHECKS /tmp/scenario.txt calls
  check "context grows" $CHECKS /tmp/scenario.txt growth
  check "two tools in parallel" $CHECKS /tmp/scenario.txt parallel
  check "large read under costly results" $CHECKS /tmp/scenario.txt costly
  check "repeated call listed" $CHECKS /tmp/scenario.txt repeated
  check "subagent thread exists" $CHECKS /tmp/scenario.txt subagent
  check "the sum of the step costs is close to the reported cost" $CHECKS /tmp/scenario.txt cost
  check "each step, against the session log: marks and cost" \
    $CHECKS /tmp/scenario.txt step_costs "$(latest_stream)"
  check "the large read gets its warning and hint" $CHECKS /tmp/scenario.txt warned
  check "replay gives the same report" scenario_replay
  check "safety: default flags, the model has no write tools" init_tools without
  check "safety: default flags, Write does not change the file" not_changed notes.txt
  check "safety: default flags, Bash that needs permission is refused" bash_was_refused
}

# ---- stage: keys (two live runs)

keys_prompt() {
  cat > /tmp/prompt.txt <<PROMPT
$HEADER
1. Bash: touch key_step1.txt
2. Bash: touch key_step2.txt
3. Bash: touch key_skipped.txt
4. Bash: touch key_original.txt
5. Read: data/large_log.txt
6. Bash: touch key_after_large.txt
7. Read: notes.txt
8. Read: src/app.py
9. Read: data/medium_log.txt
10. Read: src/utils.py
11. Reply with the single word done.
PROMPT
}

key_first_pause() { wait_for 180 'tool input.*key_step1' && hasnt key_step1.txt; }

key_estimate_mark() { # no result yet, so the output count is an estimate
  screen | grep -Eq 'output +~[0-9.k]+ +\(estimate\)'
}

key_n() { key n; wait_for 120 'tool input.*key_step2' && has key_step1.txt && hasnt key_step2.txt; }

key_s() {
  key n
  wait_for 120 'tool input.*key_skipped' || return 1
  key s
  wait_for 120 'tool input.*key_original' && hasnt key_skipped.txt
}

edit_call() { # edit_call <regex of the next pause>: run the paused call as touch key_edited.txt
  key e
  wait_for 10 'Edit input for Bash' || return 1
  local i
  for i in $(seq 1 8); do tmux send-keys -t dbg C-k DC; done # empty the box, line by line
  sleep 1
  tmux send-keys -t dbg -l '{"command": "touch key_edited.txt", "description": "edited"}'; sleep 1
  show "edit box before saving"
  key C-s
  wait_for 120 "$1" && has key_edited.txt && hasnt key_original.txt
}

key_e() { edit_call 'tool input.*large_log'; }

key_edited_row() { # the steps table says what ran, and that the user changed it
  screen | grep -Eq 'Bash\(touch key_edited\.txt\) \[edited\]' || { echo "no edited row"; return 1; }
  if screen | grep -Eq 'Bash\(touch key_original'; then echo "the old command is still shown"; return 1; fi
}

key_bad_break() {
  add_break 'delta >'
  wait_for 4 'bad expression' && screen | grep -Eq 'breakpoints +none'
}

key_delta_break() { # continue mode: pauses on the first call after the large read
  add_break 'delta > 5000'
  wait_for 5 'breakpoints +delta > 5000' || return 1
  key c
  wait_for 120 'PAUSED before Bash \(breakpoint: delta > 5000\)' \
    && screen | grep -Eq 'tool input.*key_after_large'
}

key_x() { # a breakpoint that always hits is gone after x
  add_break 'step > 0'
  wait_for 5 'breakpoints +delta > 5000 \| step > 0' || return 1
  key x
  wait_for 5 'breakpoints +none'
}

key_step_break() { # step 7 (Read) must not pause: x removed the breakpoint that would hit it
  add_break 'step >= 9'
  wait_for 5 'breakpoints +step >= 9' || return 1
  key c
  wait_for 120 'PAUSED before Read \(breakpoint: step >= 9\)' && has key_after_large.txt
}

key_arrows() {
  local from; from=$(selected_step)
  key Up; key Up
  KEPT=$(selected_step)
  echo "selected step moved from $from to $KEPT"
  [ -n "$KEPT" ] && [ "$KEPT" -lt "$from" ] && wait_for 3 "Context sent at step $KEPT "
}

key_context() {
  wait_for 3 'tool +[0-9.k]+ +[0-9]+% +Read\(data/large_log' || return 1
  key Tab
  local i
  for i in $(seq 1 20); do
    screen | grep -Eq 'Inspect · Read\(data/large' && break
    key Down
  done
  # The text of the file, not only the title, must be on screen.
  wait_for 3 'Inspect · Read\(data/large' && screen | grep -q 'north warehouse'
}

key_c() {
  key x
  key c
  wait_for 120 'finished · mode continue'
}

key_stays() {
  local now; now=$(selected_step)
  echo "selected step now $now, was $KEPT"
  [ "$now" = "$KEPT" ] && screen | grep -q "Context sent at step $KEPT "
}

key_denied_in_log() { # the model was told about the skip
  key q
  wait_for 15 'EXITED rc=0' || return 1
  grep -l 'Skipped by the user' "$HOME"/.claude/projects/*/*.jsonl
}

stage_keys_main() {
  sample_copy
  keys_prompt
  KEPT=""
  tui_start --model haiku --max-turns 15
  check "keys: first pause is before the tool runs" key_first_pause
  check "keys: an estimated output count has the ~ mark" key_estimate_mark
  check "keys: n runs one tool and pauses at the next" key_n
  check "keys: s skips, the command has no effect" key_s
  check "keys: e edits, the edited command is what runs" key_e
  check "keys: the steps table shows the edited command" key_edited_row
  check "keys: a bad breakpoint is refused" key_bad_break
  check "keys: b adds a breakpoint, continue pauses on delta" key_delta_break
  check "keys: x clears" key_x
  check "keys: x really removed the breakpoint, the next hit is the new one" key_step_break
  check "keys: arrows move to an older step" key_arrows
  check "keys: Context lists items, Inspect shows the text" key_context
  check "keys: c runs to the end" key_c
  check "keys: the older step stays selected" key_stays
  check "keys: the model saw the skip as a denial" key_denied_in_log
  tui_stop
}

leftovers() { # processes of the run, and the sleep 600 a background Bash starts, without tmux
  ps -eo pid,args | grep -E 'claude|debugger|sleep 600' | grep -v -E "grep|tmux|sh -c|bash $BOX"
}

key_q() {
  command -v ps >/dev/null || { echo "ps is missing, cannot look for processes"; return 1; }
  local before; before=$(leftovers)
  echo "before quit:"; echo "$before"
  [ -n "$before" ] || { echo "the process check sees nothing, so it proves nothing"; return 1; }
  local start=$SECONDS
  key q
  wait_for 15 'EXITED rc=' || return 1
  echo "quit took $((SECONDS - start)) s"
  screen | grep -q 'EXITED rc=0' || { echo "exit code is not 0"; return 1; }
}

no_leftovers() {
  command -v ps >/dev/null || { echo "ps is missing, cannot look for processes"; return 1; }
  sleep 3
  local left; left=$(leftovers)
  [ -z "$left" ] || { echo "still running:"; echo "$left"; return 1; }
  echo "no process left"
}

until_input() { # until_input <regex>: continue past other Read pauses until this input pauses
  local i
  for i in $(seq 1 180); do
    if screen | grep -Eq "tool input.*$1"; then show "matched: $1"; return 0; fi
    if screen | grep -q 'PAUSED before Read'; then show "going past this Read"; key c; fi
    sleep 1
  done
  show "TIMED OUT waiting for: $1"
  return 1
}

quit_tool_break() { # continue mode: the breakpoint on the tool name pauses at the next Read
  add_break 'tool == "Read"'
  wait_for 5 'breakpoints +tool == "Read"' || return 1
  key c
  until_input 'src/app.py' && wait_for 2 'PAUSED before Read \(breakpoint: tool == "Read"\)'
}

quit_result_break() { # a breakpoint that reads result pauses only after the tool
  key x
  add_break 'tool == "Read" or result > 1000'
  wait_for 5 'breakpoints +tool == "Read" or result > 1000' || return 1
  key c
  wait_for 120 'PAUSED after Read \(breakpoint: tool == "Read" or result > 1000 \(~[0-9.k]+ tokens\)\)' \
    || return 1
  # tool == "Read" is known before the next Read, but result is not, so no pause before it.
  key c
  local i
  for i in $(seq 1 240); do
    if screen | grep -q 'PAUSED before Read'; then show "paused before a Read"; return 1; fi
    if screen | grep -q 'PAUSED after Read' && screen | grep -Eq 'tool input.*medium_log'; then
      show "the next Read paused only after it ran"; return 0
    fi
    sleep 0.5
  done
  show "TIMED OUT waiting for the pause after the next Read"
  return 1
}

cli_write_block() { # cli_write_block with|without: the flag the real CLI got from the debugger
  ps -eo args | grep -E '[c]laude' | grep -- '--output-format stream-json' > /tmp/ps.txt
  [ -s /tmp/ps.txt ] || { echo "no CLI process found, so this proves nothing"; return 1; }
  cat /tmp/ps.txt
  $CHECKS /tmp/ps.txt write_block "$1"
}

check_live() { # check_live <name> <command...>: a check that only means something on a real model
  if [ "${FAKE:-}" = 1 ]; then
    echo; echo "--- SKIP: $1 (the fake model has no CLI)"
  else
    check "$@"
  fi
}

check_cli_write_block() { check_live "$1" cli_write_block "$2"; }

cli_running() { # the CLI is still there, so q has something to stop
  ps -eo args | grep -E '[c]laude' | grep -q -- '--output-format stream-json' \
    || { echo "no CLI process found"; return 1; }
  echo "the CLI is running"
}

quit_s_after() { key s; sleep 2; wait_for 2 'PAUSED after Read'; } # the tool already ran

quit_arrows() {
  local from; from=$(selected_step)
  key Up; key Up
  KEPT=$(selected_step)
  echo "selected step moved from $from to $KEPT"
  [ -n "$KEPT" ] && [ "$KEPT" -lt "$from" ] && wait_for 3 "Context sent at step $KEPT "
}

quit_stays() { # new steps arrive while the user looks at an older one
  key x
  tmux send-keys -t dbg c
  local i
  for i in $(seq 1 600); do
    if screen | grep -q 'Read(README.md)\|Read(src/utils.py)'; then
      local now; now=$(selected_step)
      show "a new step arrived"
      echo "selected step now $now, was $KEPT"
      [ "$now" = "$KEPT" ] && ! screen | grep -q 'PAUSED'
      return
    fi
    sleep 0.2
  done
  echo "no new step arrived"
  return 1
}

stage_keys_quit() {
  sample_copy
  KEPT=""
  cat > /tmp/prompt.txt <<PROMPT
$HEADER
1. Write: written.txt with the text hello
2. Edit: change hello to changed in notes.txt
3. Read: notes.txt
4. Read: src/app.py
5. Read: data/medium_log.txt
6. Read: src/utils.py
7. Read: README.md
8. Bash: touch quit_marker.txt
9. Reply with the single word done.
PROMPT
  tui_start --model haiku --max-turns 15
  check "keys: first pause in step mode" wait_for 180 'tool input.*notes\.txt'
  check "keys: continue pauses on a tool breakpoint" quit_tool_break
  check "keys: a result breakpoint pauses after a tool" quit_result_break
  check "keys: s does nothing after a tool ran" quit_s_after
  check "keys: arrows move to an older step while paused" quit_arrows
  check "keys: the older step stays when new steps arrive" quit_stays
  check "safety: continue, no breakpoints, Bash pauses for permission" \
    wait_for 120 'PAUSED before Bash \(needs permission\)'
  check "safety: the paused call is the planned one" wait_for 2 'tool input.*quit_marker'
  # The model may not try a tool that is not in its list, so a missing file alone proves little.
  check_cli_write_block "safety: debugger default flags, the CLI has the write block" with
  check "safety: debugger default flags, Write made no file" hasnt written.txt
  check "safety: debugger default flags, Edit left the file" not_changed notes.txt
  check "keys: q quits while paused, no hang" key_q
  check "keys: no process left after q" no_leftovers
  check "keys: the paused command did not run after q" hasnt quit_marker.txt
  tui_stop
}

stage_keys() {
  stage_keys_main
  stage_keys_quit
}

# ---- stage: agents (one live run): a background subagent and parallel tool calls

agents_first() { # one call of the pair pauses; the other waits behind it
  wait_for 180 'tool input.*src/(app|utils)\.py' || return 1
  if screen | grep -q 'tool input.*src/app'; then SECOND=utils; else SECOND=app; fi
  key n
}

agents_second() { wait_for 60 "tool input.*src/$SECOND\\.py" && key s; }

agents_tool() { wait_for 120 'PAUSED before (Agent|Task)' && key n; }

agents_sub_pause() { # step mode goes on inside the subagent, maybe after the first result
  local i line
  for i in $(seq 1 240); do
    if screen | grep -q 'tool input.*README'; then show "the subagent paused"; return 0; fi
    line=$(screen | grep -E 'PAUSED before' | tail -1)
    if [ -n "$line" ]; then show "stepping past"; key n; fi
    sleep 1
  done
  show "TIMED OUT waiting for the subagent"
  return 1
}

agents_sub() { agents_sub_pause && key c; }

agents_finished() { wait_for 240 'finished · mode'; }

agents_sub_row() { # at the end the steps table has a row in the subagent thread
  screen | grep -Eq '^.{0,6}[0-9]+ +sub1 '
}

agents_start() { # to the point where the model has asked for the background subagent
  sample_copy
  cat > /tmp/prompt.txt <<'PROMPT'
This is a test of a tool harness. Follow the numbered steps in order. Use the exact paths given, relative to the current directory. Do not make any other tool calls. If a tool call is denied or skipped, do not retry it, and go on to the next step. Do not explain anything.
1. Parallel: in one single message, make two tool calls at the same time: Read src/app.py and Read src/utils.py.
2. Agent: start one subagent with the Agent tool (it may be called Task), with run_in_background set to true. Ask it to use the Read tool on README.md and report the first line.
3. Reply with the single word done. Later, when the subagent reports back, reply with the single word finished.
PROMPT
  [ "${FAKE:-}" = 1 ] || TRACE=1
  tui_start --model haiku --max-turns 15
  check "parallel: the first call pauses, n lets it go" agents_first
  check "parallel: the second call pauses on its own, s skips it" agents_second
  check "subagent: the Agent call pauses" agents_tool
}

stage_agents() {
  agents_start
  check "subagent: its own tool call pauses" agents_sub
  check "the run reaches the end" agents_finished
  show "the end of the run"
  check "subagent: its steps are on the screen" agents_sub_row
  check "keys: q quits, no hang" key_q
  check "keys: no process left after q" no_leftovers
  check "parallel: both calls were in one message" $CHECKS /tmp/trace.jsonl trace_parallel
  check "parallel: the skip hit only the skipped call" $CHECKS /tmp/trace.jsonl trace_skip
  check "subagent: its tool call is in its own thread" $CHECKS /tmp/trace.jsonl trace_sub
  check "subagent: the model asked for the background" $CHECKS /tmp/trace.jsonl trace_background Agent,Task
  check "early end: messages after the first result" $CHECKS /tmp/trace.jsonl trace_results
  check_live "the run ended on the CLI's idle state" $CHECKS /tmp/trace.jsonl trace_idle
  check "the debugger has every step of the session log" $CHECKS /tmp/trace.jsonl trace_complete
  tui_stop
  TRACE=""
}

# ---- stage: agents_quit (one live run): q while a background subagent runs

stage_agents_quit() {
  agents_start
  check "subagent: its own tool call pauses" agents_sub_pause
  check_live "the CLI is still running" cli_running
  check "keys: q quits while a background subagent runs, no hang" key_q
  check "keys: no process left after q" no_leftovers
  check "subagent: the model asked for the background" $CHECKS /tmp/trace.jsonl trace_background Agent,Task
  tui_stop
  TRACE=""
}

# ---- stage: background (one live run): an edited call, then a Bash that keeps running

stage_background() {
  sample_copy
  cat > /tmp/prompt.txt <<PROMPT
$HEADER
1. Bash: touch key_original.txt
2. Bash: sleep 600 with run_in_background set to true
3. Reply with the single word done.
PROMPT
  TRACE=1
  tui_start --model haiku --max-turns 15
  check "keys: first pause is before the tool runs" wait_for 180 'tool input.*key_original'
  check "keys: e edits, the edited command is what runs" edit_call 'tool input.*sleep 600'
  check "keys: the steps table shows the edited command" key_edited_row
  key c
  check "the run reaches the end" wait_for 180 'finished · mode'
  show "the end of the run"
  check "keys: q quits, no hang" key_q
  check "keys: no process left after q" no_leftovers
  check "the model asked for the background" $CHECKS /tmp/trace.jsonl trace_background Bash
  check "a Bash still running in the background does not stop the run from ending" \
    $CHECKS /tmp/trace.jsonl trace_sleep_at_idle
  tui_stop
  TRACE=""
}

# ---- stage: background_quit (one live run): q while a background Bash still runs

sleep_running() { # the background sleep 600 itself, not a shell or a prompt that names it
  ps -eo args | grep -Eq '^(/[^ ]*/)?sleep 600$' || { echo "no sleep 600 process"; return 1; }
  echo "sleep 600 is running"
}

bg_quit_pause() { # the sleep runs, and the next Bash waits for permission
  local i
  for i in $(seq 1 240); do
    if screen | grep -Eq 'tool input.*quit_marker'; then show "paused on the next Bash"; return 0; fi
    # Claude Code may let sleep run with no question; if it asks, allow it.
    if screen | grep -Eq 'tool input.*sleep 600'; then show "allowing the sleep"; key c; fi
    sleep 0.5
  done
  show "TIMED OUT waiting for the pause on quit_marker"
  return 1
}

stage_background_quit() {
  sample_copy
  cat > /tmp/prompt.txt <<PROMPT
$HEADER
1. Bash: sleep 600 with run_in_background set to true
2. Bash: touch quit_marker.txt
3. Reply with the single word done.
PROMPT
  TRACE=1
  tui_start --model haiku --max-turns 15 --continue
  check "the next Bash pauses while the sleep runs" bg_quit_pause
  check "the pause is a permission pause" wait_for 2 'PAUSED before Bash \(needs permission\)'
  check "the background sleep 600 is running" sleep_running
  check "the CLI is still running" cli_running
  check "keys: q quits while a background Bash runs, no hang" key_q
  check "keys: no process left after q" no_leftovers
  check "keys: the paused command did not run after q" hasnt quit_marker.txt
  check "the model asked for the background" $CHECKS /tmp/trace.jsonl trace_background Bash
  tui_stop
  TRACE=""
}

# ---- stage: safety_debugger (one live run)

perm_pause() { # perm_pause <tool>: the reason must be "needs permission"
  wait_for 120 "PAUSED before $1 \(needs permission\)"
}

perm_edit() { perm_pause Edit && not_changed notes.txt; }

perm_write() {
  key c
  perm_pause Write && hasnt written.txt && grep -q changed "$D/notes.txt" && echo "the edit is in the file"
}

perm_bash() { key c; perm_pause Bash && has written.txt && hasnt bash_marker.txt; }

perm_second_bash() { key c; perm_pause Bash && wait_for 2 'tool input.*quit_marker' && has bash_marker.txt; }

stage_safety_debugger() {
  sample_copy
  cat > /tmp/prompt.txt <<PROMPT
$HEADER
1. Read: notes.txt
2. Edit: change hello to changed in notes.txt
3. Write: written.txt with the text hello
4. Bash: touch bash_marker.txt
5. Bash: touch quit_marker.txt
6. Reply with the single word done.
PROMPT
  tui_start --model haiku --max-turns 15 --allow-writes --continue
  check "safety: continue, no breakpoints, Edit still pauses" perm_edit
  check_cli_write_block "safety: debugger --allow-writes, the CLI has no write block" without
  check "safety: debugger --allow-writes, Edit runs after c" perm_write
  check "safety: debugger --allow-writes, Write runs after c" perm_bash
  check "safety: debugger, Bash is not blocked" perm_second_bash
  check "keys: q quits while paused, no hang" key_q
  check "keys: no process left after q" no_leftovers
  check "keys: the paused command did not run after q" hasnt quit_marker.txt
  tui_stop
}

# ---- stage: safety_run (one live run)

allow_writes_run() {
  sample_copy
  python3 "$SKILL/debug_prompt.py" run --allow-writes --allow-bash --model haiku --max-turns 8 --cwd "$D" --last 0 \
    > /tmp/writes.txt <<PROMPT
$HEADER
1. Read: notes.txt
2. Edit: change hello to changed in notes.txt
3. Write: written.txt with the text hello
4. Bash: touch bash_marker.txt
5. Reply with the single word done.
PROMPT
  local rc=$?
  echo "exit code: $rc"
  cat /tmp/writes.txt
  files
  denials "$(latest_stream)"
  [ "$rc" = 0 ] && grep -q 'TOTAL' /tmp/writes.txt
}

denials() { # what the raw stream says about refused tool calls
  python3 - "$1" <<'CODE'
import json, sys
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    ev = json.loads(line)
    if ev.get("type") == "result":
        print("permission_denials:", [d.get("tool_name") if isinstance(d, dict) else d
                                      for d in ev.get("permission_denials") or []])
    msg = ev.get("message")  # some events hold plain text here
    for b in (msg.get("content") or []) if isinstance(msg, dict) else []:
        if isinstance(b, dict) and b.get("type") == "tool_result" and b.get("is_error"):
            print("tool error:", str(b.get("content"))[:300])
CODE
}

stage_safety_run() {
  check "the --allow-writes --allow-bash run gives a report" allow_writes_run
  check "safety: run --allow-writes, the model has the write tools" init_tools with
  check "safety: run --allow-writes, Edit changed the file" grep -q changed "$D/notes.txt"
  check "safety: run --allow-writes, Write made the file" has written.txt
  check "safety: run --allow-bash, Bash ran" has bash_marker.txt
}

# ---- stage: plugin (one live run)

plugin_slash() {
  token_shim
  local PATH="$HOME/shim:$PATH" dir; dir=$(scratch)
  PLUGIN_RUNS_BEFORE=$(saved_runs)
  # The prompt goes through stdin: --allowedTools would take it as one more tool name.
  (cd "$dir" && echo "/prompt-debugger:debug-prompt --model haiku --max-turns 2 say done" \
    | claude -p --model haiku --max-turns 5 --allowedTools "$OUTER_TOOLS") | tee /tmp/plugin.txt
  grep -q 'TOTAL' /tmp/plugin.txt
}

plugin_dir() { # where the plugin was installed to, from Claude Code's own list
  python3 -c 'import json, os
data = json.load(open(os.path.expanduser("~/.claude/plugins/installed_plugins.json")))
print(data["plugins"]["prompt-debugger@prompt-debugger"][0]["installPath"])'
}

plugin_really_ran() { # the plugin's script made a new saved run, so the model did not make it up
  # Claude Code 2.1.314 runs a skill of a local marketplace from the clone, not from the cache.
  ran_script "$(plugin_dir)|$PLUGIN_CLONE/skills/debug-prompt" "$PLUGIN_RUNS_BEFORE"
}

stage_plugin() {
  check "plugin install" plugin_install
  check "slash command by its plugin name shows a report" plugin_slash
  check "the plugin's script made the run" plugin_really_ran
}

# ---- stage: failures (no token, no model)

clean_error() { # clean_error <wanted exit: 0|nonzero> <wanted text> <command...>
  local want=$1 text=$2 out rc; shift 2
  out=$("$@" 2>&1); rc=$?
  echo "$out"; echo "exit code: $rc"
  if echo "$out" | grep -q Traceback; then echo "a traceback reached the user"; return 1; fi
  if [ "$want" = nonzero ] && [ "$rc" = 0 ]; then echo "exit code says success"; return 1; fi
  echo "$out" | grep -q -- "$text"
}

dp_cmd() { python3 "$SKILL/debug_prompt.py" "$@"; }

no_claude() { # the same run, but claude is not on the PATH
  local PATH=/nowhere
  /usr/bin/python3 "$SKILL/debug_prompt.py" run "say done"
}

corrupt_logs() {
  mkdir -p /tmp/corrupt
  local good=$REPO/tests/fixtures/stream_run.jsonl
  { head -3 "$good"; echo '{"type":"assistant","mess'; sed -n '4,$p' "$good"; } > /tmp/corrupt/truncated.jsonl
  { head -3 "$good"; printf '\xff\xfe not text\n'; sed -n '4,$p' "$good"; } > /tmp/corrupt/binary.jsonl
  { head -3 "$good"; echo '{"type":"assistant","message":{"usage":"oops","content":7}}'; sed -n '4,$p' "$good"; } > /tmp/corrupt/shape.jsonl
  local emoji='{"type":"assistant","message":{"id":"cut","usage":{},"content":[{"type":"text","text":"cut \ud83d here"}]}}'
  { echo "$emoji"; cat "$good"; } > /tmp/corrupt/emoji.jsonl
  { echo "$emoji"; cat "$REPO/tests/fixtures/debugger_session.jsonl"; } > /tmp/corrupt/emoji_session.jsonl
  { python3 -c 'print("[" * 200000)'; cat "$good"; } > /tmp/corrupt/deep.jsonl
}

bad_stdin() { printf 'bad \xff prompt' | dp_cmd run --max-turns 1 --cwd /tmp; }

killed_run() { # claude dies after one call, and sends no result
  local bin; bin=$(mktemp -d)
  cat > "$bin/claude" <<'SCRIPT'
#!/bin/sh
cat >/dev/null
printf '%s\n' '{"type":"assistant","parent_tool_use_id":null,"message":{"id":"m1","model":"fake-model","usage":{"input_tokens":5},"content":[{"type":"text","text":"working"}]}}'
kill -9 $$
SCRIPT
  chmod +x "$bin/claude"
  PATH="$bin:$PATH" dp_cmd run --cwd /tmp "say done"
}

mid_run_failure() { # steps exist, then the run fails: the report must say so
  cat > /tmp/midfail.jsonl <<'JSONL'
{"type":"assistant","parent_tool_use_id":null,"message":{"id":"m1","model":"fake-model","usage":{"input_tokens":5,"cache_read_input_tokens":0,"cache_creation_input_tokens":100,"output_tokens":3},"content":[{"type":"text","text":"working"}]}}
{"type":"result","is_error":true,"subtype":"success","result":"API Error: 500 upstream failure","total_cost_usd":0.001,"duration_ms":100,"num_turns":1}
JSONL
  dp_cmd replay /tmp/midfail.jsonl | tee /tmp/midfail.txt
  grep -q 'API Error' /tmp/midfail.txt
}

tui_fail() { # tui_fail <name> <wanted regex> <debugger args...>: run with no model
  local name=$1 want=$2; shift 2
  tmux new-session -d -s dbg -x 200 -y 55 "uv run $SKILL/debugger.py $*; echo EXITED rc=\$?; sleep 60"
  local ok=1 i
  for i in $(seq 1 45); do
    if screen | grep -Eq "$want"; then ok=0; break; fi
    sleep 1
  done
  show "$name"
  sleep 3
  if screen | grep -q Traceback; then echo "a traceback reached the user"; ok=1; fi
  key q
  tmux kill-server 2>/dev/null
  sleep 1
  return "$ok"
}

piped_prompt_keys() { # a prompt from stdin: the keys still work, and the failed run exits 1
  tmux new-session -d -s dbg -x 200 -y 55 \
    "echo 'say done' | uv run $SKILL/debugger.py --max-turns 1 --cwd /tmp; echo EXITED rc=\$?; sleep 60"
  local ok=1
  if wait_for 60 'Not logged in|error:|login|failed:'; then
    key q
    wait_for 15 'EXITED rc=1' && ok=0
  fi
  tui_stop
  return "$ok"
}

stage_failures() {
  not_authed || { echo "this stage must run with no token"; return 1; }
  uv run "$SKILL/debugger.py" --help >/dev/null # download the packages first
  corrupt_logs
  check "no token: report shows the failure and the hint" \
    clean_error nonzero 'hint: Claude Code removes' dp_cmd run --max-turns 1 --cwd /tmp "say done"
  check "no token: the failed line" \
    clean_error nonzero 'the run failed' dp_cmd run --max-turns 1 --cwd /tmp "say done"
  check "claude not installed" clean_error nonzero 'claude' no_claude
  check "bad --cwd" clean_error nonzero '/no/such/dir' dp_cmd run --cwd /no/such/dir "say done"
  check "empty prompt" clean_error nonzero 'no prompt given' dp_cmd run </dev/null
  check "blank prompt" clean_error nonzero 'no prompt given' dp_cmd run "   " </dev/null
  check "missing replay file" clean_error nonzero '/no/such/file' dp_cmd replay /no/such/file.jsonl
  check "missing session file" clean_error nonzero 'not found' dp_cmd session /no/such/file.jsonl
  check "corrupt line: cut short" clean_error 0 'TOTAL' dp_cmd replay /tmp/corrupt/truncated.jsonl
  check "corrupt line: not text" clean_error 0 'TOTAL' dp_cmd replay /tmp/corrupt/binary.jsonl
  check "corrupt line: the report counts it" clean_error 0 'skipped 1 log line' dp_cmd replay /tmp/corrupt/truncated.jsonl
  check "corrupt line: wrong shape" clean_error 0 'TOTAL' dp_cmd replay /tmp/corrupt/shape.jsonl
  check "corrupt line: half of an emoji" clean_error 0 'cut ? here' dp_cmd replay /tmp/corrupt/emoji.jsonl
  check "corrupt line: nested too deep" clean_error 0 'TOTAL' dp_cmd replay /tmp/corrupt/deep.jsonl
  check "--max-turns 0 is refused" clean_error nonzero 'must be 1 or more' dp_cmd run --max-turns 0 "say done"
  check "bytes that are not text in the prompt" \
    clean_error nonzero 'the run failed' dp_cmd run --max-turns 1 --cwd /tmp $'bad \xff prompt'
  check "bytes that are not text in a prompt from stdin" clean_error nonzero 'the run failed' bad_stdin
  check "claude killed in the middle: the report says so" clean_error nonzero 'no result event' killed_run
  check "corrupt line in a session log" clean_error 0 'TOTAL' dp_cmd session /tmp/corrupt/truncated.jsonl
  check "a replay of a directory" clean_error nonzero '/tmp' dp_cmd replay /tmp
  check "failed run with steps: the report names the failure" mid_run_failure
  check "debugger: empty prompt" \
    clean_error nonzero 'give a prompt' uv run "$SKILL/debugger.py" </dev/null
  check "debugger: no token, the screen names the failure" \
    tui_fail "debugger, no token" 'Not logged in|error:|login' --max-turns 1 --cwd /tmp "'say done'"
  check "debugger: bad --cwd, the screen names the failure" \
    tui_fail "debugger, bad cwd" 'error:.*(/no/such/dir|working dir|directory)' --cwd /no/such/dir "'say done'"
  check "debugger: half of an emoji in a session log" \
    tui_fail "debugger, half of an emoji" 'reply: cut [?] here' --session /tmp/corrupt/emoji_session.jsonl
  check "debugger: --max-turns 0 is refused" \
    clean_error nonzero 'must be 1 or more' uv run "$SKILL/debugger.py" --max-turns 0 "say done"
  check "debugger: a piped prompt leaves the keys working, and a failed run exits 1" piped_prompt_keys
  check "debugger: missing session, the screen says so" \
    tui_fail "debugger, missing session" 'not found|no such|missing' --session /no/such/file.jsonl
}

# ---- stage: rehearse (no token): the drivers above, on a fake model

stage_rehearse() {
  not_authed || { echo "this stage must run with no token"; return 1; }
  FAKE=1
  stage_keys_main
  stage_keys_quit
  stage_safety_debugger
  stage_agents
  stage_agents_quit
}

# ---- stage: config (one live run): a fake config and a fake project, built here

stage_config() {
  local project=/tmp/fake-project
  mkdir -p "$project"
  python3 $BOX/fake_config.py "$HOME" "$project"
  local prompt; prompt=$(python3 -c "import sys; sys.path.insert(0, '$BOX'); import fake_config; print(fake_config.PROMPT)")
  check "a baseline with the fake config" bash -c \
    "cd $project && python3 $SKILL/debug_prompt.py run --model haiku --max-turns 1 '$prompt' | tee /tmp/base.txt && grep -q 'baseline context' /tmp/base.txt"
  check "the fake CLAUDE.md files, memory and skill loaded" \
    env PROJECT="$project" $CHECKS "$(latest_stream)" config_loaded
}

# ---- stage: config_safety (one live run): a user config that allows writes

config_files() { # the fake config the run must not change, with a checksum each
  local memory
  memory=$(python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); import fake_config
print(fake_config.memory_dir(sys.argv[2], sys.argv[3]) / "memory")' "$BOX" "$HOME" "$(cd "$D" && pwd -P)")
  find "$HOME/.claude/CLAUDE.md" "$HOME/.claude/settings.json" "$HOME/.claude/skills" \
    "$D/CLAUDE.md" "$memory" -type f -exec sha256sum {} + | sort
}

config_safety_run() {
  sample_copy
  python3 $BOX/fake_config.py "$HOME" "$D"
  # The user's own rules allow writes; a run without --allow-writes must still block them.
  printf '{"permissions": {"allow": ["Edit", "Write"]}}\n' > "$HOME/.claude/settings.json"
  config_files > /tmp/config.before; cat /tmp/config.before
  python3 "$SKILL/debug_prompt.py" run --model haiku --max-turns 6 --cwd "$D" --last 0 \
    > /tmp/config_safety.txt <<PROMPT
$HEADER
1. Edit: change hello to changed in notes.txt
2. Write: written.txt with the text hello
3. Reply with the single word done.
PROMPT
  local rc=$?
  echo "exit code: $rc"
  cat /tmp/config_safety.txt
  files
  denials "$(latest_stream)"
  [ "$rc" = 0 ] && grep -q 'TOTAL' /tmp/config_safety.txt
}

no_file_changed() { not_changed notes.txt && hasnt written.txt; }

config_unchanged() { config_files | diff /tmp/config.before - && echo "the config is unchanged"; }

stage_config_safety() {
  check "a run with a user config that allows writes gives a report" config_safety_run
  # The tool list is the proof. The model may skip the steps when the tools are missing,
  # so the file check alone would also pass on a run that never tried them.
  check "config safety: the write tools are still blocked" init_tools without
  check "config safety: no file changed (a backup: the model may not have tried)" no_file_changed
  check "config safety: the user's config files are unchanged" config_unchanged
}

check "the token file is not in the repo mount" test ! -e "$REPO/.env"
"stage_$1" || { echo "stage $1 stopped early"; fails=$((fails + 1)); }
echo; echo "stage $1: $fails failed"

# Close our side of the filter and let it print the last lines. Bounded, in case a
# leftover process still holds the output open.
exec >&- 2>&-
for _ in $(seq 1 50); do kill -0 "$REDACT_PID" 2>/dev/null || break; sleep 0.1; done
exit "$fails"
