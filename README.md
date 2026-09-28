# claude-prompt-debugger

Find out why a Claude Code prompt uses the tokens it does. Every API call is one
step; for each step you see the context size, cache reads and writes, cost, and
what was added since the previous call.

Two tools, both in `skills/debug-prompt/`:

| Tool | What it does |
| --- | --- |
| `debug_prompt.py` | Non-interactive report. Runs a prompt headless (`claude -p`), or reads a saved run or a session log. Standard library only. |
| `debugger.py` | Interactive TUI, like a code debugger: pause before each tool call, step, continue, breakpoints, skip or edit a tool call, inspect the context at any step. Uses the Claude Agent SDK and Textual (installed by `uv`). |

## Requirements

- `claude` (Claude Code CLI) on your `PATH`
- Python 3.10+ for `debug_prompt.py`
- [`uv`](https://docs.astral.sh/uv/) for `debugger.py` (it installs the Claude Agent SDK and Textual)

## Install

`<owner>/<repo>` below is where this repo is hosted (for example on GitHub). Before it is
pushed, use the local path of your clone instead (`/path/to/claude-prompt-debugger`).

As a skill with the [`skills`](https://github.com/vercel-labs/skills) CLI (gives you
`/debug-prompt`):

```sh
# see what would be installed, without installing
npx skills add <owner>/<repo> --list

# install for all your projects (~/.claude/skills); drop -g to install into ./.claude/skills
npx skills add <owner>/<repo> -g -a claude-code
```

Or as a Claude Code plugin (the skill is then `/prompt-debugger:debug-prompt`; the short
`/debug-prompt` also works when no other command has that name):

```
/plugin marketplace add <owner>/<repo>
/plugin install prompt-debugger@prompt-debugger
```

To try the plugin for one session without installing it (needs a local clone):

```sh
claude --plugin-dir /path/to/claude-prompt-debugger
claude plugin validate /path/to/claude-prompt-debugger   # check the manifests
```

## Use

In Claude Code:

```
/debug-prompt "find where OMS validates order size"
/debug-prompt --model sonnet --max-turns 10 "..."
/debug-prompt session              # trace the current session log
/debug-prompt replay <run.jsonl>   # re-read a saved run
/debug-prompt debugger             # prints the command to start the TUI in a terminal
```

In a terminal, from the repo root (keeps the report out of your session's context):

```sh
python3 skills/debug-prompt/debug_prompt.py run "your prompt"
uv run skills/debug-prompt/debugger.py "your prompt"
uv run skills/debug-prompt/debugger.py --break 'delta > 5000' --continue "your prompt"
uv run skills/debug-prompt/debugger.py --session     # browse a finished session
```

### Debugger keys

| Key | Action |
| --- | --- |
| `n` / F10 | step: run this tool call, pause before the next |
| `c` / F5 | continue until a breakpoint (or a call that needs permission) |
| `s` | skip this tool call (the model sees it as denied) |
| `e` | edit the tool input as JSON, then run it |
| `b` / `x` | add a breakpoint / clear all |
| arrows | move through past steps; the context pane shows what that step sent |
| `q` | quit (interrupts the run) |

Breakpoint variables: `step ctx delta read write out tool result miss thread cost`,
for example `delta > 5000`, `tool == "Bash"`, `result > 3000`, `miss`.

## Notes

- A traced run is a real run in the chosen directory and costs real money.
  Edit, Write and NotebookEdit are blocked unless you pass `--allow-writes`;
  Bash is not blocked.
- Token counts per call are exact (from the API). The "+ added" items are
  estimates (about 4 characters per token); the gap is shown as "not in the log"
  (system reminders, hook output).
- Cost per step is the run's reported cost split by Anthropic's price ratios
  (cache read 0.1×, cache write 1.25× or 2×, output 5× the input price). Web
  search fees ($0.01 per search) are kept out of the per-step cost and show up
  in the "reported" line instead. Session logs are priced from their cost-state
  entry when they have one; otherwise pass `--price-in <USD per million input tokens>`.
- In headless runs the stream has no real output count per call. An output shown
  as `~N` is estimated from the reply text (thinking is not counted, so it is a
  lower bound).
- Subagents in a session log are split into threads by agent id (`side`,
  `side2`, ...).
- Raw runs are saved to `~/.claude/debug-prompt/runs/`.
