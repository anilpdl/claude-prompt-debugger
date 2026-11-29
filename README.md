# claude-prompt-debugger

Find out why a Claude Code prompt uses the tokens it does. Every API call is one
step; for each step you see the context size, cache reads and writes, cost, and
what was added since the previous call.

Two tools, both in `skills/debug-prompt/`:

| Tool | What it does |
| --- | --- |
| `debug_prompt.py` | Non-interactive report. Runs a prompt headless (`claude -p`), or reads a saved run or a session log. Standard library only. |
| `debugger.py` | Interactive TUI (terminal user interface), like a code debugger: pause before each tool call, step, continue, breakpoints, skip or edit a tool call, inspect the context at any step. Uses the Claude Agent SDK and Textual (installed by `uv`). |

![debugger.py browsing a finished session](docs/debugger.svg)

## Requirements

- `claude` (Claude Code CLI) on your `PATH`, for `debug_prompt.py`. `debugger.py` runs the
  Claude Code CLI that comes with the Claude Agent SDK, not the one on your `PATH`, so its
  version can differ from yours. It uses the same login and settings.
- Python 3.10+ for `debug_prompt.py`
- [`uv`](https://docs.astral.sh/uv/) for `debugger.py` (it installs the Claude Agent SDK and Textual)
- Docker, only for the container tests

## Install

As a skill with the [`skills`](https://github.com/vercel-labs/skills) CLI (gives you
`/debug-prompt`):

```sh
# see what would be installed, without installing
npx skills add anilpdl/claude-prompt-debugger --list

# install for all your projects (~/.claude/skills); drop -g to install into ./.claude/skills
npx skills add anilpdl/claude-prompt-debugger -g -a claude-code
```

Or as a Claude Code plugin (the skill is then `/prompt-debugger:debug-prompt`; the short
`/debug-prompt` also works when no other command has that name):

```
/plugin marketplace add anilpdl/claude-prompt-debugger
/plugin install prompt-debugger@prompt-debugger
```

To try the plugin for one session without installing it (needs a local clone):

```sh
git clone https://github.com/anilpdl/claude-prompt-debugger.git
claude --plugin-dir ./claude-prompt-debugger
claude plugin validate ./claude-prompt-debugger   # check the manifests
```

## Use

In Claude Code:

```
/debug-prompt "find where the config file is parsed"
/debug-prompt --model sonnet --max-turns 10 "..."
/debug-prompt session              # trace the current session log
/debug-prompt replay <run.jsonl>   # re-read a saved run
/debug-prompt debugger             # prints the command to start the TUI in a terminal
```

In a terminal, from the repo root (keeps the report out of your session's context):

```sh
python3 skills/debug-prompt/debug_prompt.py run "your prompt"
python3 skills/debug-prompt/debug_prompt.py session --last 10 --min 500   # last 10 calls, fold items under 500 tokens
uv run skills/debug-prompt/debugger.py "your prompt"
uv run skills/debug-prompt/debugger.py --break 'delta > 5000' --continue "your prompt"
uv run skills/debug-prompt/debugger.py --session     # browse the latest session with calls
```

### Measure your own baseline

The baseline is the context of the first call: system prompt, tools, your CLAUDE.md files,
memory and skills. Every call pays for it. Point `--cwd` at the project you care about,
so its CLAUDE.md and memory count too. From the repo root:

```sh
python3 skills/debug-prompt/debug_prompt.py run --cwd /path/to/your-project \
  --model haiku --max-turns 1 "say done"
```

The report shows it as `baseline context`. It is a real run, so it costs a little.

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
Any other name is refused. In a live run `cost` is only known with `--price-in`;
without it, the price arrives when the run ends. Before a tool runs, `result` is not
known yet. A breakpoint that reads an unknown value does not hit, in any part. So
`cost < 0.05` waits for the price, and `delta > 5000 or result > 3000` pauses only after
the tool. A breakpoint without `result` is checked only before the tool.
In a live run `out` is an estimate, so an `out` breakpoint can hit too early or too late.

## Notes

- A traced run is a real run in the chosen directory and costs real money.
  Edit, Write and NotebookEdit are blocked unless you pass `--allow-writes`.
- `debug_prompt.py run` cannot ask for permission, so it refuses any Bash command
  that needs it. Pass `--allow-bash` to allow them. Without it, a traced run can
  behave differently from the same prompt in a normal session; the report lists
  what it refused.
- `debugger.py` does not refuse Bash. In step mode it pauses before every tool call
  that is allowed to run, and you decide. Edit, Write and NotebookEdit are refused before
  the pause, so they show as errors with no pause unless you pass `--allow-writes`.
  In continue mode it pauses only on a breakpoint, or when Claude Code would ask for
  permission. So a Bash command that your settings already allow runs with no pause.
- Input and cache counts per call are exact (from the API). Output counts are
  exact unless they have a `~` mark. The "+ added" items are estimates (about 4
  characters per token); the gap is shown as "not in the log" (system reminders,
  hook output).
- Cost per step is the run's reported cost split by Anthropic's price ratios
  (cache read 0.1×, cache write 1.25× or 2×, output 5× the input price). Web
  search fees ($0.01 per search) are kept out of the per-step cost and show up
  in the "reported" line instead. Session logs are priced from their cost-state
  entry when they have one; otherwise pass `--price-in <USD per million input tokens>`.
- In headless runs and live debugger runs, the stream has no real output count
  per call. An output shown as `~N` is estimated from the text in the stream,
  thinking included (about 4 characters per token). When the run's total can be
  matched to the steps, the estimates are scaled to add up to it, so the TOTAL
  line is real but each `~N` can still be above or below the real count. A step
  cost with a `~` mark rests on that estimate.
- `session` and `debugger.py --session` also read the subagent logs in
  `<session>/subagents/`, and split them into threads by agent id (`side`,
  `side2`, ...).
- Raw runs are saved to `~/.claude/debug-prompt/runs/`. Only your user can read
  them, since they hold full tool results.

## Tests

```sh
uv run --no-project --with claude-agent-sdk==0.2.175 --with textual==8.2.8 \
  --with pytest==9.2.0 pytest -q -p no:cacheprovider tests      # offline, no model
docker/run.sh build && docker/run.sh nomodel                    # in a throwaway container
```

`docker/run.sh` lists the other stages. The live ones use `--model haiku` and need a token
in `.env`, as `CLAUDE_CODE_OAUTH_TOKEN=...` (from `claude setup-token`) or
`ANTHROPIC_AUTH_TOKEN=...`. `.env` is in `.gitignore`. No container gets your `~/.claude`
or a real project: the `config` stage builds a fake config and a fake project inside the
container, and checks that its CLAUDE.md files, memory and skill loaded. Your own baseline
comes from the command in "Measure your own baseline".

## License

[MIT](LICENSE)
