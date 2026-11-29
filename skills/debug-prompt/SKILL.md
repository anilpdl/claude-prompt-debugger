---
name: debug-prompt
description: Debug the token usage of a prompt step by step. Runs the prompt in a fresh headless Claude Code session and prints, for every API call, the context size, cache reads/writes, cost, and what made the context grow. Can also trace the current session log.
argument-hint: '"<prompt>" | session [id] | replay <file> | debugger'
disable-model-invocation: true
---

# debug-prompt

Scripts: `${CLAUDE_SKILL_DIR}/debug_prompt.py` (Python 3, standard library only) and
`${CLAUDE_SKILL_DIR}/debugger.py` (interactive TUI, run with `uv`).
Claude Code fills in these paths when the skill loads. If a path here still starts with a
dollar sign (another agent that does not fill it in), use the base directory of this skill
instead.

## What to run

The user's arguments (may be empty):

```text
$ARGUMENTS
```

Look at the first word of the arguments:

- **empty** → ask the user which prompt to debug, then continue.
- **starts with `session`** → `python3 ${CLAUDE_SKILL_DIR}/debug_prompt.py session <rest>`
  (traces this project's latest session log, which is usually the current session).
- **starts with `replay`** → `python3 ${CLAUDE_SKILL_DIR}/debug_prompt.py replay <file>`
- **starts with `debugger`** → do not run anything. The debugger is an interactive TUI and needs
  a real terminal. Tell the user to run this in a separate terminal:
  `uv run ${CLAUDE_SKILL_DIR}/debugger.py "<prompt>"`, or
  `uv run ${CLAUDE_SKILL_DIR}/debugger.py --session` to browse a finished session.
- **anything else** → it is the prompt. Put any leading flags (`--model X`, `--max-turns N`,
  `--allow-writes`, `--allow-bash`) on the command line, and pass the prompt text through a quoted heredoc
  so quotes and newlines survive:

  ```sh
  python3 ${CLAUDE_SKILL_DIR}/debug_prompt.py run [flags] <<'PROMPT'
  <prompt text>
  PROMPT
  ```

Run it with a Bash timeout of 600000. The prompt really runs in the current directory in a
separate headless session; Edit/Write/NotebookEdit are blocked unless `--allow-writes` was
given, and Bash commands that need permission are refused unless `--allow-bash` was given.
Do not carry out the prompt yourself.

## After it finishes

Show the report unchanged inside a code block. Then add at most three short lines: the biggest
cause of context growth, and the one change that would help most. Do not re-explain the columns;
the report has a legend.

Two things to keep in mind when you read it:

- An output count or cost shown with `~` is an estimate from the reply text (the headless stream
  only has a placeholder count). When the run's total matches the steps, the estimates are scaled
  to add up to it, but each one can still be above or below the real count.
- Session logs are priced from the log's own cost-state entry when it has one; `--price-in`
  is only needed for logs without it.
