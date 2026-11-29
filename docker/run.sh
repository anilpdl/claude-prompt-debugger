#!/usr/bin/env bash
# Runs a test stage in a throwaway container. Nothing on the host is writable.
# No container gets the real ~/.claude or a real project: the config stage builds a fake one.
#   docker/run.sh build
#   docker/run.sh nomodel             no token, empty config
#   docker/run.sh failures            no token: errors and failed runs
#   docker/run.sh rehearse            no token: the key driver on a fake model
#   docker/run.sh live                token from .env, empty config
#   docker/run.sh scenario            one live run: costs, repeats, subagent, safety
#   docker/run.sh keys                two live runs (keys_main, keys_quit, also runnable alone)
#   docker/run.sh safety_debugger     one live run: --allow-writes and needs permission
#   docker/run.sh safety_run          one live run: debug_prompt.py run --allow-writes
#   docker/run.sh plugin              one live run: the slash command from an installed plugin
#   docker/run.sh agents              one live run: debugger, background subagent, parallel calls
#   docker/run.sh agents_quit         one live run: q while a background subagent runs
#   docker/run.sh background          one live run: an edited call and a background Bash
#   docker/run.sh background_quit     one live run: q while a background Bash still runs
#   docker/run.sh config              one live run: a baseline with a fake config and fake project
#   docker/run.sh config_safety       one live run: a user config that allows writes changes nothing
#   docker/run.sh shell               a terminal in the container, to try it by hand
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
IMAGE=claude-prompt-debugger-box
# Only these parts of the repo go in, so .env and .git are not in any container.
# A token stage gets the token as an environment variable, through --env-file.
# The stages run the scripts in /repo/docker, so an edit there needs no rebuild.
BASE=(docker run --rm --init
  -v "$ROOT/skills:/repo/skills:ro" -v "$ROOT/tests:/repo/tests:ro"
  -v "$ROOT/.claude-plugin:/repo/.claude-plugin:ro" -v "$ROOT/docker:/repo/docker:ro"
  -v "$ROOT/README.md:/repo/README.md:ro" -v "$ROOT/.gitignore:/repo/.gitignore:ro")
TOKEN=(--env-file "$ROOT/.env")

stage=${1:?usage: run.sh build|nomodel|failures|rehearse|live|scenario|keys|keys_main|keys_quit|safety_debugger|safety_run|plugin|agents|agents_quit|background|background_quit|config|config_safety|shell}
case "$stage" in
  build)
    docker build -q -t "$IMAGE" "$ROOT/docker"
    ;;
  nomodel|failures|rehearse)
    "${BASE[@]}" "$IMAGE" bash /repo/docker/tests.sh "$stage"
    ;;
  live|scenario|keys|keys_main|keys_quit|safety_debugger|safety_run|plugin|agents|agents_quit|background|background_quit|config|config_safety)
    "${BASE[@]}" "${TOKEN[@]}" "$IMAGE" bash /repo/docker/tests.sh "$stage"
    ;;
  shell)
    "${BASE[@]}" -it "${TOKEN[@]}" "$IMAGE" bash
    ;;
  *)
    echo "unknown stage: $stage" >&2
    exit 2
    ;;
esac
