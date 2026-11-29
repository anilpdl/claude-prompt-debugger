"""Offline tests for the helper scripts and version pins of the docker test box.

Run: python3 -m unittest tests/test_docker_helpers.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCKER = ROOT / "docker"
DEBUGGER = ROOT / "skills" / "debug-prompt" / "debugger.py"
TOKEN = "fake-token-for-the-test"


def redact(text, **env):
    clean = {k: v for k, v in os.environ.items() if k != "CLAUDE_CODE_OAUTH_TOKEN"}
    return subprocess.run([sys.executable, str(DOCKER / "redact.py")], input=text.encode(),
                          capture_output=True, check=True, env={**clean, **env}).stdout.decode()


class Redact(unittest.TestCase):
    def test_token_is_hidden(self):
        out = redact(f"before {TOKEN} after\nnext line\n", CLAUDE_CODE_OAUTH_TOKEN=TOKEN)
        self.assertEqual(out, "before [token hidden] after\nnext line\n")

    def test_output_is_unchanged_with_no_token(self):
        self.assertEqual(redact("same text\n"), "same text\n")


def load(name):
    """A helper script of docker/ as a module."""
    spec = importlib.util.spec_from_file_location(name, DOCKER / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fake_config = load("fake_config")
checks = load("scenario_checks")
sys.path.insert(0, str(DEBUGGER.parent))
try:
    trace = load("trace_debugger")  # needs the Agent SDK and Textual, as debugger.py does
except ImportError:
    trace = None


@unittest.skipIf(trace is None, "needs claude-agent-sdk and textual")
class SleepAlive(unittest.TestCase):
    """The background stage checks that its 'sleep 600' still runs."""

    def alive(self, *cmdlines):
        with tempfile.TemporaryDirectory() as d:
            for i, argv in enumerate(cmdlines, 1):
                (Path(d) / str(i)).mkdir()
                (Path(d) / str(i) / "cmdline").write_bytes(b"\0".join(argv) + b"\0")
            real = Path
            with unittest.mock.patch.object(trace, "Path",
                                            lambda p: real(d) if p == "/proc" else real(p)):
                return trace.sleep_alive()

    def test_only_sleep_itself_counts(self):
        self.assertFalse(self.alive([b"python3", b"debugger.py", b"run sleep 600 in the background"],
                                    [b"/bin/bash", b"-c", b"sleep 600"]))
        self.assertTrue(self.alive([b"/usr/bin/sleep", b"600"]))
        self.assertTrue(self.alive([b"sleep", b"600"]))
        self.assertFalse(self.alive([b"sleep", b"60"]))

class NoRealConfig(unittest.TestCase):
    """No container gets the real config or a real project. The config stage makes fake ones."""

    def setUp(self):
        self.run_sh = (DOCKER / "run.sh").read_text()

    def test_no_host_path_but_the_repo_is_mounted(self):
        sources = re.findall(r'(?:-v|--mount) "([^"]+)"', self.run_sh)
        self.assertTrue(sources)
        for src in sources:
            self.assertTrue(src.startswith("$ROOT/"), src)
        self.assertNotIn("$HOME", self.run_sh)
        self.assertNotIn("/host", self.run_sh)

    def run_stage(self, *args):
        """run.sh with a fake docker first on the PATH, which only records its arguments."""
        with tempfile.TemporaryDirectory() as d:
            fake = Path(d) / "docker"
            fake.write_text(f'#!/bin/sh\necho "$@" >> {d}/calls\n')
            fake.chmod(0o755)
            env = {**os.environ, "PATH": f"{d}{os.pathsep}{os.environ['PATH']}"}
            done = subprocess.run(["bash", str(DOCKER / "run.sh"), *args], capture_output=True,
                                  text=True, env=env)
            calls = Path(d, "calls")
            return done, calls.read_text() if calls.exists() else ""

    def test_the_config_stage_is_one_container_with_the_repo_only(self):
        done, calls = self.run_stage("config")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(len(calls.splitlines()), 1, calls)
        self.assertIn("/repo/docker/tests.sh config", calls)
        sources = re.findall(r"-v (\S+?):/", calls)
        self.assertTrue(sources)
        for src in sources:
            self.assertTrue(src.startswith(f"{ROOT}/"), src)
        self.assertNotIn(str(Path.home() / ".claude"), calls)

    def test_a_project_argument_is_not_a_mode_any_more(self):
        done, calls = self.run_stage("config", "/some/project")
        self.assertNotIn("/some/project", calls)

    def test_the_stages_run_the_scripts_of_the_repo(self):
        # Scripts baked into the image could be older than the repo.
        self.assertNotIn("/opt/box", self.run_sh + (DOCKER / "tests.sh").read_text())
        self.assertNotIn("COPY", (DOCKER / "Dockerfile").read_text())


class FakeConfig(unittest.TestCase):
    def test_each_part_holds_its_code_word_where_claude_code_reads_it(self):
        with tempfile.TemporaryDirectory() as d:
            home, project = Path(d) / "home", Path(d) / "project"
            fake_config.make(home, project)
            slug = re.sub(r"[^A-Za-z0-9]", "-", str(project.resolve()))
            places = {"user CLAUDE.md": home / ".claude" / "CLAUDE.md",
                      "project CLAUDE.md": project / "CLAUDE.md",
                      "memory": home / ".claude" / "projects" / slug / "memory" / "MEMORY.md"}
            for part, path in places.items():
                self.assertIn(fake_config.WORDS[part], path.read_text(), part)
            self.assertTrue((home / ".claude" / "skills" / fake_config.SKILL / "SKILL.md").exists())

    def test_the_prompt_does_not_give_the_words_away(self):
        for word in fake_config.WORDS.values():
            self.assertNotIn(word, fake_config.PROMPT)


class WriteBlock(unittest.TestCase):
    ALL = "claude --output-format stream-json --disallowedTools Edit,Write,NotebookEdit\n"
    PART = "claude --output-format stream-json --disallowedTools Edit\n"
    NONE = "claude --output-format stream-json --verbose\n"
    OTHER = "claude --output-format stream-json --disallowedTools Bash\n"

    def test_with_needs_all_of_them(self):
        self.assertTrue(checks.write_block(self.ALL, "with"))
        self.assertFalse(checks.write_block(self.PART, "with"))
        self.assertFalse(checks.write_block(self.NONE, "with"))

    def test_without_allows_none_of_them(self):
        self.assertTrue(checks.write_block(self.NONE, "without"))
        self.assertTrue(checks.write_block(self.OTHER, "without"))
        self.assertFalse(checks.write_block(self.ALL, "without"))
        self.assertFalse(checks.write_block(self.PART, "without"))


class StepCosts(unittest.TestCase):
    """step_costs compares each row of a report with the session log."""

    def run_check(self, rows, real=(100, 50), outs=None):
        with tempfile.TemporaryDirectory() as d:
            usage = {"input_tokens": 10, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
            stream = Path(d) / "s.jsonl"
            stream.write_text("".join(json.dumps(
                {"type": "assistant", "message": {"id": mid, "usage": usage}}) + "\n"
                for mid in ("m1", "m2")))
            old = checks.session_outputs
            checks.session_outputs = lambda: outs or {"m1": real[0], "m2": real[1]}
            try:
                return checks.step_costs(rows, str(stream))
            finally:
                checks.session_outputs = old

    @staticmethod
    def row(n, out, cost):
        return f"{n:>3}  main   1.0k       —       0       0    10 {out:>6} {cost:>8}  reply\n"

    def test_a_row_too_few_fails(self):
        self.assertFalse(self.run_check(self.row(1, "100", "$0.0102")))
        # The one row here fits the log well, so only the row count can see the missing step.
        self.assertFalse(self.run_check(self.row(1, "100", "$0.0102"), real=(100, 0)))

    def test_a_real_count_with_a_wrong_unmarked_cost_fails(self):
        self.assertFalse(self.run_check(self.row(1, "100", "$0.0102") + self.row(2, "50", "$0.0090")))
        # Near enough for a marked cost, but a cost with no mark must be the real one.
        self.assertFalse(self.run_check(self.row(1, "100", "$0.0125") + self.row(2, "50", "$0.0052")))

    def test_units_use_each_cache_write_price(self):
        usage = {"input_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 100,
                 "cache_creation": {"ephemeral_1h_input_tokens": 40}}
        self.assertEqual(checks.units(usage, 0), 60 * 1.25 + 40 * 2)
        self.assertEqual(checks.units({"cache_creation_input_tokens": 100}, 0), 125)
        self.assertEqual(checks.units({"cache_read_input_tokens": 100}, 2), 10 + 10)

    def test_a_step_missing_from_the_logs_fails(self):
        rows = self.row(1, "100", "$0.0102") + self.row(2, "50", "$0.0052")
        self.assertFalse(self.run_check(rows, outs={"m1": 100, "m9": 50}))

    def test_real_rows_pass(self):
        self.assertTrue(self.run_check(self.row(1, "100", "$0.0102") + self.row(2, "50", "$0.0052")))

    def test_marked_estimates_near_the_real_ones_pass(self):
        self.assertTrue(self.run_check(self.row(1, "~90", "~$0.0092") + self.row(2, "~60", "~$0.0062")))

    def test_an_estimate_without_the_mark_fails(self):
        self.assertFalse(self.run_check(self.row(1, "400", "$0.0102") + self.row(2, "50", "$0.0052")))

    def test_a_wrong_split_of_the_cost_fails_even_if_the_sum_is_right(self):
        self.assertFalse(self.run_check(self.row(1, "~100", "~$0.0154") + self.row(2, "~50", "~$0.0000")))


class Trace(unittest.TestCase):
    PAIR = ('{"type": "assistant", "id": "m1", "parent": null, "tools": [{"id": "a", "name": "Read", "path": "x"}]}\n'
            '{"type": "assistant", "id": "m1", "parent": null, "tools": [{"id": "b", "name": "Read", "path": "y"}]}\n')
    SUB = '{"type": "assistant", "id": "m2", "parent": "t", "tools": [{"id": "c", "name": "Read", "path": "z"}]}\n'
    RESULT = '{"type": "result", "cost": 0.1, "turns": 1}\n'

    def test_a_pair_must_be_in_one_message(self):
        self.assertTrue(checks.trace_parallel(self.PAIR))
        self.assertFalse(checks.trace_parallel(self.PAIR.replace('"m1", "parent": null, "tools": [{"id": "b"',
                                                                 '"m9", "parent": null, "tools": [{"id": "b"')))

    def test_the_skip_must_hit_one_of_the_pair(self):
        good = '{"type": "user", "results": [{"id": "a", "is_error": null}, {"id": "b", "is_error": true}]}\n'
        self.assertTrue(checks.trace_skip(self.PAIR + good))
        self.assertFalse(checks.trace_skip(self.PAIR + good.replace("null", "true")))
        self.assertFalse(checks.trace_skip(self.PAIR + good.replace("true", "null")))
        # The stepped call must have a result too, not just the skipped one.
        self.assertFalse(checks.trace_skip(self.PAIR + good.replace('{"id": "a", "is_error": null}, ', '')))

    def test_a_subagent_needs_a_tool_call_in_its_thread(self):
        self.assertTrue(checks.trace_sub(self.SUB))
        self.assertFalse(checks.trace_sub(self.PAIR))

    def test_results_need_a_message_after_the_first_one(self):
        self.assertTrue(checks.trace_results(self.PAIR + self.RESULT + self.SUB))
        self.assertFalse(checks.trace_results(self.PAIR + self.RESULT))
        self.assertFalse(checks.trace_results(self.PAIR))

    def test_background_needs_the_model_to_ask_for_it(self):
        call = '{{"type": "assistant", "id": "m", "parent": null, "tools": [{{"id": "a", "name": "{}", "background": {}}}]}}\n'
        self.assertTrue(checks.trace_background(call.format("Agent", "true"), "Agent,Task"))
        self.assertTrue(checks.trace_background(call.format("Task", "true"), "Agent,Task"))
        self.assertFalse(checks.trace_background(call.format("Agent", "null"), "Agent,Task"))
        self.assertFalse(checks.trace_background(call.format("Read", "true"), "Agent,Task"))

    def test_idle_must_be_the_last_state_and_a_result_must_exist(self):
        state = '{{"type": "system", "subtype": "session_state_changed", "state": "{}"}}\n'
        idle, running = state.format("idle"), state.format("running")
        self.assertTrue(checks.trace_idle(running + self.RESULT + idle))
        self.assertFalse(checks.trace_idle(idle + self.RESULT + running))
        self.assertFalse(checks.trace_idle(self.RESULT))
        self.assertFalse(checks.trace_idle(running + idle))
        self.assertFalse(checks.trace_idle(running + idle + self.RESULT))

    def test_sleep_must_still_run_at_the_idle_that_ends_the_run(self):
        state = '{{"type": "system", "subtype": "session_state_changed", "state": "{}", "sleep_600": {}}}\n'
        running = state.format("running", "true")
        self.assertTrue(checks.trace_sleep_at_idle(running + self.RESULT + state.format("idle", "true")))
        # The CLI stopped the Bash before it went idle.
        self.assertFalse(checks.trace_sleep_at_idle(running + self.RESULT + state.format("idle", "false")))
        self.assertFalse(checks.trace_sleep_at_idle(running + self.RESULT + state.format("idle", "null")))
        # sleep ran at an earlier state, but the run did not end on idle.
        self.assertFalse(checks.trace_sleep_at_idle(state.format("idle", "true") + self.RESULT + running))

    def test_complete_finds_a_step_that_was_lost(self):
        final = '{"type": "final", "steps": 1, "status": "finished"}\n'
        self.assertTrue(checks.trace_complete(self.PAIR + final, logs={"m1": 1}))
        self.assertFalse(checks.trace_complete(self.PAIR + final, logs={"m1": 1, "m3": 1}))
        self.assertFalse(checks.trace_complete(self.PAIR + final.replace("1,", "2,"), logs={"m1": 1}))
        failed = final.replace("finished", "failed: fake")
        self.assertFalse(checks.trace_complete(self.PAIR + failed, logs={"m1": 1}))


class ConfigLoaded(unittest.TestCase):
    WORDS = " ".join(fake_config.WORDS.values())

    def run_check(self, init, answer=WORDS, project="/p"):
        text = (json.dumps({"subtype": "init", **init}) + "\n"
                + json.dumps({"type": "result", "result": answer}) + "\n")
        return checks.config_loaded(text, project)

    def test_it_needs_the_folder_the_skill_and_every_code_word(self):
        good = {"cwd": "/p", "skills": [fake_config.SKILL, "other"]}
        self.assertTrue(self.run_check(good))
        self.assertFalse(self.run_check({**good, "cwd": "/q"}))
        self.assertFalse(self.run_check({**good, "skills": ["other"]}))
        for word in fake_config.WORDS.values():
            self.assertFalse(self.run_check(good, self.WORDS.replace(word, "")), word)

    def test_it_needs_a_project(self):
        self.assertFalse(self.run_check({"cwd": "", "skills": [fake_config.SKILL]}, project=""))

    def test_a_stream_with_no_init_fails(self):
        self.assertFalse(checks.config_loaded('{"type": "result"}\n', "/p"))


class Pins(unittest.TestCase):
    def test_docker_stages_use_the_versions_of_the_debugger(self):
        header = re.search(r"# dependencies = \[(.*)\]", DEBUGGER.read_text()).group(1)
        pins = re.findall(r'"([^"]+)"', header)
        self.assertTrue(pins)
        self.assertTrue(all("==" in pin for pin in pins), pins)
        tests_sh = (DOCKER / "tests.sh").read_text()
        for pin in pins:
            self.assertIn(f"={pin}\n", tests_sh)
        self.assertNotRegex(tests_sh, r"--with (claude-agent-sdk|textual|pytest)\b")

    def test_dockerfile_tools_have_exact_versions(self):
        text = (DOCKER / "Dockerfile").read_text()
        self.assertRegex(text, r"FROM node:\d+\.\d+\.\d+-")
        self.assertRegex(text, r"astral\.sh/uv/\d+\.\d+\.\d+/install\.sh")


class Manifest(unittest.TestCase):
    def test_plugin_source_is_only_the_skill_folder(self):
        # A source of "./" copies the whole clone, .env included, into the plugin cache.
        data = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text())
        source = data["plugins"][0]["source"]
        self.assertEqual(source, "./skills/debug-prompt")
        self.assertTrue((ROOT / source / "SKILL.md").exists())


class GitIgnore(unittest.TestCase):
    def test_the_env_file_is_ignored(self):
        self.assertIn(".env", (ROOT / ".gitignore").read_text().split())


class RunShMounts(unittest.TestCase):
    def test_the_repo_root_is_not_mounted(self):
        text = (DOCKER / "run.sh").read_text()
        self.assertNotIn('"$ROOT:/repo', text)
        self.assertIn('--env-file "$ROOT/.env"', text)


if __name__ == "__main__":
    unittest.main()
