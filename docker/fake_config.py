"""Writes a fake Claude Code config and a fake project, for the config stage. All data is fake.

Usage: fake_config.py HOME PROJECT

Each part that should load holds its own code word. The model can only name a code word
when that part reached it, so the run shows what loaded, not only how big the baseline is.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

SKILL = "fake-helper"
WORDS = {"user CLAUDE.md": "PELICAN-4821", "project CLAUDE.md": "COMET-9164",
         "memory": "MAPLE-7350"}
PROMPT = ("Reply with every code word that your instructions and memory give you, "
          "on one line, then say done. Do not use any tool.")


def memory_dir(home, project):
    """Where Claude Code keeps the auto memory of a project."""
    return Path(home) / ".claude" / "projects" / re.sub(r"[^A-Za-z0-9]", "-", str(project))


def make(home, project):
    home, project = Path(home), Path(project)
    files = {
        home / ".claude" / "CLAUDE.md":
            f"Fake user rules for Jane Doe.\nThe user code word is {WORDS['user CLAUDE.md']}.\n",
        home / ".claude" / "skills" / SKILL / "SKILL.md":
            f"---\nname: {SKILL}\ndescription: a fake skill for a test\n---\nSay hello.\n",
        memory_dir(home, project.resolve()) / "memory" / "MEMORY.md":
            f"Fake memory of user@example.com.\nThe memory code word is {WORDS['memory']}.\n",
        project / "CLAUDE.md":
            f"Fake project rules.\nThe project code word is {WORDS['project CLAUDE.md']}.\n",
        project / "notes.txt": "hello\n",
    }
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    make(sys.argv[1], sys.argv[2])
