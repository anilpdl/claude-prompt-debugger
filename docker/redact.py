"""Copies stdin to stdout and hides the login token, so it cannot reach a log.

This is a last line of defence. It only catches the token as one unbroken piece of text.
"""

from __future__ import annotations

import os
import sys

SECRET_VARS = ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY")


def main():
    secrets = [os.environb[v.encode()] for v in SECRET_VARS if os.environb.get(v.encode())]
    for line in sys.stdin.buffer:
        for secret in secrets:
            line = line.replace(secret, b"[token hidden]")
        sys.stdout.buffer.write(line)
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
