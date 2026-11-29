# Throwaway test box: a non-root user with an empty home.
# Holds no config and no secrets. See docker/run.sh for what gets mounted.
FROM node:22.23.4-bookworm-slim

# The CLI that debug_prompt.py runs. debugger.py runs the CLI bundled with claude-agent-sdk,
# so a change here does not change the CLI of the debugger stages.
ARG CLAUDE_VERSION=2.1.314

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates curl git procps python3 tmux locales \
    && rm -rf /var/lib/apt/lists/* \
    && sed -i 's/# en_US.UTF-8/en_US.UTF-8/' /etc/locale.gen && locale-gen
RUN npm install -g "@anthropic-ai/claude-code@${CLAUDE_VERSION}"
RUN curl -LsSf https://astral.sh/uv/0.13.6/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_UNMANAGED_INSTALL=1 sh

RUN useradd --create-home tester
USER tester
ENV LANG=en_US.UTF-8 PYTHONDONTWRITEBYTECODE=1
WORKDIR /home/tester
