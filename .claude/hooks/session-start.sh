#!/bin/bash
# Cloud sessions: a Python 3.12 virtualenv with HyperNix installed editable, as CI
# installs it (CPU torch, then the dev, security and t1api extras), so pytest,
# ruff and mypy work from the first message.
set -euo pipefail

if [ "${CLAUDE_CODE_REMOTE:-}" != "true" ]; then
  exit 0
fi

cd "${CLAUDE_PROJECT_DIR:-.}"

# The project needs Python >= 3.12; the image's default python3 is older.
PYTHON="$(command -v python3.12 || command -v python3.13 || true)"
if [ -z "$PYTHON" ]; then
  echo "session-start: no python3.12 or python3.13 on this machine" >&2
  exit 1
fi

venv=.venv
if [ ! -x "$venv/bin/python" ]; then
  "$PYTHON" -m venv "$venv"
fi

# Install only when something that decides what gets installed has changed.
hashes="$venv/.session-start.sha256"
if ! sha256sum --check --status "$hashes" 2>/dev/null; then
  rm -f "$hashes"
  # The repository tracks src/hypernix.egg-info, which an editable install rewrites:
  # put it back afterwards unless someone had changed it on purpose.
  egg_clean=false
  if git diff --quiet -- src/hypernix.egg-info 2>/dev/null; then egg_clean=true; fi
  "$venv/bin/python" -m pip install --quiet --upgrade pip
  "$venv/bin/python" -m pip install --quiet --index-url https://download.pytorch.org/whl/cpu torch
  "$venv/bin/python" -m pip install --quiet -e ".[dev,security,t1api]" "rich>=13"
  if [ "$egg_clean" = true ]; then git checkout -- src/hypernix.egg-info 2>/dev/null || true; fi
  sha256sum .claude/hooks/session-start.sh pyproject.toml setup.cfg > "$hashes"
fi

# Every session: the venv first on PATH.
if [ -n "${CLAUDE_ENV_FILE:-}" ]; then
  {
    echo "export VIRTUAL_ENV=\"$PWD/$venv\""
    echo "export PATH=\"$PWD/$venv/bin:\$PATH\""
  } >> "$CLAUDE_ENV_FILE"
fi
