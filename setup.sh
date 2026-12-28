#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "Python executable not found: $PYTHON" >&2
  exit 1
fi

PYTHON_VERSION="$("$PYTHON" -c 'import sys; print("%d %d" % sys.version_info[:2])')"
read -r PYTHON_MAJOR PYTHON_MINOR <<< "$PYTHON_VERSION"
if (( PYTHON_MAJOR < 3 || (PYTHON_MAJOR == 3 && PYTHON_MINOR < 9) )); then
  echo "Python 3.9 or newer is required (found $PYTHON_MAJOR.$PYTHON_MINOR)." >&2
  echo "Rerun with a supported interpreter, for example: PYTHON=python3.12 ./setup.sh" >&2
  exit 1
fi

# Preserve data cache if exists
if [ ! -d data_cache ]; then mkdir -p data_cache; fi

# Python venv
if [ ! -d venv ]; then
  "$PYTHON" -m venv venv
fi
source venv/bin/activate

VENV_VERSION="$(python -c 'import sys; print("%d %d" % sys.version_info[:2])')"
read -r VENV_MAJOR VENV_MINOR <<< "$VENV_VERSION"
if (( VENV_MAJOR < 3 || (VENV_MAJOR == 3 && VENV_MINOR < 9) )); then
  echo "The existing virtualenv uses Python $VENV_MAJOR.$VENV_MINOR; Python 3.9 or newer is required." >&2
  echo "Remove or rename the venv directory, then rerun with a supported interpreter." >&2
  exit 1
fi

pip install --upgrade pip
pip install -r requirements.txt

# .env without overwriting
if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from .env.example - please edit before running."
fi

echo "Setup complete. Run: source venv/bin/activate && python gdrive_sync.py --once"
