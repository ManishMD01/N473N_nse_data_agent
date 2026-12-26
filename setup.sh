#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# Preserve data cache if exists
if [ ! -d data_cache ]; then mkdir -p data_cache; fi

# Python venv
if [ ! -d venv ]; then
  python3 -m venv venv
fi
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# .env without overwriting
if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from .env.example - please edit before running."
fi

echo "Setup complete. Run: source venv/bin/activate && python gdrive_sync.py --once"
