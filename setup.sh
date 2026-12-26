#!/usr/bin/env bash
set -euo pipefail
python -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp -n .env.example .env || true
echo "Edit .env then run: psql \$DATABASE_URL -f schema.sql"
streamlit run app.py