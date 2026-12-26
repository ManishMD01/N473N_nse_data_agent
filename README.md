# NSE Market Analysis Agent

## Overview
Production-ready NSE market analysis: Google Drive sync, DuckDB/PostgreSQL ingestion, pattern detection, Chronos forecasting, QLoRA fine-tuning, LangChain agent, Streamlit UI.

## Prerequisites
- Python 3.10+
- PostgreSQL
- Ollama (for LLM inference)
- (Optional) CUDA GPU for training

## Setup
1. Clone repo and enter directory.
2. Run `./setup.sh` (creates venv, installs deps, copies `.env.example`).
3. Edit `.env` with `DATABASE_URL`, `GDRIVE_FOLDER_URL`, etc.
4. Apply schema: `psql $DATABASE_URL -f schema.sql`
5. Sync data: `python gdrive_sync.py --once`
6. (Optional) Watch mode: `python gdrive_sync.py --watch`

## Running
- Agent CLI: `python agent.py RELIANCE 15m`
- UI: `streamlit run app.py`

## Training
1. `python training/build_dataset.py`
2. `python training/train_qlora.py`
3. `ollama create nse-custom-llm -f training/Modelfile`
4. Set `OLLAMA_MODEL=nse-custom-llm` in `.env`

## Migration (multi-system training)
- Export: `python migrate_export.py` (creates `nse_agent_migration.tar.gz` + db dump)
- Import on new system: run `./setup.sh`, then `python migrate_import.py`
- Data cache, datasets, `.env`, and DB dump are preserved.

## Environment Variables
See `.env.example`: DATABASE_URL, GDRIVE_FOLDER_URL, GOOGLE_API_KEY, GOOGLE_APPLICATION_CREDENTIALS, OLLAMA_MODEL, TRAIN_CUTOFF_DATE, WATCHLIST_SYMBOLS.
