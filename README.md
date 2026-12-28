# NSE Data Agent

## Setup
Requires Python 3.9 or newer. To select a specific installed Python, run `PYTHON=python3.12 ./setup.sh`.

1. cp .env.example .env and fill values
2. psql -f schema.sql
3. pip install -r requirements.txt
4. python gdrive_sync.py --once
5. streamlit run app.py

## Training
cd training && python build_dataset.py && python train_qlora.py
ollama create nse-custom-llm -f Modelfile

## Training artifact auto-sync
Run `python auto_sync_training.py` from the repository root to continuously watch the generated training datasets, training checkpoints, model files, and `Modelfile`. Stable changes are committed and pushed to the current branch on `origin`; Git credentials must already be configured. The watcher stages only these generated outputs and pauses commits while other changes are already staged. Files at least 100 MiB are skipped because GitHub rejects them; use Git LFS or another artifact store for larger model files.

## Watch mode
python gdrive_sync.py --watch
