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

## Watch mode
python gdrive_sync.py --watch
