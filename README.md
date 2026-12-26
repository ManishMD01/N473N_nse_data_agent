# NSE Data Agent

## Setup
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
