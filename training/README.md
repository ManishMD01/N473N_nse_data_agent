# Training the NSE Custom LLM

This guide trains a QLoRA fine-tune of Qwen2.5-7B-Instruct, exports it as a Q4_K_M GGUF, and registers it with Ollama as `nse-custom-llm`. The model reads a compact technical snapshot and predicts the next 5 bars direction as `BUY`, `SELL`, or `HOLD`.

> **Scope:** this is a classifier fine-tune. It is not trained to call tools, return probabilities, or write full analyst reports. See [Limitations](#before-production--limitations) before using it with `agent.py`.

## Quick start

From the repository root, after installing dependencies (section 3):

```bash
# The bundled data ends 2021-04-30; the default cutoff 2024-01-01 leaves no validation rows.
# Use a cutoff inside your data range instead.
export TRAIN_CUTOFF_DATE=2021-01-01

python training/build_dataset.py
python training/train_qlora.py

cd training
ollama create nse-custom-llm -f Modelfile
```

Expected: `build_dataset.py` prints `done <train_rows> <val_rows>` with both counts greater than zero; `train_qlora.py` prints `done`; Ollama registers the model. If your data extends past 2024-01-01, you can keep the default cutoff from `.env.example`.

## 1. What the training pipeline does

1. `build_dataset.py` reads every `.csv`/`.parquet` file under `data_cache/` (recursively), normalizes OHLCV column names, converts timestamps to Asia/Kolkata, and computes per symbol:
   - RSI14, EMA20, EMA50, ATR14, relative volume (20-bar average), and the 5-bar-ahead return.
   - `autocorr` (autocorrelation of returns; currently computed over the full symbol history).
2. It emits a row for each bar from index 50 to `len-6` (warm-up and label horizon excluded). Label: `BUY` if the 5-bar return is greater than +1%, `SELL` if less than -1%, otherwise `HOLD`.
3. It splits by `TRAIN_CUTOFF_DATE`: dates before the cutoff are train, dates on/after are validation. It balances each split to the smallest class (`random_state=42`) and writes ChatML JSONL:
   - `training/nse_train.jsonl`
   - `training/nse_val.jsonl`
4. `train_qlora.py` loads the JSONL as ChatML, applies the model chat template, and trains a 4-bit QLoRA model. It exports a GGUF and writes `training/Modelfile`.

Each JSONL line looks like:

```json
{"messages":[{"role":"system","content":"You are an NSE market analyst."},{"role":"user","content":"Symbol ITC RSI 52.44 EMA20 192.47 EMA50 195.74 ATR 9.5536 RelVol 0.67 autocorr 0.005"},{"role":"assistant","content":"HOLD"}]}
```

The JSONL does not store timestamps; the train/validation split was decided when the files were built.

## 2. Prerequisites

- NVIDIA GPU with 12-16 GB+ VRAM (16 GB recommended) and compute capability 7.5+ (Ampere or newer) for 4-bit QLoRA. 8 GB is generally not enough; CPU training is impractical.
- Python 3.10-3.12 recommended (the repo says 3.9+; the bundled venv is 3.12). Unsloth/bitsandbytes work best on supported versions; avoid very new Python releases unless verified.
- About 20 GB free disk for the base model, Hugging Face cache, datasets, checkpoints, and GGUF.
- Internet for pip installs and the first Hugging Face model download.
- Ollama installed and running for packaging/inference (not required for the training step itself).
- A working NVIDIA driver/CUDA setup compatible with the installed PyTorch. Check:

```bash
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

`torch.cuda.is_available()` must be `True` for GPU training.

## 3. Install dependencies

Quick approach using the bundled virtual environment:

```bash
cd /path/to/N473N_nse_data_agent
./setup.sh
source venv/bin/activate
```

`setup.sh` creates/reuses `venv/` and installs `requirements.txt`, which includes the training dependencies (`torch`, `transformers`, `unsloth`, `trl`, `bitsandbytes`, `accelerate`, `datasets`). A fresh environment is also fine:

```bash
cd /path/to/N473N_nse_data_agent
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If `unsloth`, `torch`, or CUDA imports fail, use a fresh venv and follow Unsloth's installation instructions for your PyTorch/CUDA combination. Do not mix system, conda, and venv packages. Verify:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "import unsloth, trl; print('libs ok')"
```

The second command may print warnings; what matters is that it imports and CUDA is available.

### Configure

```bash
cp -n .env.example .env
```

Edit `.env` (or export the variables in your shell) and set at least:

- `TRAIN_CUTOFF_DATE=YYYY-MM-DD` — train rows are strictly before this date; validation rows are on/after it, using IST calendar dates. The example value is `2024-01-01`.
- `OLLAMA_MODEL=nse-custom-llm` — model name used by `agent.py`/`app.py`.

The checked-in `data_cache/` ends on 2021-04-30, so the default `2024-01-01` produces an empty validation split. With the bundled data, use a cutoff inside the range, for example `2021-01-01`. Check the range:

```bash
python - <<'PY'
import glob, pandas as pd
files = glob.glob("data_cache/*.csv")
df = pd.concat([pd.read_csv(f, usecols=["Date"]) for f in files], ignore_index=True)
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
print(df["Date"].min().date(), df["Date"].max().date())
PY
```

If your real data extends past 2024-01-01, the default is fine.

## 4. Prepare the data

- Put OHLCV files in `data_cache/` (CSV or Parquet). The current builder reads CSV and Parquet; `.duckdb` files are ignored even though the extension is checked.
- Required columns (case-insensitive): `symbol` or `ticker`, `date`/`timestamp`/`datetime`, `open`, `high`, `low`, `close`, and `volume` or `vol`. The builder does not map `ltp` to `close` (the database sync does); rename `LTP` to `Close` if needed.
- One row per bar per symbol is expected. Sort/duplicate-free timestamps are preferred; the builder does not deduplicate.
- Keep `data_cache/` limited to OHLCV files. The loader ignores unreadable files, but a readable CSV without the required columns can raise a `KeyError` during feature computation.
- Timestamps are parsed as UTC and converted to Asia/Kolkata; the split uses the resulting IST date. Date-only inputs are treated as midnight UTC and remain on the same calendar date in IST.
- Each symbol needs at least ~55 rows: the first sample starts at index 50 (EMA50/RSI14/ATR14 warm-up) and the last 5 bars are needed for the 5-bar label.

## 5. Build the dataset

From the repository root (the current `build_dataset.py` resolves the repo root and `data_cache` from its own location, so it also works from other directories):

```bash
python training/build_dataset.py
```

Expected output:

```text
done <train_rows> <val_rows>
```

Both counts must be greater than zero. Then check:

```bash
wc -l training/nse_train.jsonl training/nse_val.jsonl
head -n 1 training/nse_train.jsonl
```

If validation is `0`, the cutoff is after the latest bar. Set `TRAIN_CUTOFF_DATE` to a date inside your data range and rerun. The build overwrites both JSONL files.

Notes and current limitations:

- Each split is balanced to the smallest class, so `BUY`, `SELL`, and `HOLD` counts are equal in each file. This can discard a lot of data and changes the class prior relative to the raw market.
- On the bundled data, a build at the default cutoff produced 134,220 training rows and 0 validation rows.
- The builder takes several minutes for 100k+ rows on CPU; the per-row loop dominates. Let it finish and look for `done ...`.
- `autocorr` is currently computed over the full symbol history, including bars after the row being classified. That is a lookahead leak. For a leak-free model, compute it on a trailing/expanding window or remove it. (The build computes it once per symbol rather than once per row, but the full-sample window remains.)
- Generated files may be committed/pushed by `auto_sync_training.py` if that watcher is running; see the root README.

## 6. Train QLoRA

From the repository root (`train_qlora.py` uses paths relative to the current directory, so run it from the root):

```bash
python training/train_qlora.py
```

Default configuration:

| Setting | Value |
|---|---|
| Base model | `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` (4-bit) |
| Sequence length | 2048 |
| LoRA | r=16, alpha=16, dropout 0, all linear projections |
| Effective batch | 2 per device x 4 gradient accumulation = 8 |
| Optimizer | adamw_8bit |
| Learning rate | 2e-4 |
| Warmup | 5 steps |
| Limit | `max_steps=60` |
| Precision | fp16 |
| Output | `training/outputs`, GGUF, `training/Modelfile` |

`max_steps=60` with an effective batch of 8 means about 480 examples are seen, regardless of the dataset size. This is a quick smoke-test/default budget, not a converged fine-tune. Increase `max_steps` (or use `num_train_epochs` and remove `max_steps`) for a real run; do not set both. Expect minutes to under an hour on a modern GPU for 60 steps, depending on hardware and sequence length.

The first run downloads the base model (several GB). Monitor GPU usage with:

```bash
watch -n 5 nvidia-smi
```

After training, verify the artifacts:

```bash
ls -la training/*.gguf training/Modelfile
ls training/outputs
```

The script writes `training/Modelfile` with:

```
FROM ./nse-custom-llm-unsloth.Q4_K_M.gguf
PARAMETER temperature 0.2
SYSTEM "NSE analyst"
```

If the actual GGUF filename differs, update the `FROM` path in `training/Modelfile` (or Ollama will fail to resolve it).

Useful adjustments (edit `training/train_qlora.py`):

- **CUDA out of memory:** set `per_device_train_batch_size=1` and `gradient_accumulation_steps=8` (same effective batch), or reduce `max_seq_length` to 1024. The sequence length appears in both `FastLanguageModel.from_pretrained` and `SFTTrainer`; change both.
- **fp16 overflow/NaN:** try `fp16=False` and `bf16=True` on Ampere or newer.
- **More training:** raise `max_steps`, or replace it with `num_train_epochs=N` and remove `max_steps`.
- **No Weights & Biases:** run `export WANDB_DISABLED=true` (or set `report_to="none"` in `TrainingArguments`).
- **Empty validation:** fix the cutoff/data first; the trainer expects a usable evaluation set. An empty eval set can cause an error or skipped evaluation depending on the library version.

## 7. Package with Ollama

Run from the `training` directory because the Modelfile uses a relative `FROM` path:

```bash
cd /path/to/N473N_nse_data_agent/training
ollama create nse-custom-llm -f Modelfile
ollama list
ollama run nse-custom-llm
```

Test it with the training format:

```text
Symbol RELIANCE RSI 55.00 EMA20 100.00 EMA50 98.00 ATR 2.0000 RelVol 1.20 autocorr 0.010
```

Expected output is a single label: `BUY`, `SELL`, or `HOLD`. The model was trained on this compact feature line; free-form questions may produce poor or unrelated answers. If `ollama create` fails on the `FROM` path, check `ls *.gguf` in `training/` and update the Modelfile to the actual filename. Ensure Ollama is installed/running (`ollama serve` if needed).

## 8. Use the model

- Set `OLLAMA_MODEL=nse-custom-llm` in `.env` (already the default in `.env.example`).
- CLI agent: `python agent.py RELIANCE.NS --interval 15m` (requires PostgreSQL, synced data, and the quant tools; see the root README).
- Web app: `streamlit run app.py`.

### Important limitation: agent/tool mismatch

`agent.py` expects the model to call tools (`get_technical_regime`, `find_repeating_patterns`, `analyze_stock_behavior`, `forecast_price_range`) and return a structured report with probabilities. The fine-tune's training targets are only `BUY`/`SELL`/`HOLD` from a feature line; it contains no tool-call or report examples. It may work as a lightweight label classifier, but it is not a drop-in replacement for the tool-calling agent. For agent behavior, keep a tool-capable/base model or train on tool-call/report traces that match `agent.py`'s prompts and tool schemas. Evaluate before relying on it for trading decisions.

## Troubleshooting

| Symptom | Check / fix |
|---|---|
| `build_dataset.py` prints `no data` | `data_cache/` is missing/empty or has no readable CSV/Parquet with OHLCV columns. |
| Validation count is `0` | `TRAIN_CUTOFF_DATE` is after the latest bar. Set it inside the data range (bundled data ends 2021-04-30). |
| `KeyError` for `close`/`volume`/`symbol` | A CSV lacks a required column or uses an unsupported alias (e.g., `LTP` for close). Rename/normalize columns or clean `data_cache/`. |
| Build is slow or appears hung | It is CPU-bound; 100k+ rows can take several minutes. Wait for `done ...`; ensure enough RAM/disk. |
| `CUDA out of memory` | Reduce batch/sequence length, close other GPU processes, use a 16 GB+ GPU if possible. |
| `torch`/CUDA/unsloth import errors | Use a fresh venv, matching CUDA wheels, and Unsloth's install guide; verify `torch.cuda.is_available()`. |
| bitsandbytes 4-bit errors on older GPU | Compute capability below 7.5 may not support the required kernels; use a newer GPU or a different quantization/approach. |
| `ollama create` fails on `FROM` | Run from `training/`, verify the GGUF filename, and update the Modelfile path. |
| Model answers conversations instead of a label | Use the exact feature-line format; temperature is 0.2 in the Modelfile. This is a classifier, not a general assistant. |
| Trainer fails on an empty eval dataset | Fix the cutoff/data so `nse_val.jsonl` is non-empty. |
| Dataset is smaller than expected | Class balancing shrinks each split to the smallest class; check per-symbol row counts and the cutoff. |

## Before production / limitations

- **Lookahead leak:** `autocorr` is computed over the full symbol history, including future bars. Fix it (trailing/expanding window) or remove it before trusting validation metrics.
- **No probabilities/tool calls:** the model outputs a discrete label only. It was not trained for the agent's tool-calling or probability-reporting behavior.
- **Balanced splits:** balancing changes class priors; validate on a naturally distributed, out-of-time set if base rates matter.
- **Short default run:** `max_steps=60` is a smoke test. Train longer with validation and tune hyperparameters before use.
- **Data quality:** survivorship/delisting, corporate actions, missing bars, and timestamp/timezone issues are not handled by the builder. Use clean, point-in-time data.
- **Not financial advice.** Do not use this model for live trading without backtesting, risk controls, and out-of-sample validation.