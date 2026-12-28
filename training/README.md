# Training the NSE Custom LLM

This guide trains a QLoRA fine-tune of Qwen2.5-7B-Instruct, exports it as a Q4_K_M GGUF, and registers it with Ollama as `nse-custom-llm`. The model reads a compact technical snapshot and predicts the next 5 bars direction as `BUY`, `SELL`, or `HOLD`.

> **Scope:** this is a classifier fine-tune. It is not trained to call tools, return probabilities, or write full analyst reports. See [Limitations](#before-production--limitations) before using it with `agent.py`.

## Quick start

From the repository root, after installing dependencies (section 3):

```bash
python training/build_dataset.py
python training/train_qlora.py

cd training
ollama create nse-custom-llm -f Modelfile
```

All build and training settings are in [`config.json`](config.json). The default cutoff is `2021-01-01`, which works with the bundled data (it ends `2021-04-30`); change it for newer data. Expected: `build_dataset.py` prints `done <train_rows> <val_rows>` with both counts greater than zero; `train_qlora.py` prints `done`; Ollama registers the model.

## Configuration

[`config.json`](config.json) is the single file for dataset-building and training parameters. Relative paths are resolved from the repository root. Both scripts accept an alternate file with `--config` or `TRAINING_CONFIG`; the alternate is merged over the default config. `TRAIN_CUTOFF_DATE` in `.env` or the shell still overrides `build.cutoff_date` for backward compatibility.

Key settings:

- `build.cutoff_date`, `build.cache_dir`, `build.train_output`, `build.validation_output` — split date, input cache, and output JSONL paths.
- `build.rsi_length`, `build.ema_fast`, `build.ema_slow`, `build.atr_length`, `build.relative_volume_window`, `build.forecast_horizon`, `build.warmup_bars` — indicator and warm-up settings. `warmup_bars` must be at least the largest indicator window.
- `build.buy_threshold`, `build.sell_threshold` — positive return thresholds for BUY/SELL.
- `build.balance_classes`, `build.balance_seed` — whether to balance each split and the sampling seed.
- `train.per_device_train_batch_size`, `train.gradient_accumulation_steps` — effective batch is their product times the number of GPUs (defaults 2 × 4 = 8).
- `train.max_seq_length`, `train.lora_r`, `train.lora_alpha`, `train.learning_rate`, `train.warmup_steps`, `train.max_steps` or `train.num_train_epochs`, `train.fp16`/`train.bf16`, `train.optim`, `train.output_dir` — main training controls. Set only one of `max_steps`/`num_train_epochs` and only one of `fp16`/`bf16`.
- `train.train_file`, `train.validation_file`, `train.save_gguf_dir`, `train.modelfile_path`, `train.modelfile_from`, `train.modelfile_temperature`, `train.modelfile_system` — dataset paths, GGUF output, Modelfile (and an optional FROM override), and inference defaults.

The loader rejects invalid combinations (for example, neither/both of `max_steps` and `num_train_epochs`, both precisions, an invalid cutoff, or `eval_steps` without `eval_strategy`). Missing keys fall back to the bundled defaults. Example: change the cutoff and effective batch while keeping the rest:

```json
{
  "build": { "cutoff_date": "2021-01-01" },
  "train": {
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 8,
    "max_steps": 300
  }
}
```

Pass it with `--config path/to/config.json` or `TRAINING_CONFIG=path/to/config.json`.

With the bundled `config.json`, build defaults are: cutoff `2021-01-01`, cache `data_cache`, outputs `training/nse_train.jsonl` and `training/nse_val.jsonl`, timezone `Asia/Kolkata`, RSI 14, EMA 20/50, ATR 14, relative-volume window 20, forecast horizon 5, warm-up 50 bars, thresholds 1%/1%, class balancing enabled with seed 42.

## 1. What the training pipeline does

1. `build_dataset.py` reads every `.csv`/`.parquet` file under `data_cache/` (recursively), normalizes OHLCV column names, converts timestamps to Asia/Kolkata, and computes per symbol:
   - RSI14, EMA20, EMA50, ATR14, relative volume (20-bar average), and the 5-bar-ahead return.
   - `autocorr` (autocorrelation of returns; currently computed over the full symbol history).
2. It emits a row for each bar from index 50 to `len-6` (warm-up and label horizon excluded). Label: `BUY` if the 5-bar return is greater than +1%, `SELL` if less than -1%, otherwise `HOLD`.
3. It splits by `build.cutoff_date`: dates before the cutoff are train, dates on/after are validation. If `build.balance_classes` is true, each split is balanced to the smallest class using `build.balance_seed`; it writes ChatML JSONL to `build.train_output` and `build.validation_output` (defaults `training/nse_train.jsonl` and `training/nse_val.jsonl`).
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

Training and dataset parameters are controlled by [`config.json`](config.json), not by editing the Python scripts. Edit `build.cutoff_date`, batch sizes, learning rate, and so on there, then run the build/training commands. For an alternate file, use `--config` or `TRAINING_CONFIG` as shown in the [Configuration](#configuration) section.

For the application/agent settings, copy `.env.example` to `.env` and set `DATABASE_URL`, `OLLAMA_MODEL`, etc. `TRAIN_CUTOFF_DATE` is optional and overrides `build.cutoff_date` if present.

The checked-in `data_cache/` ends on 2021-04-30, and the config default cutoff is `2021-01-01`, so the default build produces a non-empty validation split. If your data ends earlier, or you want a different split, change `build.cutoff_date`. Check the range:

```bash
python - <<'PY'
import glob, pandas as pd
files = glob.glob("data_cache/*.csv")
df = pd.concat([pd.read_csv(f, usecols=["Date"]) for f in files], ignore_index=True)
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
print(df["Date"].min().date(), df["Date"].max().date())
PY
```

If your real data extends past 2024-01-01 and you want that split, set `build.cutoff_date` accordingly (or export `TRAIN_CUTOFF_DATE`).

## 4. Prepare the data

- Put OHLCV files in `data_cache/` (CSV or Parquet). The current builder reads CSV and Parquet; `.duckdb` files are ignored even though the extension is checked.
- Required columns (case-insensitive): `symbol` or `ticker`, `date`/`timestamp`/`datetime`, `open`, `high`, `low`, `close`, and `volume` or `vol`. The defaults are in `build.column_aliases`; add `ltp` as a `close` alias there if your data uses it instead of `close`.
- One row per bar per symbol is expected. Sort/duplicate-free timestamps are preferred; the builder does not deduplicate.
- Keep `data_cache/` limited to OHLCV files. The loader ignores unreadable files, but a readable CSV without the required columns raises a clear `ValueError` listing the missing columns.
- Timestamps are parsed as UTC and converted to `build.timezone` (default Asia/Kolkata); the split uses the resulting date. Date-only inputs are treated as midnight UTC and remain on the same calendar date in IST.
- With the defaults (`warmup_bars=50`, `forecast_horizon=5`), each symbol needs at least ~56 rows: the first sample starts at index 50 and the last 5 bars are needed for the label. Larger indicator windows or a different warm-up/horizon change this; the config loader requires `warmup_bars` to be at least the largest indicator window.

## 5. Build the dataset

From the repository root (the script resolves paths from its own location, so it also works from other directories). Settings come from `config.json`; use `--config` or `TRAINING_CONFIG` for an alternate file:

```bash
python training/build_dataset.py
# python training/build_dataset.py --config path/to/config.json
```

Expected output:

```text
done <train_rows> <val_rows>
```

With the bundled data and current defaults, that is `done 132285 1935`; the checked-in JSONLs contain 132,285 training and 1,935 validation rows. Counts vary with your data and config, but both must be greater than zero. Then check:

```bash
wc -l training/nse_train.jsonl training/nse_val.jsonl
head -n 1 training/nse_train.jsonl
```

If validation is `0`, `build.cutoff_date` is after the latest bar. Set it in `config.json` (or override `TRAIN_CUTOFF_DATE`) to a date inside your data range and rerun. The build overwrites both output files.

Notes and current limitations:

- When `build.balance_classes` is true, each split is balanced to the smallest class, so `BUY`, `SELL`, and `HOLD` counts are equal in each file. This can discard a lot of data and changes the class prior relative to the raw market. Set it to `false` to keep the natural distribution.
- With the previous default cutoff `2024-01-01`, a build produced 134,220 training rows and 0 validation rows on the bundled data (it ends `2021-04-30`). The current default `2021-01-01` produces a non-empty validation split, and the checked-in JSONLs are from that build (132,285/1,935 rows with defaults).
- The builder takes several minutes for 100k+ rows on CPU; the per-row loop dominates. Let it finish and look for `done ...`.
- `autocorr` is currently computed over the full symbol history, including bars after the row being classified. That is a lookahead leak. For a leak-free model, compute it on a trailing/expanding window or remove it. (The build computes it once per symbol rather than once per row, but the full-sample window remains.)
- Generated files may be committed/pushed by `auto_sync_training.py` if that watcher is running; see the root README.

## 6. Train QLoRA

Settings come from `config.json`; the script resolves paths from the repo root, so it can be run from any directory. Use `--config` or `TRAINING_CONFIG` for an alternate file:

```bash
python training/train_qlora.py
# python training/train_qlora.py --config path/to/config.json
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

Useful adjustments (change these in `training/config.json`, then rerun `train_qlora.py`):

- **CUDA out of memory:** set `train.per_device_train_batch_size=1` and `train.gradient_accumulation_steps=8` (same effective batch), or set `train.max_seq_length=1024`. The config value is used for both model loading and training.
- **fp16 overflow/NaN:** set `train.fp16=false` and `train.bf16=true` on Ampere or newer.
- **More training:** set `train.max_steps` higher, or set `train.max_steps=null` and `train.num_train_epochs=N`. The loader rejects both or neither.
- **Validation during training:** set `train.eval_strategy="steps"` and `train.eval_steps=N` (the default is no evaluation). The loader requires `eval_steps` when `eval_strategy="steps"`.
- **No Weights & Biases:** run `export WANDB_DISABLED=true`.
- **Empty validation:** fix `build.cutoff_date`/the data first; the trainer expects a usable evaluation set. An empty eval set can cause an error or skipped evaluation depending on the library version.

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
| Validation count is `0` | `build.cutoff_date` (or `TRAIN_CUTOFF_DATE`) is after the latest bar. Set it inside the data range (bundled data ends 2021-04-30). |
| Missing-column error for `close`/`volume`/`symbol` | A CSV lacks a required column or the configured aliases do not match (e.g., `LTP` for close). Add an alias in `build.column_aliases` or clean `data_cache/`. |
| Config validation error | Check the field name/value in `config.json`; the loader rejects invalid combinations and values. |
| Config file not found | Pass a valid `--config` path or check `TRAINING_CONFIG`; the default is `training/config.json`. |
| Build is slow or appears hung | It is CPU-bound; 100k+ rows can take several minutes. Wait for `done ...`; ensure enough RAM/disk. |
| `CUDA out of memory` | Reduce batch/sequence length, close other GPU processes, use a 16 GB+ GPU if possible. |
| `torch`/CUDA/unsloth import errors | Use a fresh venv, matching CUDA wheels, and Unsloth's install guide; verify `torch.cuda.is_available()`. |
| bitsandbytes 4-bit errors on older GPU | Compute capability below 7.5 may not support the required kernels; use a newer GPU or a different quantization/approach. |
| `ollama create` fails on `FROM` | Run from `training/`, verify the GGUF filename, and update the Modelfile path. |
| Model answers conversations instead of a label | Use the exact feature-line format; temperature is 0.2 in the Modelfile. This is a classifier, not a general assistant. |
| Trainer fails on an empty eval dataset | Fix `build.cutoff_date`/the data so the validation JSONL is non-empty. |
| Dataset is smaller than expected | `build.balance_classes` shrinks each split to the smallest class; set it to `false` or check per-symbol row counts and the cutoff. |

## Before production / limitations

- **Lookahead leak:** `autocorr` is computed over the full symbol history, including future bars. Fix it (trailing/expanding window) or remove it before trusting validation metrics.
- **No probabilities/tool calls:** the model outputs a discrete label only. It was not trained for the agent's tool-calling or probability-reporting behavior.
- **Balanced splits:** balancing changes class priors; validate on a naturally distributed, out-of-time set if base rates matter.
- **Short default run:** `max_steps=60` is a smoke test. Train longer with validation and tune hyperparameters before use.
- **Data quality:** survivorship/delisting, corporate actions, missing bars, and timestamp/timezone issues are not handled by the builder. Use clean, point-in-time data.
- **Not financial advice.** Do not use this model for live trading without backtesting, risk controls, and out-of-sample validation.