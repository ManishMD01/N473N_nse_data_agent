import argparse
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from config_loader import load_config, ROOT


def parse_args():
    parser = argparse.ArgumentParser(description="Build the NSE training dataset.")
    parser.add_argument("--config", default=None, help="Path to a JSON config file (default: training/config.json)")
    return parser.parse_args()


load_dotenv()
BUILD = load_config(parse_args().config)["build"]


def load_df():
    con = duckdb.connect()
    frames = []
    dirs = [ROOT / "data_cache", ROOT / "processed_data"]
    for d in dirs:
        if not d.exists():
            continue
        for path in d.rglob("*"):
            if path.suffix.lower() in (".csv", ".parquet"):
                try:
                    if path.suffix.lower() == ".csv":
                        frames.append(con.execute(f"SELECT * FROM read_csv_auto('{path}')").df())
                    else:
                        frames.append(con.execute(f"SELECT * FROM read_parquet('{path}')").df())
                except Exception:
                    pass
    con.close()
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def rsi(s, n):
    d = s.diff()
    g = d.clip(lower=0).rolling(n).mean()
    l = (-d.clip(upper=0)).rolling(n).mean()
    rs = g / l.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def atr(df, n):
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - df["close"].shift()).abs(),
            (df["low"] - df["close"].shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n).mean()


def normalize_columns(df):
    lower = {column.lower(): column for column in df.columns}
    rename = {}
    for target, aliases in BUILD["column_aliases"].items():
        for alias in aliases:
            if alias in lower:
                rename[lower[alias]] = target
                break
    return df.rename(columns=rename)


def main():
    df = load_df()
    if df.empty:
        print("no data")
        return

    df = normalize_columns(df)
    required = {"symbol", "ts", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns after normalization: {', '.join(sorted(missing))}")

    df["ts"] = pd.to_datetime(df["ts"], errors="coerce", utc=True).dt.tz_convert(BUILD["timezone"])
    df = df.sort_values(["symbol", "ts"])

    horizon = BUILD["forecast_horizon"]
    warmup = BUILD["warmup_bars"]
    buy_threshold = BUILD["buy_threshold"]
    sell_threshold = BUILD["sell_threshold"]
    out_rows = []

    for symbol, group in df.groupby("symbol"):
        group = group.reset_index(drop=True)
        close = group["close"]
        autocorr = float(close.pct_change().autocorr())
        group["rsi"] = rsi(close, BUILD["rsi_length"])
        group["ema_fast"] = ema(close, BUILD["ema_fast"])
        group["ema_slow"] = ema(close, BUILD["ema_slow"])
        group["atr"] = atr(group, BUILD["atr_length"])
        group["relvol"] = group["volume"] / group["volume"].rolling(BUILD["relative_volume_window"]).mean()
        group["fwd"] = close.shift(-horizon) / close - 1

        for i in range(warmup, len(group) - horizon):
            row = group.iloc[i]
            fwd = row["fwd"]
            features = (row["rsi"], row["ema_fast"], row["ema_slow"], row["atr"], row["relvol"], fwd)
            if not np.all(np.isfinite(features)):
                continue
            if fwd > buy_threshold:
                label = "BUY"
            elif fwd < -sell_threshold:
                label = "SELL"
            else:
                label = "HOLD"
            content = (
                f"Symbol {symbol} RSI {row['rsi']:.2f} "
                f"EMA{BUILD['ema_fast']} {row['ema_fast']:.2f} "
                f"EMA{BUILD['ema_slow']} {row['ema_slow']:.2f} "
                f"ATR {row['atr']:.4f} RelVol {row['relvol']:.2f} "
                f"autocorr {autocorr:.3f}"
            )
            out_rows.append({"ts": row["ts"], "label": label, "content": content})

    cutoff = BUILD["cutoff_date"]
    train_df = pd.DataFrame([row for row in out_rows if str(row["ts"])[:10] < cutoff])
    val_df = pd.DataFrame([row for row in out_rows if str(row["ts"])[:10] >= cutoff])

    def balance(frame, seed):
        if frame.empty:
            return frame
        count = frame["label"].value_counts().min()
        return pd.concat(
            [frame[frame["label"] == label].sample(count, random_state=seed) for label in frame["label"].unique()]
        )

    if BUILD["balance_classes"]:
        train_df = balance(train_df, BUILD["balance_seed"])
        val_df = balance(val_df, BUILD["balance_seed"])

    def to_chatml(frame, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as handle:
            for _, row in frame.iterrows():
                obj = {
                    "messages": [
                        {"role": "system", "content": "You are an NSE market analyst."},
                        {"role": "user", "content": row["content"]},
                        {"role": "assistant", "content": row["label"]},
                    ]
                }
                handle.write(json.dumps(obj) + "\n")

    to_chatml(train_df, BUILD["train_output"])
    to_chatml(val_df, BUILD["validation_output"])
    # Archive newly placed source files into processed_data/
    import shutil
    incoming = ROOT / "data_cache"
    archive = ROOT / "processed_data"
    archive.mkdir(parents=True, exist_ok=True)
    if incoming.exists():
        for path in incoming.iterdir():
            dest = archive / path.name
            if path.is_dir():
                shutil.copytree(path, dest, dirs_exist_ok=True)
                shutil.rmtree(path)
            else:
                shutil.move(str(path), str(dest))
    if train_df.empty or val_df.empty:
        print("warning: empty train or validation split; check build.cutoff_date", file=sys.stderr)
    print("done", len(train_df), len(val_df))


if __name__ == "__main__":
    main()