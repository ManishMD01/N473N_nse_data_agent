import os, json, argparse
import duckdb, pandas as pd, numpy as np
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()
CUTOFF = os.getenv("TRAIN_CUTOFF_DATE", "2024-01-01")
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data_cache"

def load_df():
    con = duckdb.connect()
    frames = []
    for p in CACHE.rglob("*"):
        if p.suffix.lower() in (".csv", ".parquet", ".duckdb"):
            try:
                if p.suffix.lower() == ".csv":
                    frames.append(con.execute(f"SELECT * FROM read_csv_auto('{p}')").df())
                elif p.suffix.lower() == ".parquet":
                    frames.append(con.execute(f"SELECT * FROM read_parquet('{p}')").df())
            except Exception:
                pass
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)

def rsi(s, n=14):
    d = s.diff(); g = d.clip(lower=0).rolling(n).mean(); l = (-d.clip(upper=0)).rolling(n).mean()
    rs = g / l.replace(0, np.nan); return 100 - 100/(1+rs)

def ema(s, n): return s.ewm(span=n, adjust=False).mean()

def atr(df, n=14):
    tr = pd.concat([df["high"]-df["low"], (df["high"]-df["close"].shift()).abs(), (df["low"]-df["close"].shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()

def main():
    df = load_df()
    if df.empty:
        print("no data"); return
    # normalize columns
    lower = {c.lower(): c for c in df.columns}
    rename = {}
    for k, aliases in {"symbol":["symbol","ticker"], "ts":["timestamp","datetime","date"], "open":["open"], "high":["high"], "low":["low"], "close":["close"], "volume":["volume","vol"]}.items():
        for a in aliases:
            if a in lower:
                rename[lower[a]] = k; break
    df = df.rename(columns=rename)
    df["ts"] = pd.to_datetime(df["ts"], errors="coerce", utc=True).dt.tz_convert("Asia/Kolkata")
    df = df.sort_values(["symbol", "ts"])
    out_rows = []
    for sym, g in df.groupby("symbol"):
        g = g.reset_index(drop=True)
        close = g["close"]
        g["rsi14"] = rsi(close, 14)
        g["ema20"] = ema(close, 20)
        g["ema50"] = ema(close, 50)
        g["atr14"] = atr(g, 14)
        g["relvol"] = g["volume"] / g["volume"].rolling(20).mean()
        g["fwd5"] = close.shift(-5) / close - 1
        for i in range(50, len(g)-5):
            row = g.iloc[i]
            fwd = row["fwd5"]
            if fwd > 0.01: label = "BUY"
            elif fwd < -0.01: label = "SELL"
            else: label = "HOLD"
            stats = {"autocorr": float(g["close"].pct_change().autocorr())}
            content = f"Symbol {sym} RSI {row['rsi14']:.2f} EMA20 {row['ema20']:.2f} EMA50 {row['ema50']:.2f} ATR {row['atr14']:.4f} RelVol {row['relvol']:.2f} autocorr {stats['autocorr']:.3f}"
            out_rows.append({"ts": row["ts"], "label": label, "content": content})
    train_df = pd.DataFrame([r for r in out_rows if str(r["ts"])[:10] < CUTOFF])
    val_df = pd.DataFrame([r for r in out_rows if str(r["ts"])[:10] >= CUTOFF])
    # balance
    def balance(d):
        if d.empty: return d
        mn = d["label"].value_counts().min()
        return pd.concat([d[d["label"]==l].sample(mn, random_state=42) for l in d["label"].unique()])
    train_df = balance(train_df); val_df = balance(val_df)
    def to_chatml(d, path):
        with open(path, "w") as f:
            for _, r in d.iterrows():
                obj = {"messages": [
                    {"role": "system", "content": "You are an NSE market analyst."},
                    {"role": "user", "content": r["content"]},
                    {"role": "assistant", "content": r["label"]},
                ]}
                f.write(json.dumps(obj) + "\n")
    to_chatml(train_df, str(ROOT / "training" / "nse_train.jsonl"))
    to_chatml(val_df, str(ROOT / "training" / "nse_val.jsonl"))
    print("done", len(train_df), len(val_df))

if __name__ == "__main__":
    main()
