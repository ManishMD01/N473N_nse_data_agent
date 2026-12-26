import os, json
import numpy as np
import pandas as pd
import psycopg2
from langchain.tools import tool
from dotenv import load_dotenv
load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")
IST = "Asia/Kolkata"

def _fetch(symbol, interval):
    # interval: 15m/1h/1d -> use date_bin anchored
    unit = {"15m":"15 minutes","1h":"1 hour","1d":"1 day"}[interval]
    conn = psycopg2.connect(DATABASE_URL)
    q = f"""
    SELECT date_bin('{unit}'::interval, ts, TIMESTAMPTZ '2020-01-01 09:15:00+05:30') AS bucket,
           (array_agg(open ORDER BY ts))[1] AS open,
           max(high) AS high, min(low) AS low,
           (array_agg(close ORDER BY ts DESC))[1] AS close,
           sum(volume) AS volume
    FROM nse_ohlcv WHERE symbol=%s
    GROUP BY bucket ORDER BY bucket
    """
    df = pd.read_sql(q, conn, params=(symbol,))
    conn.close()
    return df

def _indicators(df):
    c = df["close"]
    rsi = 100 - 100/(1 + (c.diff().clip(lower=0).rolling(14).mean() / (-c.diff().clip(upper=0)).rolling(14).mean()))
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    tr = pd.concat([df["high"]-df["low"], (df["high"]-c.shift()).abs(), (df["low"]-c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    volratio = df["volume"]/df["volume"].rolling(20).mean()
    return rsi, ema20, ema50, atr, volratio

@tool
def get_technical_regime(symbol: str, interval: str) -> str:
    df = _fetch(symbol, interval)
    if len(df) < 60:
        return json.dumps({"error": "insufficient bars"})
    rsi, ema20, ema50, atr, volratio = _indicators(df)
    last = df.iloc[-1]
    regime = "Sideways"
    if ema20.iloc[-1] > ema50.iloc[-1] and rsi.iloc[-1] > 50:
        regime = "Bullish"
    elif ema20.iloc[-1] < ema50.iloc[-1] and rsi.iloc[-1] < 50:
        regime = "Bearish"
    return json.dumps({
        "symbol": symbol, "interval": interval,
        "close": float(last["close"]), "rsi14": float(rsi.iloc[-1]),
        "ema20": float(ema20.iloc[-1]), "ema50": float(ema50.iloc[-1]),
        "atr14": float(atr.iloc[-1]), "vol_ratio": float(volratio.iloc[-1]),
        "regime": regime,
    })

@tool
def find_repeating_patterns(symbol: str, interval: str, window: int = 20, forward_bars: int = 8, top_k: int = 5) -> str:
    df = _fetch(symbol, interval)
    if len(df) < window + forward_bars + 5:
        return json.dumps({"error": "insufficient bars"})
    closes = df["close"].values.astype(float)
    # z-normalize sliding windows
    def znorm(w):
        return (w - w.mean()) / (w.std() + 1e-9)
    n = len(closes)
    windows = []
    for i in range(n - window - forward_bars):
        windows.append((i, znorm(closes[i:i+window])))
    cur = znorm(closes[-window:])
    # cosine sim
    sims = []
    for i, w in windows:
        # exclude recent overlap
        if i > n - window - forward_bars - window:
            continue
        sim = float(np.dot(cur, w) / (np.linalg.norm(cur)*np.linalg.norm(w)+1e-9))
        sims.append((i, sim))
    sims.sort(key=lambda x: -x[1])
    # non-overlapping
    chosen = []
    for i, sim in sims:
        if all(abs(i - c[0]) >= window for c in chosen):
            chosen.append((i, sim))
        if len(chosen) >= top_k:
            break
    matches = []
    fwd_returns = []
    wins = 0
    for i, sim in chosen:
        fwd = (closes[i+window+forward_bars-1] / closes[i+window-1] - 1) * 100
        fwd_returns.append(fwd)
        if fwd > 0: wins += 1
        matches.append({"date": str(df["bucket"].iloc[i]), "similarity_pct": round(sim*100, 2), "forward_return_pct": round(fwd, 2)})
    return json.dumps({
        "symbol": symbol, "interval": interval, "matches": matches,
        "avg_forward_return_pct": round(float(np.mean(fwd_returns)), 2) if fwd_returns else 0,
        "bullish_win_rate_pct": round(wins/len(fwd_returns)*100, 2) if fwd_returns else 0,
    })

@tool
def forecast_price_range(symbol: str, interval: str, horizon: int = 5) -> str:
    df = _fetch(symbol, interval)
    if len(df) < 30:
        return json.dumps({"error": "insufficient bars"})
    closes = df["close"].values.astype(float)
    # try chronos
    try:
        import torch
        from chronos import ChronosPipeline
        pipe = ChronosPipeline.from_pretrained("amazon/chronos-t5-small", device_map="cpu", torch_dtype=torch.float32)
        import torch as t
        ctx = t.tensor(closes[-64:]).unsqueeze(0)
        samples = pipe.predict(ctx, horizon)
        q10 = float(t.quantile(samples, 0.1))
        q50 = float(t.quantile(samples, 0.5))
        q90 = float(t.quantile(samples, 0.9))
        method = "chronos-t5-small"
    except Exception:
        # fallback ATR bands
        last = closes[-1]
        atr = float(np.mean(np.abs(np.diff(closes[-15:]))))
        q50 = last
        q10 = last - 1.645*atr*np.sqrt(horizon)
        q90 = last + 1.645*atr*np.sqrt(horizon)
        method = "atr-fallback"
    return json.dumps({"symbol": symbol, "interval": interval, "horizon": horizon, "p10": q10, "p50": q50, "p90": q90, "method": method})
