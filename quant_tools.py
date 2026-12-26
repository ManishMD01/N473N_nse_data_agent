import os, json
import numpy as np
import pandas as pd
import psycopg2
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")
IST = timezone(timedelta(hours=5, minutes=30))

def get_df(symbol, interval):
    conn = psycopg2.connect(DATABASE_URL)
    # resample via date_bin anchored at 09:15 IST
    base = "09:15:00+05:30"
    if interval == "15m":
        step = "15 minutes"
    elif interval == "1h":
        step = "1 hour"
    elif interval == "1d":
        step = "1 day"
    else:
        step = "15 minutes"
    q = f"""
        SELECT date_bin('{step}'::interval, ts, TIMESTAMP '{base.replace("+05:30","")}') AS bucket,
               (array_agg(open ORDER BY ts))[1] AS open,
               MAX(high) AS high, MIN(low) AS low,
               (array_agg(close ORDER BY ts DESC))[1] AS close,
               SUM(volume) AS volume
        FROM nse_ohlcv WHERE symbol=%s
        GROUP BY bucket ORDER BY bucket
    """
    df = pd.read_sql(q, conn, params=(symbol,))
    conn.close()
    if df.empty:
        return df
    df["bucket"] = pd.to_datetime(df["bucket"], utc=True).dt.tz_convert("Asia/Kolkata")
    return df

def rsi(series, n=14):
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(n).mean()
    loss = (-delta.clip(upper=0)).rolling(n).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def ema(series, n):
    return series.ewm(span=n, adjust=False).mean()

def atr(df, n=14):
    tr = pd.concat([df["high"]-df["low"], (df["high"]-df["close"].shift()).abs(), (df["low"]-df["close"].shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()

@tool
def get_technical_regime(symbol: str, interval: str = "15m") -> str:
    df = get_df(symbol, interval)
    if len(df) < 51:
        return json.dumps({"error": "insufficient bars"})
    close = df["close"]
    r = rsi(close, 14).iloc[-1]
    e20 = ema(close, 20).iloc[-1]
    e50 = ema(close, 50).iloc[-1]
    a = atr(df, 14).iloc[-1]
    vol_ratio = df["volume"].iloc[-1] / df["volume"].tail(20).mean()
    # squeeze: ATR < 20-bar avg ATR *0.8
    atr_series = atr(df, 14)
    squeeze = bool(atr_series.iloc[-1] < atr_series.tail(20).mean() * 0.8)
    if e20 > e50 and close.iloc[-1] > e20:
        regime = "Bullish"
    elif e20 < e50 and close.iloc[-1] < e20:
        regime = "Bearish"
    else:
        regime = "Sideways"
    out = {
        "symbol": symbol, "interval": interval,
        "close": float(close.iloc[-1]),
        "rsi14": float(r), "ema20": float(e20), "ema50": float(e50),
        "atr14": float(a), "volume_ratio": float(vol_ratio),
        "squeeze": squeeze, "regime": regime,
    }
    return json.dumps(out)

@tool
def find_repeating_patterns(symbol: str, interval: str = "15m", short_window: int = 20, long_window: int = 50, forward_bars: int = 8, top_k: int = 5) -> str:
    df = get_df(symbol, interval)
    if len(df) < long_window + forward_bars + 10:
        return json.dumps({"error": "insufficient bars"})
    close = df["close"].values.astype(float)
    # z-normalize window
    def znorm(x):
        s = x.std()
        if s == 0:
            return x - x.mean()
        return (x - x.mean()) / s
    def cosine(a, b):
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na == 0 or nb == 0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))
    matches = []
    n = len(close)
    last_end = -1
    for L in (short_window, long_window):
        # candidate query window = last L bars
        q = znorm(close[-L:])
        # scan historical
        cands = []
        for i in range(0, n - L - forward_bars):
            seg = close[i:i+L]
            sim = cosine(znorm(seg), q)
            if i + L <= n - forward_bars:
                fwd = (close[i+L+forward_bars-1] - close[i+L]) / close[i+L] * 100
                cands.append((i, sim, fwd))
        cands.sort(key=lambda x: x[1], reverse=True)
        # non-overlapping top_k
        chosen = []
        for i, sim, fwd in cands:
            if all(abs(i - c[0]) >= L for c in chosen):
                chosen.append((i, sim, fwd))
                if len(chosen) >= top_k:
                    break
        for i, sim, fwd in chosen:
            matches.append({"window": L, "index": i, "date": str(df["bucket"].iloc[i]), "similarity_pct": round(sim*100, 2), "forward_return_pct": round(fwd, 2)})
    # aggregate
    if matches:
        fwd = [m["forward_return_pct"] for m in matches]
        wins = sum(1 for f in fwd if f > 0)
        avg = float(np.mean(fwd))
        winrate = wins / len(fwd) * 100
    else:
        avg, winrate = 0.0, 0.0
    out = {"matches": matches, "avg_forward_return_pct": round(avg, 2), "win_rate_pct": round(winrate, 2)}
    return json.dumps(out)

@tool
def analyze_stock_behavior(symbol: str, interval: str = "15m") -> str:
    df = get_df(symbol, interval)
    if len(df) < 60:
        return json.dumps({"error": "insufficient bars"})
    close = df["close"]
    rets = close.pct_change().dropna()
    autocorr = float(rets.autocorr(lag=1)) if len(rets) > 5 else 0.0
    # breakout follow-through: days where close > 20-bar high, measure next 5-bar return
    highs = df["high"].rolling(20).max().shift(1)
    breakout_idx = df.index[(df["close"] > highs)]
    follow = []
    for i in breakout_idx:
        if i + 5 < len(df):
            follow.append((df["close"].iloc[i+5] - df["close"].iloc[i]) / df["close"].iloc[i] * 100)
    ft_rate = float(np.mean([1 if f > 0 else 0 for f in follow]) * 100) if follow else 0.0
    atr_range = float(atr(df, 14).mean())
    vol_rel = float(df["volume"].std() / df["volume"].mean()) if df["volume"].mean() else 0.0
    profile = "Trend-Following/Momentum" if autocorr > 0.15 else ("Mean-Reverting/Choppy" if autocorr < -0.1 else "Mixed")
    out = {
        "symbol": symbol, "interval": interval,
        "return_autocorr_lag1": round(autocorr, 3),
        "breakout_followthrough_rate_pct": round(ft_rate, 2),
        "avg_atr": round(atr_range, 4),
        "volume_variability": round(vol_rel, 3),
        "profile": profile,
        "vol_breakout_reliability": round(ft_rate, 2),
    }
    return json.dumps(out)

@tool
def forecast_price_range(symbol: str, interval: str = "15m", horizon: int = 5) -> str:
    df = get_df(symbol, interval)
    if len(df) < 30:
        return json.dumps({"error": "insufficient bars"})
    close = df["close"].values.astype(float)
    last = close[-1]
    # try chronos
    try:
        from chronos import ChronosPipeline
        import torch
        pipe = ChronosPipeline.from_pretrained("amazon/chronos-t5-small", device_map="auto", torch_dtype=torch.float32)
        import torch as t
        ctx = t.tensor(close[-64:], dtype=t.float32)
        q = pipe.predict(ctx, prediction_length=horizon, num_samples=20)
        samples = q.numpy()  # (num_samples, horizon)
        terminal = samples[:, -1]
        p10, p50, p90 = np.percentile(terminal, [10, 50, 90])
        method = "chronos"
    except Exception:
        # fallback ATR bands
        a = float(atr(pd.DataFrame({"high": df["high"], "low": df["low"], "close": df["close"]}), 14).iloc[-1])
        drift = (close[-1] - close[-20]) / 20
        p50 = last + drift * horizon
        p10 = last - 1.645 * a * np.sqrt(horizon)
        p90 = last + 1.645 * a * np.sqrt(horizon)
        method = "atr_fallback"
    out = {
        "symbol": symbol, "interval": interval, "horizon": horizon,
        "last_close": float(last),
        "p10": round(float(p10), 2), "p50": round(float(p50), 2), "p90": round(float(p90), 2),
        "method": method,
    }
    return json.dumps(out)
