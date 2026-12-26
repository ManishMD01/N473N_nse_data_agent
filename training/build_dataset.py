import os, glob, duckdb, json
import pandas as pd, numpy as np
from dotenv import load_dotenv
load_dotenv()
CACHE_DIR = "data_cache"
CUTOFF = os.getenv("TRAIN_CUTOFF_DATE", "2024-01-01")

def rsi(s, n=14):
    d = s.diff()
    g = d.clip(lower=0).rolling(n).mean()
    l = (-d.clip(upper=0)).rolling(n).mean()
    rs = g / l
    return 100 - 100/(1+rs)

def ema(s, n): return s.ewm(span=n, adjust=False).mean()
def atr(df, n=14):
    tr = pd.concat([df["high"]-df["low"], (df["high"]-df["close"].shift()).abs(), (df["low"]-df["close"].shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()

def load_all():
    frames=[]
    for path in glob.glob(os.path.join(CACHE_DIR,"*.parquet"))+glob.glob(os.path.join(CACHE_DIR,"*.csv")):
        con=duckdb.connect()
        if path.endswith(".parquet"): df=con.execute(f"SELECT * FROM read_parquet('{path}')").df()
        else: df=con.execute(f"SELECT * FROM read_csv_auto('{path}')").df()
        con.close()
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

def norm_cols(df):
    lower={c.lower():c for c in df.columns}
    m={}
    for t,al in {"symbol":["symbol","ticker"],"ts":["timestamp","datetime","date"],"open":["open"],"high":["high"],"low":["low"],"close":["close"],"volume":["volume","vol"]}.items():
        for a in al:
            if a in lower: m[t]=lower[a]; break
    return m

def main():
    df=load_all()
    m=norm_cols(df)
    df=df.rename(columns={m["symbol"]:"symbol",m["ts"]:"ts",m["open"]:"open",m["high"]:"high",m["low"]:"low",m["close"]:"close"})
    if "volume" in m: df=df.rename(columns={m["volume"]:"volume"})
    df["ts"]=pd.to_datetime(df["ts"]).dt.tz_localize("Asia/Kolkata", ambiguous="NaT", nonexistent="shift_forward") if df["ts"].dt.tz is None else pd.to_datetime(df["ts"]).dt.tz_convert("Asia/Kolkata")
    out_rows=[]
    for sym,g in df.groupby("symbol"):
        g=g.sort_values("ts").reset_index(drop=True)
        g["rsi"]=rsi(g["close"])
        g["ema20"]=ema(g["close"],20)
        g["ema50"]=ema(g["close"],50)
        g["atr"]=atr(g)
        g["relvol"]=g["volume"]/g["volume"].rolling(20).mean()
        g["fwd5"]=(g["close"].shift(-5)/g["close"]-1)*100
        for i in range(60,len(g)-5):
            r=g.iloc[i]
            if pd.isna(r["rsi"]) or pd.isna(r["fwd5"]): continue
            label="Neutral"
            if r["fwd5"]>0.5: label="Bullish"
            elif r["fwd5"]<-0.5: label="Bearish"
            prompt=f"Symbol {sym} at {r['ts']}. Close {r['close']:.2f}, RSI14 {r['rsi']:.2f}, EMA20 {r['ema20']:.2f}, EMA50 {r['ema50']:.2f}, ATR14 {r['atr']:.2f}, RelVol {r['relvol']:.2f}. Classify next 5-bar direction."
            out_rows.append({"ts":r["ts"],"symbol":sym,"label":label,"prompt":prompt,"fwd":r["fwd5"]})
    d=pd.DataFrame(out_rows)
    train=d[d["ts"]<pd.Timestamp(CUTOFF,tz="Asia/Kolkata")]
    val=d[d["ts"]>=pd.Timestamp(CUTOFF,tz="Asia/Kolkata")]
    # balance
    def balance(df):
        groups=[g for _,g in df.groupby("label")]
        n=min(len(g) for g in groups)
        return pd.concat([g.sample(n,random_state=42) for g in groups])
    train=balance(train); val=balance(val)
    def to_chatml(df, path):
        with open(path,"w") as f:
            for _,r in df.iterrows():
                obj={"messages":[
                    {"role":"system","content":"You are an NSE market analyst. Classify direction."},
                    {"role":"user","content":r["prompt"]},
                    {"role":"assistant","content":r["label"]}
                ]}
                f.write(json.dumps(obj)+"\n")
    to_chatml(train,"training/nse_train.jsonl")
    to_chatml(val,"training/nse_val.jsonl")
    print("done", len(train), len(val))

if __name__=="__main__":
    main()
