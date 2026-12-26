import os, hashlib, argparse, time, glob
from datetime import datetime, timezone
import pytz
import duckdb
import psycopg2
from psycopg2.extras import execute_values
from dotenv import load_dotenv

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")
FOLDER_URL = os.getenv("GDRIVE_FOLDER_URL")
CACHE_DIR = "data_cache"
os.makedirs(CACHE_DIR, exist_ok=True)
IST = pytz.timezone("Asia/Kolkata")

COL_ALIASES = {
    "symbol": ["symbol", "ticker", "scrip"],
    "ts": ["timestamp", "datetime", "date", "ts", "time"],
    "open": ["open", "o"],
    "high": ["high", "h"],
    "low": ["low", "l"],
    "close": ["close", "c", "ltp"],
    "volume": ["volume", "vol", "qty"],
}

def normalize_cols(df):
    lower = {c.lower(): c for c in df.columns}
    out = {}
    for target, aliases in COL_ALIASES.items():
        for a in aliases:
            if a in lower:
                out[target] = lower[a]
                break
    return out

def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def sync_public():
    import gdown
    gdown.download_folder(FOLDER_URL, output=CACHE_DIR, quiet=False, remaining_ok=True)

def sync_api():
    from googleapiclient.discovery import build
    from google.oauth2 import service_account
    creds_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    api_key = os.getenv("GOOGLE_API_KEY")
    if creds_path:
        creds = service_account.Credentials.from_service_account_file(creds_path, scopes=["https://www.googleapis.com/auth/drive.readonly"])
        service = build("drive", "v3", credentials=creds)
    else:
        service = build("drive", "v3", developerKey=api_key)
    # extract folder id
    fid = FOLDER_URL.rstrip("/").split("/")[-1]
    page_token = None
    files = []
    while True:
        resp = service.files().list(q=f"'{fid}' in parents", fields="nextPageToken, files(id,name)", pageToken=page_token).execute()
        files.extend(resp.get("files", []))
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    for f in files:
        dest = os.path.join(CACHE_DIR, f["name"])
        service.files().get_media(fileId=f["id"]).execute()  # warmup
        # download via requests
        import requests
        url = f"https://www.googleapis.com/drive/v3/files/{f['id']}?alt=media&key={api_key}" if api_key else None
        if url:
            r = requests.get(url, stream=True)
            with open(dest, "wb") as fh:
                for c in r.iter_content(8192):
                    fh.write(c)

def discover_files():
    out = []
    for ext in ("*.csv", "*.parquet", "*.duckdb"):
        out.extend(glob.glob(os.path.join(CACHE_DIR, ext)))
    return out

def read_file_to_df(path):
    con = duckdb.connect()
    if path.endswith(".parquet"):
        df = con.execute(f"SELECT * FROM read_parquet('{path}')").df()
    elif path.endswith(".csv"):
        df = con.execute(f"SELECT * FROM read_csv_auto('{path}')").df()
    elif path.endswith(".duckdb"):
        # attach
        con.execute(f"ATTACH '{path}' (TYPE DUCKDB)")
        tables = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
        frames = []
        for t in tables:
            frames.append(con.execute(f"SELECT * FROM {t}").df())
        import pandas as pd
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    con.close()
    return df

def upsert_df(conn, df):
    mapping = normalize_cols(df)
    if not all(k in mapping for k in ("symbol", "ts", "open", "high", "low", "close")):
        return 0
    rows = []
    for _, r in df.iterrows():
        sym = str(r[mapping["symbol"]])
        ts = pd_timestamp(r[mapping["ts"]])
        vol = int(r[mapping["volume"]]) if "volume" in mapping and pd.notna(r[mapping["volume"]]) else 0
        rows.append((sym, ts, float(r[mapping["open"]]), float(r[mapping["high"]]), float(r[mapping["low"]]), float(r[mapping["close"]]), vol))
    sql = """INSERT INTO nse_ohlcv (symbol,ts,open,high,low,close,volume) VALUES %s
             ON CONFLICT (symbol,ts) DO UPDATE SET open=EXCLUDED.open,high=EXCLUDED.high,low=EXCLUDED.low,close=EXCLUDED.close,volume=EXCLUDED.volume"""
    with conn.cursor() as cur:
        execute_values(cur, sql, rows)
    conn.commit()
    return len(rows)

def pd_timestamp(v):
    import pandas as pd
    ts = pd.to_datetime(v)
    if ts.tzinfo is None:
        ts = ts.tz_localize("Asia/Kolkata")
    else:
        ts = ts.tz_convert("Asia/Kolkata")
    return ts.to_pydatetime()

def process_all(conn):
    for path in discover_files():
        try:
            df = read_file_to_df(path)
            if df is None or df.empty:
                continue
            n = upsert_df(conn, df)
            print(f"Upserted {n} rows from {path}")
        except Exception as e:
            print(f"Error processing {path}: {e}")

def update_sync_state(conn, files):
    for path in files:
        fid = os.path.basename(path)
        cs = md5_file(path)
        with conn.cursor() as cur:
            cur.execute("""INSERT INTO sync_state (file_id,file_name,checksum,last_synced_at) VALUES (%s,%s,%s,NOW())
                           ON CONFLICT (file_id) DO UPDATE SET checksum=EXCLUDED.checksum,last_synced_at=EXCLUDED.last_synced_at""",
                        (fid, os.path.basename(path), cs))
        conn.commit()

def run_sync():
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
        sync_api()
    else:
        sync_public()
    conn = psycopg2.connect(DATABASE_URL)
    process_all(conn)
    update_sync_state(conn, discover_files())
    conn.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    if args.once:
        run_sync()
        return
    if args.watch:
        from apscheduler.schedulers.blocking import BlockingScheduler
        sched = BlockingScheduler(timezone=IST)
        for m in (11, 26, 41, 56):
            sched.add_job(run_sync, "cron", minute=m, hour="9-15", day_of_week="mon-fri")
        sched.start()
        return
    run_sync()

if __name__ == "__main__":
    main()
