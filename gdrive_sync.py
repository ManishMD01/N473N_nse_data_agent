import os, argparse, hashlib, time, datetime as dt
from pathlib import Path
import duckdb, psycopg2
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")
FOLDER_URL = os.getenv("GDRIVE_FOLDER_URL")
CACHE = Path("data_cache")
CACHE.mkdir(exist_ok=True)

COL_MAP = {
    "symbol": ["symbol", "ticker", "scrip"],
    "ts": ["timestamp", "datetime", "date", "ts"],
    "open": ["open"],
    "high": ["high"],
    "low": ["low"],
    "close": ["close", "ltp"],
    "volume": ["volume", "vol"],
}


def norm_name(n):
    return n.strip().lower()


def resolve_cols(cols):
    lower = {norm_name(c): c for c in cols}
    out = {}
    for k, aliases in COL_MAP.items():
        for a in aliases:
            if a in lower:
                out[k] = lower[a]
                break
    return out


def get_conn():
    return psycopg2.connect(DATABASE_URL)


def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def sync_public():
    import gdown
    gdown.download_folder(FOLDER_URL, output=str(CACHE), remaining_ok=True, quiet=False)


def sync_api():
    from googleapiclient.discovery import build
    from google.oauth2 import service_account
    import requests
    key = os.getenv("GOOGLE_API_KEY")
    creds_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    if creds_path:
        creds = service_account.Credentials.from_service_account_file(creds_path, scopes=["https://www.googleapis.com/auth/drive.readonly"])
        service = build("drive", "v3", credentials=creds)
    else:
        service = build("drive", "v3", developerKey=key)
    # extract folder id
    fid = FOLDER_URL.rstrip("/").split("/")[-1]
    page_token = None
    files = []
    while True:
        resp = service.files().list(q=f"'{fid}' in parents and trashed=false", fields="nextPageToken, files(id,name)", pageToken=page_token).execute()
        files.extend(resp.get("files", []))
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    for f in files:
        dest = CACHE / f["name"]
        url = f"https://www.googleapis.com/drive/v3/files/{f['id']}?alt=media"
        if key and not creds_path:
            url += f"&key={key}"
        r = requests.get(url, stream=True)
        r.raise_for_status()
        with open(dest, "wb") as fh:
            for chunk in r.iter_content(8192):
                fh.write(chunk)


def do_sync():
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
        sync_api()
    else:
        sync_public()


def process_file(conn, path):
    p = Path(path)
    ext = p.suffix.lower()
    try:
        if ext == ".parquet":
            rel = f"read_parquet('{p.as_posix()}')"
        elif ext == ".csv":
            rel = f"read_csv_auto('{p.as_posix()}')"
        elif ext == ".duckdb":
            rel = None
        else:
            return
    except Exception:
        return
    con = duckdb.connect()
    tables = []
    if ext == ".duckdb":
        con.execute(f"ATTACH '{p.as_posix()}' AS src (TYPE DUCKDB)")
        rows = con.execute("SELECT table_name FROM information_schema.tables WHERE table_schema='src'").fetchall()
        tables = [f"src.{r[0]}" for r in rows]
    else:
        tables = [rel]
    for t in tables:
        try:
            df = con.execute(f"SELECT * FROM {t}").df()
        except Exception:
            continue
        if df.empty:
            continue
        cols = resolve_cols(list(df.columns))
        if not all(k in cols for k in ("symbol", "ts", "open", "high", "low", "close", "volume")):
            continue
        df = df.rename(columns={v: k for k, v in cols.items()})
        df["ts"] = pd_to_ts(df["ts"])
        cur = conn.cursor()
        for _, r in df.iterrows():
            cur.execute(
                """INSERT INTO nse_ohlcv(symbol,ts,open,high,low,close,volume)
                   VALUES(%s,%s,%s,%s,%s,%s,%s)
                   ON CONFLICT (symbol,ts) DO UPDATE SET
                     open=EXCLUDED.open,high=EXCLUDED.high,low=EXCLUDED.low,
                     close=EXCLUDED.close,volume=EXCLUDED.volume""",
                (r["symbol"], r["ts"], float(r["open"]), float(r["high"]), float(r["low"]),
                 float(r["close"]), int(r["volume"])),
            )
        conn.commit()
        cur.close()
    con.close()


def pd_to_ts(s):
    import pandas as pd
    ts = pd.to_datetime(s, errors="coerce", utc=True)
    ts = ts.dt.tz_convert("Asia/Kolkata")
    return ts


def run_once():
    do_sync()
    conn = get_conn()
    cur = conn.cursor()
    for p in CACHE.rglob("*"):
        if p.suffix.lower() in (".csv", ".parquet", ".duckdb"):
            checksum = md5_file(p)
            cur.execute("SELECT checksum FROM sync_state WHERE file_id=%s", (str(p),))
            row = cur.fetchone()
            if row and row[0] == checksum:
                continue
            process_file(conn, p)
            cur.execute(
                """INSERT INTO sync_state(file_id,file_name,checksum,last_synced_at)
                   VALUES(%s,%s,%s,NOW())
                   ON CONFLICT (file_id) DO UPDATE SET checksum=EXCLUDED.checksum,last_synced_at=NOW()""",
                (str(p), p.name, checksum),
            )
            conn.commit()
    cur.close()
    conn.close()


def watch():
    import schedule
    def job():
        now = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30)))
        if 9 <= now.hour < 16:
            run_once()
    for t in ["09:26", "09:41", "09:56"]:
        pass
    schedule.every(15).minutes.do(job)
    while True:
        schedule.run_pending()
        time.sleep(30)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--watch", action="store_true")
    args = ap.parse_args()
    if args.watch:
        watch()
    else:
        run_once()
