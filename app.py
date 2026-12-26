import os, subprocess, psycopg2, pandas as pd, streamlit as st
from dotenv import load_dotenv
load_dotenv()
from agent import run

st.set_page_config(page_title="NSE Agent", layout="wide")
tab1, tab2 = st.tabs(["Interactive NSE Analyst", "Watchlist & Pipeline Monitor"])

with tab1:
    sym = st.text_input("Symbol", "RELIANCE.NS")
    iv = st.selectbox("Interval", ["15m", "1h", "1d"])
    q = st.text_input("Question", "Analyze current setup")
    if st.button("Ask"):
        st.write(run(sym, iv))

with tab2:
    st.subheader("Sync status")
    try:
        conn = psycopg2.connect(os.getenv("DATABASE_URL"))
        df = pd.read_sql("SELECT * FROM sync_state ORDER BY last_synced_at DESC LIMIT 20", conn)
        st.dataframe(df)
        ins = pd.read_sql("SELECT symbol,signal_action,created_at FROM agent_insights ORDER BY created_at DESC LIMIT 20", conn)
        st.dataframe(ins)
        conn.close()
    except Exception as e:
        st.error(str(e))
    if st.button("Sync + Scan"):
        subprocess.run(["python", "gdrive_sync.py", "--once"])
        for s in os.getenv("WATCHLIST_SYMBOLS", "").split(","):
            if s.strip():
                run(s.strip(), "15m")
        st.success("done")
        st.rerun()
