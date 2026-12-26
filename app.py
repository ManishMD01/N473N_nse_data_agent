import os, streamlit as st
from dotenv import load_dotenv
load_dotenv()
import psycopg2, pandas as pd
from agent import run as run_agent

st.title("NSE Market Agent")
tab1, tab2 = st.tabs(["Interactive Analyst", "Watchlist & Pipeline"])

with tab1:
    sym = st.text_input("Symbol", "RELIANCE")
    iv = st.selectbox("Interval", ["15m", "1h", "1d"])
    q = st.text_input("Question", f"Analyze {sym}")
    if st.button("Ask"):
        st.write(run_agent(sym, iv))

with tab2:
    st.subheader("Sync status")
    try:
        conn = psycopg2.connect(os.getenv("DATABASE_URL"))
        df = pd.read_sql("SELECT * FROM sync_state ORDER BY last_synced_at DESC LIMIT 20", conn)
        st.dataframe(df)
        ins = pd.read_sql("SELECT * FROM agent_insights ORDER BY created_at DESC LIMIT 20", conn)
        st.dataframe(ins)
        conn.close()
    except Exception as e:
        st.error(str(e))
    if st.button("Sync + Scan"):
        import subprocess
        subprocess.run(["python", "gdrive_sync.py", "--once"])
        st.success("sync triggered")
