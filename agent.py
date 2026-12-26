import os, json, argparse
from dotenv import load_dotenv
load_dotenv()
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from quant_tools import get_technical_regime, find_repeating_patterns, analyze_stock_behavior, forecast_price_range
import psycopg2

DATABASE_URL = os.getenv("DATABASE_URL")
MODEL = os.getenv("OLLAMA_MODEL", "nse-custom-llm")

SYSTEM = """You are an NSE market analyst. You MUST call the provided tools for all numerical analysis.
Never compute indicators yourself. After gathering tool outputs, produce a structured report:
- Actionable Signal: BUY/SELL/HOLD with upward vs downward probability %.
- Detected Pattern & Historical Precedent.
- Stock-Specific Behavior Profile.
- Risk & Invalidations: ATR stop-loss level and 5-10 min feed delay check.
"""

tools = [get_technical_regime, find_repeating_patterns, analyze_stock_behavior, forecast_price_range]

def run(symbol, interval="15m"):
    llm = ChatOllama(model=MODEL, temperature=0.2).bind_tools(tools)
    msgs = [SystemMessage(content=SYSTEM), HumanMessage(content=f"Analyze {symbol} on {interval}. Use tools then report.")]
    # tool-calling loop
    from langchain_core.messages import ToolMessage
    while True:
        resp = llm.invoke(msgs)
        msgs.append(resp)
        if not getattr(resp, "tool_calls", None):
            break
        for tc in resp.tool_calls:
            fn = {t.name: t for t in tools}[tc["name"]]
            out = fn.invoke(tc["args"])
            msgs.append(ToolMessage(content=str(out), tool_call_id=tc["id"]))
    report = resp.content
    # log
    try:
        conn = psycopg2.connect(DATABASE_URL)
        cur = conn.cursor()
        cur.execute(
            """INSERT INTO agent_insights(symbol,timeframe,signal_ts,signal_action,technical_json,patterns_json,behavior_json,forecast_json,llm_report)
               VALUES(%s,%s,NOW(),%s,%s::jsonb,%s::jsonb,%s::jsonb,%s::jsonb,%s)""",
            (symbol, interval, "HOLD", "{}", "{}", "{}", "{}", report),
        )
        conn.commit(); cur.close(); conn.close()
    except Exception as e:
        print("log error", e)
    return report

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("symbol")
    ap.add_argument("--interval", default="15m")
    args = ap.parse_args()
    print(run(args.symbol, args.interval))
