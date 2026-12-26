import os
from dotenv import load_dotenv
load_dotenv()
from langchain_ollama import ChatOllama
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate
from quant_tools import get_technical_regime, find_repeating_patterns, forecast_price_range
import psycopg2, json, datetime

MODEL = os.getenv("OLLAMA_MODEL", "nse-custom-llm")
try:
    llm = ChatOllama(model=MODEL)
except Exception:
    llm = ChatOllama(model="qwen2.5:7b")

tools = [get_technical_regime, find_repeating_patterns, forecast_price_range]
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an NSE market analyst. Use tools for all numbers. Produce structured insight report."),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])
agent = create_tool_calling_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

def run(symbol, interval):
    out = executor.invoke({"input": f"Analyze {symbol} on {interval} timeframe."})
    report = out["output"]
    # log
    try:
        conn = psycopg2.connect(os.getenv("DATABASE_URL"))
        with conn.cursor() as cur:
            cur.execute("""INSERT INTO agent_insights (symbol,timeframe,signal_ts,technical_json,patterns_json,forecast_json,llm_report)
                           VALUES (%s,%s,NOW(),%s,%s,%s,%s)""",
                        (symbol, interval, json.dumps({}), json.dumps({}), json.dumps({}), report))
        conn.commit(); conn.close()
    except Exception as e:
        print("log err", e)
    return report

if __name__ == "__main__":
    import sys
    print(run(sys.argv[1], sys.argv[2] if len(sys.argv)>2 else "15m"))
