CREATE TABLE IF NOT EXISTS nse_ohlcv (
    symbol VARCHAR(30) NOT NULL,
    ts TIMESTAMPTZ NOT NULL,
    open DOUBLE PRECISION,
    high DOUBLE PRECISION,
    low DOUBLE PRECISION,
    close DOUBLE PRECISION,
    volume BIGINT,
    PRIMARY KEY (symbol, ts)
);

CREATE TABLE IF NOT EXISTS sync_state (
    file_id VARCHAR(128) PRIMARY KEY,
    file_name TEXT,
    checksum TEXT,
    last_synced_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS agent_insights (
    id SERIAL PRIMARY KEY,
    symbol VARCHAR(30),
    timeframe VARCHAR(20),
    signal_ts TIMESTAMPTZ,
    signal_action VARCHAR(10),
    technical_json JSONB,
    patterns_json JSONB,
    behavior_json JSONB,
    forecast_json JSONB,
    llm_report TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
