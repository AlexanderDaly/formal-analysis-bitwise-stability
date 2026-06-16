-- DDME snapshot + supporting schema (DESIGN.md S7).
-- DuckDB/SQLite compatible subset. The event log (ndjson/parquet) is the source
-- of truth; these tables are materialized from it for analytics.

CREATE TABLE IF NOT EXISTS snapshots (
  event_id           TEXT    NOT NULL,
  contract           TEXT    NOT NULL CHECK (contract IN ('HOME','DRAW','AWAY')),
  snapshot_ts        DOUBLE  NOT NULL,      -- local receive time (epoch s)
  exch_ts            DOUBLE,
  match_minute       DOUBLE,
  period             TEXT    CHECK (period IN ('PRE','1H','HT','2H','FT')),
  is_halftime        INTEGER,
  is_active_play     INTEGER,
  score_home         INTEGER,
  score_away         INTEGER,
  score_state        TEXT,
  best_bid           DOUBLE, best_ask DOUBLE,
  bid_size           DOUBLE, ask_size DOUBLE,
  mid                DOUBLE, spread   DOUBLE,
  model_p            DOUBLE,
  residual           DOUBLE,
  model_version      TEXT,
  event_adjacent     INTEGER,
  data_quality       TEXT,
  -- prevent duplicate materialization of the same row on replay/re-run
  UNIQUE (event_id, contract, snapshot_ts)
);
CREATE INDEX IF NOT EXISTS idx_snap_event_ts ON snapshots(event_id, snapshot_ts);
CREATE INDEX IF NOT EXISTS idx_snap_cell ON snapshots(score_state, period, contract);

CREATE TABLE IF NOT EXISTS settlements (
  event_id  TEXT PRIMARY KEY,
  outcome   TEXT NOT NULL CHECK (outcome IN ('HOME','DRAW','AWAY'))
);

CREATE TABLE IF NOT EXISTS paper_fills (
  event_id    TEXT,
  contract    TEXT CHECK (contract IN ('HOME','DRAW','AWAY')),
  ts          DOUBLE,
  side        TEXT CHECK (side IN ('BUY','SELL')),
  price       DOUBLE,
  qty         DOUBLE,
  fee         DOUBLE,
  reason      TEXT
);
