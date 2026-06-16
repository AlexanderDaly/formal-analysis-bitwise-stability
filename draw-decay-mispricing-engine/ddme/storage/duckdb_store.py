"""DuckDB materialization of snapshots / settlements / fills (DESIGN.md S6-S7).

The event log stays the source of truth; this materializes derived tables for
analytics (residual surfaces, calibration, PnL queries) via SQL. `duckdb` is
imported lazily so the package imports without it; install with `.[analysis]`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

from ddme.models import Snapshot

_SCHEMA = Path(__file__).with_name("schema.sql")


def open_db(path: str | Path = ":memory:"):
    import duckdb  # lazy

    con = duckdb.connect(str(path))
    con.execute(_SCHEMA.read_text())
    return con


def insert_snapshots(con, snaps: Sequence[Snapshot]) -> int:
    if not snaps:
        return 0
    rows = [
        (
            s.event_id, s.contract, s.snapshot_ts, s.exch_ts, s.match_minute,
            s.period.value, int(s.is_halftime), int(s.is_active_play),
            s.score_home, s.score_away, s.score_state,
            s.best_bid, s.best_ask, s.bid_size, s.ask_size, s.mid, s.spread,
            s.model_p, s.residual, s.model_version,
            int(s.event_adjacent), s.data_quality,
        )
        for s in snaps
    ]
    con.executemany(
        "INSERT INTO snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        rows,
    )
    return len(rows)


def insert_settlement(con, event_id: str, outcome: str) -> None:
    con.execute(
        "INSERT OR REPLACE INTO settlements VALUES (?, ?)", [event_id, outcome]
    )


def insert_fills(con, event_id: str, fills: Iterable) -> int:
    rows = [
        (event_id, "DRAW", f.ts, f.side, f.price, f.qty, f.fee, f.reason)
        for f in fills
    ]
    if not rows:
        return 0
    con.executemany(
        "INSERT INTO paper_fills VALUES (?,?,?,?,?,?,?,?)", rows
    )
    return len(rows)


def materialize(results: Iterable, db_path: str | Path = ":memory:"):
    """Write a collection of BacktestResult objects into a DuckDB database."""
    con = open_db(db_path)
    for r in results:
        insert_snapshots(con, r.snapshots)
        if r.outcome:
            insert_settlement(con, r.event_id, r.outcome)
        insert_fills(con, r.event_id, r.fills)
    return con


def residual_summary(con, clean_only: bool = True):
    """Mean residual by (score_state, period) cell with counts -- the S13 surface."""
    where = "WHERE event_adjacent = 0 AND data_quality = 'OK'" if clean_only else ""
    return con.execute(
        f"""
        SELECT score_state, period,
               COUNT(*) AS n,
               AVG(residual) AS mean_residual,
               STDDEV_SAMP(residual) AS std_residual
        FROM snapshots {where}
        GROUP BY score_state, period
        ORDER BY score_state, period
        """
    ).fetchall()
