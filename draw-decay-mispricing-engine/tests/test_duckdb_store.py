"""DuckDB materialization of backtest output (DESIGN.md S6-S7)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

pytest.importorskip("duckdb", reason="duckdb not installed ([analysis] extra)")

from ddme.backtest.engine import run_backtest
from ddme.storage import duckdb_store
from ddme.synthetic import generate_dataset


def _results(n=6):
    d = Path(tempfile.mkdtemp())
    outcomes = generate_dataset(d, n_matches=n, seed=11)
    return [run_backtest(d / f"{eid}.ndjson", cadence_s=10.0) for eid in sorted(outcomes)]


def test_materialize_and_query_residual_surface():
    con = duckdb_store.materialize(_results())
    n_rows = con.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]
    assert n_rows > 0

    n_settle = con.execute("SELECT COUNT(*) FROM settlements").fetchone()[0]
    assert n_settle == 6

    surface = duckdb_store.residual_summary(con)
    assert len(surface) > 0
    cells = {row[0] for row in surface}  # score_state values
    assert "TIED" in cells


def test_snapshot_columns_roundtrip():
    con = duckdb_store.materialize(_results(2))
    row = con.execute(
        "SELECT event_id, contract, model_p, residual, data_quality "
        "FROM snapshots LIMIT 1"
    ).fetchone()
    assert row[1] == "DRAW"
    assert row[2] is not None and row[3] is not None
