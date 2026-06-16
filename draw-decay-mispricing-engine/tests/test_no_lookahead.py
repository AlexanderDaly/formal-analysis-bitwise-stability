"""No-lookahead invariants (DESIGN.md S8)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from ddme.eventlog.replay import replay
from ddme.eventlog.writer import EventLogWriter
from ddme.synthetic import generate_match


def test_replay_is_monotonic_in_local_ts():
    d = Path(tempfile.mkdtemp())
    generate_match(d / "m.ndjson", "m", seed=5)
    last = float("-inf")
    for e in replay(d / "m.ndjson"):
        assert e.local_ts >= last
        last = e.local_ts


def test_replay_rejects_out_of_order_log():
    d = Path(tempfile.mkdtemp())
    p = d / "bad.ndjson"
    w = EventLogWriter(p)
    # write manually out of order by bypassing seq timestamps
    w._fh.write('{"seq":0,"local_ts":10.0,"exch_ts":null,"type":"book","payload":{}}\n')
    w._fh.write('{"seq":1,"local_ts":5.0,"exch_ts":null,"type":"book","payload":{}}\n')
    w.close()
    with pytest.raises(ValueError):
        list(replay(p))


def test_settlement_is_last_event():
    d = Path(tempfile.mkdtemp())
    generate_match(d / "m.ndjson", "m", seed=7)
    events = list(replay(d / "m.ndjson"))
    assert events[-1].type == "settlement"
    assert events[-1].payload["outcome"] in {"HOME", "DRAW", "AWAY"}
