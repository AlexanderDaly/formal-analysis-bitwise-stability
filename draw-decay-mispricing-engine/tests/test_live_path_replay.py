"""Live-path verification: realistic Kalshi messages end-to-end (DESIGN.md S6).

No network. Uses recorded-shape WS messages to exercise:
  1. the WS transport's JSON parsing via a fake async connection;
  2. CaptureSession -> event log -> backtest engine (the full live path),
     proving a real capture would replay through the unchanged research loop.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path

from ddme.backtest.engine import run_backtest
from ddme.eventlog.replay import replay
from ddme.eventlog.writer import EventLogWriter
from ddme.ingest.capture import CaptureSession
from ddme.ingest.game_state import ManualGameState

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "samples" / "kalshi_ws_sample.json"
DRAW_TICKER = "KXSOCCER-CIV-ECU-TIE"


# ---------- 1. WS transport parsing (fake connection, no socket) ----------
class _FakeConn:
    def __init__(self, raw_messages):
        self._raw = list(raw_messages)

    def __aiter__(self):
        self._it = iter(self._raw)
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration:
            raise StopAsyncIteration

    async def close(self):
        pass


def test_ws_stream_parses_and_skips_bad_json():
    from ddme.ingest.kalshi_ws import KalshiWebSocket

    raws = [json.dumps({"type": "ping"}), "{not json", json.dumps({"type": "trade"})]
    ws = KalshiWebSocket(signer=object(), market_tickers=[DRAW_TICKER])
    ws._conn = _FakeConn(raws)

    async def collect():
        return [m async for m in ws.stream()]

    msgs = asyncio.run(collect())
    assert [m["type"] for m in msgs] == ["ping", "trade"]  # bad json dropped


# ---------- 2. full live path: messages -> capture -> backtest ----------
def test_recorded_messages_through_capture_and_backtest():
    messages = json.loads(SAMPLE.read_text())
    d = Path(tempfile.mkdtemp())
    out = d / "match_civ_ecu.ndjson"
    writer = EventLogWriter(out)
    gs = ManualGameState(minute=30.0, score_home=0, score_away=0)  # tied, pre-HT
    session = CaptureSession(
        writer=writer,
        contract_by_ticker={DRAW_TICKER: "DRAW"},
        game_state=gs,
        game_state_cadence_s=0.0,
    )

    ts = 0.0
    for m in messages:
        session.maybe_emit_game_state(ts, force=True)
        session.handle_message(m, ts)
        ts += 1.0
    # operator marks halftime, then full time -> settlement
    gs.set_period("HT")
    session.maybe_emit_game_state(ts, force=True)
    ts += 1.0
    session.settle("DRAW", ts)
    writer.close()

    events = list(replay(out))
    types = {e.type for e in events}
    assert {"book", "game_state", "trade", "settlement"} <= types

    # the first DRAW book: YES bid 38c, YES ask = 100 - best NO bid (58) = 42c
    first_book = next(e for e in events if e.type == "book")
    assert abs(first_book.payload["bid"] - 0.38) < 1e-9
    assert abs(first_book.payload["ask"] - 0.42) < 1e-9

    # after the NO 58c level is removed, best NO bid becomes 57c -> ask 43c
    later_books = [e for e in events if e.type == "book"]
    assert any(abs(b.payload["ask"] - 0.43) < 1e-9 for b in later_books)

    # the captured log replays through the unchanged backtest engine
    res = run_backtest(out, cadence_s=0.0)
    assert res.outcome == "DRAW"
    assert len(res.snapshots) > 0
    assert all(s.contract == "DRAW" for s in res.snapshots)
