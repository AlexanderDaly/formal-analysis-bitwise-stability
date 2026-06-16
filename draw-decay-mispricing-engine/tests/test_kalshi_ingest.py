"""Capture session + auth signing, no network (DESIGN.md S6)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from ddme.eventlog.replay import replay
from ddme.eventlog.writer import EventLogWriter
from ddme.ingest.capture import CaptureSession
from ddme.ingest.game_state import ManualGameState

# auth needs the cryptography backend; skip cleanly if it isn't usable
rsa = pytest.importorskip(
    "cryptography.hazmat.primitives.asymmetric.rsa",
    reason="cryptography backend unavailable",
)


def _signer_mod():
    from ddme.ingest.kalshi_auth import KalshiSigner, verify_signature

    return KalshiSigner, verify_signature


# ---- auth signing ----
def test_sign_and_verify_roundtrip():
    KalshiSigner, verify_signature = _signer_mod()
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    signer = KalshiSigner(key_id="kid-123", private_key=key)
    headers = signer.headers("GET", "/trade-api/v2/markets", ts_ms=1700000000000)
    assert headers["KALSHI-ACCESS-KEY"] == "kid-123"
    assert headers["KALSHI-ACCESS-TIMESTAMP"] == "1700000000000"
    message = "1700000000000" + "GET" + "/trade-api/v2/markets"
    assert verify_signature(key.public_key(), message, headers["KALSHI-ACCESS-SIGNATURE"])


def test_signature_changes_with_path():
    KalshiSigner, _ = _signer_mod()
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    signer = KalshiSigner(key_id="k", private_key=key)
    a = signer.headers("GET", "/a", ts_ms=1)["KALSHI-ACCESS-SIGNATURE"]
    b = signer.headers("GET", "/b", ts_ms=1)["KALSHI-ACCESS-SIGNATURE"]
    assert a != b


# ---- capture session produces a replayable, backtest-compatible log ----
def _book_msg(kind, ticker, **kw):
    return {"type": kind, "msg": {"market_ticker": ticker, **kw}}


def test_capture_session_emits_normalized_events():
    d = Path(tempfile.mkdtemp())
    out = d / "cap.ndjson"
    writer = EventLogWriter(out)
    gs = ManualGameState(minute=30.0, score_home=0, score_away=0)
    session = CaptureSession(
        writer=writer,
        contract_by_ticker={"T_DRAW": "DRAW"},
        game_state=gs,
        game_state_cadence_s=0.0,
    )

    session.maybe_emit_game_state(ts=1.0, force=True)
    session.handle_message(
        _book_msg("orderbook_snapshot", "T_DRAW",
                  yes=[[40, 100]], no=[[58, 80]]), ts=2.0)
    gs.goal(home=True)  # 1-0
    session.maybe_emit_game_state(ts=3.0)
    session.handle_message(
        _book_msg("orderbook_delta", "T_DRAW", side="yes", price=41, delta=20), ts=4.0)
    session.settle("HOME", ts=5.0)
    writer.close()

    events = list(replay(out))
    types = [e.type for e in events]
    assert "book" in types and "game_state" in types
    assert events[-1].type == "settlement" and events[-1].payload["outcome"] == "HOME"

    books = [e for e in events if e.type == "book"]
    assert abs(books[0].payload["bid"] - 0.40) < 1e-9
    assert abs(books[0].payload["ask"] - 0.42) < 1e-9

    # the game_state after the goal must carry discrete_event = True
    gss = [e for e in events if e.type == "game_state"]
    assert gss[-1].payload["discrete_event"] is True
    assert gss[-1].payload["score_home"] == 1


def test_captured_log_runs_through_backtest():
    # parity: a captured log must replay through the unchanged backtest engine
    from ddme.backtest.engine import run_backtest

    d = Path(tempfile.mkdtemp())
    out = d / "match_x.ndjson"
    writer = EventLogWriter(out)
    gs = ManualGameState(minute=30.0)
    session = CaptureSession(writer, {"T_DRAW": "DRAW"}, gs, game_state_cadence_s=0.0)
    for i in range(5):
        session.maybe_emit_game_state(ts=float(i), force=True)
        session.handle_message(
            _book_msg("orderbook_snapshot", "T_DRAW", yes=[[40, 500]], no=[[58, 500]]),
            ts=float(i))
    session.settle("DRAW", ts=10.0)
    writer.close()

    res = run_backtest(out, cadence_s=0.0)
    assert res.outcome == "DRAW"
    assert len(res.snapshots) > 0
