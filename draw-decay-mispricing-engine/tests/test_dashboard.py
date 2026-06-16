"""Operator console rendering + risk flags (DESIGN.md S16e)."""

from __future__ import annotations

from ddme.dashboard.render import compute_risk, render_operator_view
from ddme.models import Period, Snapshot
from ddme.signal.config import Config
from ddme.signal.engine import Action, Position, Signal


def _snap(**kw):
    base = dict(
        event_id="civ_ecu", contract="DRAW", snapshot_ts=0.0, match_minute=42.0,
        period=Period.FIRST_HALF, is_halftime=False, is_active_play=True,
        score_home=0, score_away=0, score_state="TIED",
        best_bid=0.40, best_ask=0.43, bid_size=300, ask_size=300,
        mid=0.415, spread=0.03, model_p=0.46, residual=0.045,
        event_adjacent=False, data_quality="OK",
    )
    base.update(kw)
    return Snapshot(**base)


def test_render_contains_key_fields():
    snap = _snap()
    sig = Signal(Action.BUY, "draw_decay", contracts=100, net_edge=0.04)
    out = render_operator_view(snap, sig, Position(), compute_risk(snap, Position(), Config()),
                               p_home=0.30, p_away=0.24, calib_ok=True)
    assert "civ_ecu" in out
    assert "DRAW" in out and "residual" in out
    assert "BUY" in out
    assert "PAPER" in out


def test_risk_flags_wide_spread_and_thin_depth():
    snap = _snap(best_ask=0.60, spread=0.20, ask_size=10, data_quality="WIDE_SPREAD")
    risk = compute_risk(snap, Position(), Config())
    assert any("WIDE_SPREAD" in f for f in risk.flags)
    assert any("THIN_DEPTH" in f for f in risk.flags)
    assert any("DATA_QUALITY" in f for f in risk.flags)


def test_risk_flags_off_thesis_position():
    snap = _snap(score_home=1, score_away=0, score_state="HOME_LEAD_1")
    pos = Position(contracts=100, entry_px=0.41)
    risk = compute_risk(snap, pos, Config())
    assert "POSITION_OFF_THESIS" in risk.flags


def test_uncalibrated_warning_shown():
    snap = _snap()
    out = render_operator_view(snap, Signal(Action.HOLD, "inside_band"), Position(),
                               compute_risk(snap, Position(), Config()), calib_ok=False)
    assert "UNCALIBRATED" in out
