"""Signal/sizing/exit engine tests (DESIGN.md S9-S11)."""

from __future__ import annotations

from ddme.models import Period, Snapshot
from ddme.signal.config import Config
from ddme.signal.engine import Action, Exposure, Position, evaluate
from ddme.signal.sizing import position_size
from ddme.signal.config import SizingConfig


def _snap(**kw):
    base = dict(
        event_id="e", contract="DRAW", snapshot_ts=0.0, match_minute=35.0,
        period=Period.FIRST_HALF, is_halftime=False, is_active_play=True,
        score_home=0, score_away=0, score_state="TIED",
        best_bid=0.40, best_ask=0.42, bid_size=500, ask_size=500,
        mid=0.41, spread=0.02, model_p=0.50, residual=0.09,
        event_adjacent=False, data_quality="OK",
    )
    base.update(kw)
    return Snapshot(**base)


def test_buy_fires_on_clean_edge_in_window():
    sig = evaluate(_snap(), Position(), Exposure(), Config())
    assert sig.action == Action.BUY
    assert sig.contracts > 0


def test_no_trade_when_spread_too_wide():
    s = _snap(best_bid=0.30, best_ask=0.50, spread=0.20, data_quality="WIDE_SPREAD")
    sig = evaluate(s, Position(), Exposure(), Config())
    assert sig.action == Action.HOLD


def test_no_trade_outside_window():
    sig = evaluate(_snap(match_minute=10.0), Position(), Exposure(), Config())
    assert sig.action == Action.HOLD


def test_no_trade_when_edge_inside_band():
    sig = evaluate(_snap(model_p=0.42, residual=0.01), Position(), Exposure(), Config())
    assert sig.action == Action.HOLD


def test_exit_sells_into_halftime():
    pos = Position(contracts=100, entry_px=0.41, cell="TIED|1H")
    s = _snap(is_halftime=True, period=Period.HALFTIME, is_active_play=False)
    sig = evaluate(s, pos, Exposure(), Config())
    assert sig.action == Action.SELL
    assert sig.reason == "ht_reprice"


def test_restart_vol_does_not_fire_in_first_half_stoppage():
    # minute overlaps the restart band but it's still 1H stoppage -> must NOT sell
    pos = Position(contracts=100, entry_px=0.41, cell="TIED|1H")
    s = _snap(match_minute=46.0, period=Period.FIRST_HALF)
    sig = evaluate(s, pos, Exposure(), Config())
    assert not (sig.action == Action.SELL and sig.reason == "restart_vol")


def test_restart_vol_fires_in_second_half():
    pos = Position(contracts=100, entry_px=0.41, cell="TIED|2H")
    s = _snap(match_minute=46.0, period=Period.SECOND_HALF)
    sig = evaluate(s, pos, Exposure(), Config())
    assert sig.action == Action.SELL and sig.reason == "restart_vol"


def test_exit_on_state_break():
    pos = Position(contracts=100, entry_px=0.41)
    s = _snap(score_home=1, score_away=0, score_state="HOME_LEAD_1")
    sig = evaluate(s, pos, Exposure(), Config())
    assert sig.action == Action.SELL
    assert sig.reason == "state_broke"


def test_sizing_takes_min_of_caps():
    cfg = SizingConfig(bankroll=10_000, f_fixed=0.01, liquidity_fraction=0.15)
    # tiny depth -> liquidity binds
    d = position_size(0.5, 0.4, displayed_depth=10, match_exposure_used=0,
                      cell_exposure_used=0, cfg=cfg)
    assert d.binding in {"liquidity", "below_min_clip(liquidity)"}
