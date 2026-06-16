"""Fill + cost model tests (DESIGN.md S8)."""

from __future__ import annotations

from ddme.backtest.cost_model import trade_fee
from ddme.backtest.fill_model import simulate_taker_fill
from ddme.models import MarketQuote
from ddme.signal.config import CostConfig


def _q(bid=0.40, ask=0.44, bsz=100, asz=100):
    return MarketQuote(contract="DRAW", bid=bid, ask=ask, bid_size=bsz, ask_size=asz)


def test_buy_lifts_ask_with_slippage():
    cfg = CostConfig(slippage_buffer=0.01)
    f = simulate_taker_fill("BUY", 50, _q(), cfg)
    assert f.filled_qty == 50
    assert abs(f.price - 0.45) < 1e-9  # ask 0.44 + 0.01 slippage


def test_sell_hits_bid_with_slippage():
    cfg = CostConfig(slippage_buffer=0.01)
    f = simulate_taker_fill("SELL", 50, _q(), cfg)
    assert abs(f.price - 0.39) < 1e-9  # bid 0.40 - 0.01


def test_partial_fill_capped_by_size():
    cfg = CostConfig()
    f = simulate_taker_fill("BUY", 500, _q(asz=120), cfg)
    assert f.filled_qty == 120  # cannot fill more than displayed depth


def test_no_fill_on_zero_qty():
    assert simulate_taker_fill("BUY", 0, _q(), CostConfig()).filled_qty == 0


def test_fee_is_zero_at_extremes_and_max_at_mid():
    cfg = CostConfig(fee_rate=0.07)
    assert trade_fee(0.5, 100, cfg) > trade_fee(0.1, 100, cfg)
    assert abs(trade_fee(0.0, 100, cfg)) < 1e-12
