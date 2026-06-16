"""Fill model (DESIGN.md S8: no mid-fills).

v1 models marketable (taker) orders against the recorded top-of-book AFTER the
configured latency. You do not get filled at mid; buys lift the ask, sells hit
the bid, both with a slippage buffer, and fills are capped by displayed size
(partial fills are real and count against fill rate).

Resting/maker fills (only when a later trade crosses your price) are a v2 upgrade;
modelling them optimistically would flatter the backtest, so v1 stays pessimistic.
"""

from __future__ import annotations

from dataclasses import dataclass

from ddme.models import MarketQuote
from ddme.signal.config import CostConfig


@dataclass
class Fill:
    filled_qty: float
    price: float  # average fill price incl. slippage


def simulate_taker_fill(
    side: str,           # "BUY" | "SELL"
    desired_qty: float,
    quote: MarketQuote,
    cfg: CostConfig,
) -> Fill:
    """Fill a marketable order against top-of-book with slippage and size cap."""
    if desired_qty <= 0:
        return Fill(0.0, 0.0)

    if side == "BUY":
        avail = quote.ask_size
        px = quote.ask + cfg.slippage_buffer
    elif side == "SELL":
        avail = quote.bid_size
        px = quote.bid - cfg.slippage_buffer
    else:
        raise ValueError(f"unknown side {side}")

    filled = min(desired_qty, max(0.0, avail))
    px = min(1.0, max(0.0, px))  # clamp to valid contract price
    return Fill(filled_qty=filled, price=px)
