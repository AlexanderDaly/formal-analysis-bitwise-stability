"""Cost model (DESIGN.md S8: costs always on).

Kalshi-style trading fee approximated as fee = rate * price * (1 - price) * qty.
The p*(1-p) shape makes mid-priced contracts the most expensive to trade, which
matters because the DRAW often trades near 0.3-0.6 in the target window.
"""

from __future__ import annotations

from ddme.signal.config import CostConfig


def trade_fee(price: float, qty: float, cfg: CostConfig) -> float:
    """Fee in dollars for filling `qty` contracts at `price`."""
    return cfg.fee_rate * price * (1.0 - price) * qty
