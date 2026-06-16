"""Position sizing: min across all caps (DESIGN.md S10).

Returns a target size in CONTRACTS. Never exceeds any cap; the binding constraint
is reported so an operator can see why size was limited.
"""

from __future__ import annotations

from dataclasses import dataclass

from ddme.signal.config import SizingConfig


@dataclass
class SizeDecision:
    contracts: float
    binding: str  # which cap bound the size


def _kelly_fraction(p: float, price: float) -> float:
    """Kelly fraction for a binary contract bought at `price`, true prob `p`.

    Payoff: stake `price` to win `1 - price` (net) if it settles 1, lose `price`
    otherwise. Kelly f* = edge / odds = (p - price) / (1 - price). Clipped at 0.
    """
    if price <= 0 or price >= 1:
        return 0.0
    f = (p - price) / (1.0 - price)
    return max(0.0, f)


def position_size(
    model_p: float,
    price: float,
    displayed_depth: float,
    match_exposure_used: float,
    cell_exposure_used: float,
    cfg: SizingConfig,
) -> SizeDecision:
    """Compute target contracts as the min of all sizing caps.

    Exposure caps are expressed in $ (price*contracts notional at risk). We
    convert the binding $ cap back to contracts at `price`.
    """
    if price <= 0:
        return SizeDecision(0.0, "invalid_price")

    bankroll = cfg.bankroll

    # 1. fixed fractional ($ stake -> contracts)
    fixed_dollars = cfg.f_fixed * bankroll

    # 2. fractional Kelly ($ stake)
    kelly_dollars = cfg.kelly_fraction * _kelly_fraction(model_p, price) * bankroll

    # 3/4. remaining per-match / per-cell budgets ($)
    match_budget = max(0.0, cfg.max_per_match * bankroll - match_exposure_used)
    cell_budget = max(0.0, cfg.max_per_cell * bankroll - cell_exposure_used)

    # take the min $ across fixed, kelly, match, cell -> contracts at `price`
    dollar_caps = {
        "fixed_fractional": fixed_dollars,
        "fractional_kelly": kelly_dollars,
        "per_match": match_budget,
        "per_cell": cell_budget,
    }
    binding_name, binding_dollars = min(dollar_caps.items(), key=lambda kv: kv[1])
    contracts = binding_dollars / price

    # 5. liquidity cap (in contracts directly)
    liq_contracts = cfg.liquidity_fraction * displayed_depth
    if liq_contracts < contracts:
        contracts, binding_name = liq_contracts, "liquidity"

    if contracts < cfg.min_clip:
        return SizeDecision(0.0, f"below_min_clip({binding_name})")

    return SizeDecision(contracts, binding_name)
