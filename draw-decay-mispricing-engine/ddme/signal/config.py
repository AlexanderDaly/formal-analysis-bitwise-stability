"""Configuration for the decision layer (signals, sizing, exits, costs)."""

from __future__ import annotations

from pydantic import BaseModel


class CostConfig(BaseModel):
    """Cost/slippage assumptions (DESIGN.md S3.6, S8)."""

    fee_rate: float = 0.07          # Kalshi-style: fee ~ rate * price * (1-price) * qty
    slippage_buffer: float = 0.01   # price units added to required edge
    latency_ms: float = 400.0       # decision-to-order latency for fills


class SignalConfig(BaseModel):
    """Signal thresholds and the no-trade zone (DESIGN.md S9)."""

    required_edge: float = 0.03     # net edge needed at executable price
    max_spread: float = 0.06        # no-trade if wider
    min_depth: float = 50.0         # contracts of displayed depth required
    z_enter: float = 0.0            # residual z-score gate (0 = off in v1)

    # target entry window (minutes) -- the pre-HT cell is primary
    enter_min_minute: float = 25.0
    enter_max_minute: float = 44.0

    # embargo around discrete events (s)
    embargo_s: float = 30.0


class ExitConfig(BaseModel):
    """Exit logic (DESIGN.md S11)."""

    take_profit: float = 0.04       # mid above entry to scale out
    tp_clip: float = 0.34           # fraction taken at first target
    exit_edge: float = 0.0          # exit if model_p - mid falls to/below this
    restart_min: float = 45.0       # start of 2H restart high-vol window
    restart_max: float = 50.0


class SizingConfig(BaseModel):
    """Position sizing caps (DESIGN.md S10)."""

    bankroll: float = 10_000.0
    f_fixed: float = 0.01           # fixed-fractional stake
    kelly_fraction: float = 0.2     # fraction of full Kelly (full Kelly banned)
    max_per_match: float = 0.03     # fraction of bankroll across one event
    max_per_cell: float = 0.05      # fraction across one conditioning cell
    liquidity_fraction: float = 0.15  # max share of displayed depth
    min_clip: float = 5.0           # don't trade dust (contracts)


class Config(BaseModel):
    cost: CostConfig = CostConfig()
    signal: SignalConfig = SignalConfig()
    exit: ExitConfig = ExitConfig()
    sizing: SizingConfig = SizingConfig()
