"""Signal engine (DESIGN.md S9, pseudocode 16c).

Pure decision function shared by backtest and live. Produces a recommendation
(never auto-executes in v1). Exits are evaluated before entries: risk before
opportunity. All thresholds are in net-of-cost price units.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from ddme.models import Snapshot
from ddme.signal.config import Config
from ddme.signal.exits import evaluate_exit
from ddme.signal.sizing import SizeDecision, position_size


class Action(str, Enum):
    HOLD = "HOLD"
    BUY = "BUY"
    SELL = "SELL"


@dataclass
class Position:
    contracts: float = 0.0
    entry_px: float = 0.0
    cell: str = ""

    @property
    def is_long(self) -> bool:
        return self.contracts > 1e-9


@dataclass
class Signal:
    action: Action
    reason: str
    contracts: float = 0.0
    net_edge: float = 0.0
    scale: float = 0.0  # fraction of position to sell (exits)
    binding: str = ""


@dataclass
class Exposure:
    """Running exposure used for sizing caps (DESIGN.md S10)."""

    per_match: dict[str, float] = field(default_factory=dict)
    per_cell: dict[str, float] = field(default_factory=dict)

    def used_match(self, event_id: str) -> float:
        return self.per_match.get(event_id, 0.0)

    def used_cell(self, cell: str) -> float:
        return self.per_cell.get(cell, 0.0)

    def add(self, event_id: str, cell: str, dollars: float) -> None:
        self.per_match[event_id] = self.per_match.get(event_id, 0.0) + dollars
        self.per_cell[cell] = self.per_cell.get(cell, 0.0) + dollars

    def release(self, event_id: str, cell: str, dollars: float) -> None:
        """Unwind exposure on an exit so sizing caps free up for re-entries.

        Clamped at 0 so rounding/partial-fill drift can't drive a budget negative.
        """
        self.per_match[event_id] = max(0.0, self.per_match.get(event_id, 0.0) - dollars)
        self.per_cell[cell] = max(0.0, self.per_cell.get(cell, 0.0) - dollars)


def _tradable(snap: Snapshot, cfg: Config) -> bool:
    """No-trade zone (DESIGN.md S9)."""
    if snap.data_quality != "OK":
        return False
    if snap.spread > cfg.signal.max_spread:
        return False
    if snap.ask_size < cfg.signal.min_depth:
        return False
    if snap.event_adjacent:
        return False
    return True


def cell_of(snap: Snapshot) -> str:
    """Conditioning cell label for exposure caps and residual grouping."""
    half = "1H" if snap.match_minute < 45 else "2H"
    return f"{snap.score_state}|{half}"


def evaluate(
    snap: Snapshot,
    position: Position,
    exposure: Exposure,
    cfg: Config,
) -> Signal:
    """Return a BUY/SELL/HOLD recommendation for a DRAW contract snapshot."""
    if snap.model_p is None:
        return Signal(Action.HOLD, "no_model")

    # --- exits first (risk before opportunity) ---
    if position.is_long:
        exit_sig = evaluate_exit(snap, position, cfg)
        if exit_sig is not None:
            return exit_sig

    # --- entries: narrow clean cell only ---
    if snap.contract != "DRAW":
        return Signal(Action.HOLD, "not_draw_contract")
    if snap.score_state != "TIED" or not snap.is_active_play:
        return Signal(Action.HOLD, "not_tied_or_inactive")
    if not (cfg.signal.enter_min_minute <= snap.match_minute <= cfg.signal.enter_max_minute):
        return Signal(Action.HOLD, "outside_target_window")
    if not _tradable(snap, cfg):
        return Signal(Action.HOLD, "no_trade_zone")

    net_buy_edge = (
        snap.model_p - snap.best_ask - _fee(snap.best_ask, cfg) - cfg.cost.slippage_buffer
    )
    if net_buy_edge < cfg.signal.required_edge:
        return Signal(Action.HOLD, "inside_band", net_edge=net_buy_edge)

    cell = cell_of(snap)
    size: SizeDecision = position_size(
        model_p=snap.model_p,
        price=snap.best_ask,
        displayed_depth=snap.ask_size,
        match_exposure_used=exposure.used_match(snap.event_id),
        cell_exposure_used=exposure.used_cell(cell),
        cfg=cfg.sizing,
    )
    if size.contracts <= 0:
        return Signal(Action.HOLD, f"size_zero:{size.binding}", net_edge=net_buy_edge)

    return Signal(
        Action.BUY,
        "draw_decay",
        contracts=size.contracts,
        net_edge=net_buy_edge,
        binding=size.binding,
    )


def _fee(price: float, cfg: Config) -> float:
    """Per-contract fee in price units (Kalshi-style: rate * p * (1-p))."""
    return cfg.cost.fee_rate * price * (1.0 - price)
