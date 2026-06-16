"""Event-driven, no-lookahead backtest engine (DESIGN.md S8, pseudocode 16d).

Replays one event log for one match. Decisions use ONLY state accumulated from
records with local_ts <= decision time. Fills are simulated against the recorded
book AFTER the configured latency (this forward-look is legitimate: it is the
book that actually existed, not future model information).

Produces two PnL accountings:
  - executable: fills via the fill model + fees (what H1 must survive)
  - mid_to_mid: same trades at mid, no fees (theoretical upper bound)

Settlement closes any residual position at $1 (DRAW true) or $0.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from ddme.backtest.cost_model import trade_fee
from ddme.backtest.fill_model import simulate_taker_fill
from ddme.eventlog.replay import Event, replay
from ddme.models import MarketQuote, MatchState, ModelParams, Period
from ddme.signal.config import Config
from ddme.signal.engine import (
    Action,
    Exposure,
    Position,
    Signal,
    cell_of,
    evaluate,
)
from ddme.storage.snapshotter import build_snapshot

CONTRACT = "DRAW"  # v1 trades only the DRAW contract


@dataclass
class FillRecord:
    ts: float
    side: str
    price: float
    qty: float
    fee: float
    reason: str
    mid_at_decision: float


@dataclass
class BacktestResult:
    event_id: str
    outcome: str | None
    snapshots: list = field(default_factory=list)   # list[Snapshot] (clean analysis input)
    fills: list[FillRecord] = field(default_factory=list)
    realized_pnl: float = 0.0      # executable, net of fees
    mid_to_mid_pnl: float = 0.0    # theoretical upper bound
    n_signals: int = 0
    n_filled: int = 0

    @property
    def fill_rate(self) -> float:
        return self.n_filled / self.n_signals if self.n_signals else 0.0


def _matchstate_from(payload: dict, event_id: str) -> MatchState:
    return MatchState(
        event_id=event_id,
        minute=payload["minute"],
        period=Period(payload.get("period", "1H")),
        is_halftime=payload.get("is_halftime", False),
        is_active_play=payload.get("is_active_play", True),
        score_home=payload.get("score_home", 0),
        score_away=payload.get("score_away", 0),
        red_home=payload.get("red_home", 0),
        red_away=payload.get("red_away", 0),
        xg_home=payload.get("xg_home"),
        xg_away=payload.get("xg_away"),
    )


def _book_at_or_after(events: list[Event], start_idx: int, ts: float) -> MarketQuote | None:
    """First DRAW book at local_ts >= ts (the post-latency fill book)."""
    for e in events[start_idx:]:
        if e.local_ts >= ts and e.type == "book" and e.payload.get("contract") == CONTRACT:
            p = e.payload
            return MarketQuote(
                contract=CONTRACT,
                bid=p["bid"], ask=p["ask"],
                bid_size=p.get("bid_size", 0.0), ask_size=p.get("ask_size", 0.0),
            )
    return None


def run_backtest(
    log_path: str | Path,
    params: ModelParams | None = None,
    cfg: Config | None = None,
    cadence_s: float = 7.0,
    on_decision: Optional[Callable[["Snapshot", Signal, Position], None]] = None,
) -> BacktestResult:
    """Replay one match. `on_decision(snap, signal, position)` is called at every
    decision tick (same loop live and backtest use); the dashboard hooks here so
    it renders from the exact engine state rather than a parallel reimplementation.
    """
    params = params or ModelParams()
    cfg = cfg or Config()

    events = list(replay(log_path))  # whole log; decisions still point-in-time
    event_id = Path(log_path).stem

    state: MatchState | None = None
    quote: MarketQuote | None = None
    last_event_ts = float("-inf")   # last discrete match event (goal/card/period)
    last_decision_ts = float("-inf")

    pos = Position(cell="")
    exposure = Exposure()
    cash = 0.0           # executable cash (starts flat)
    mid_cash = 0.0       # theoretical mid-to-mid cash
    result = BacktestResult(event_id=event_id, outcome=None)

    def settle(outcome: str) -> None:
        nonlocal cash, mid_cash
        payout = 1.0 if outcome == CONTRACT else 0.0
        cash += pos.contracts * payout
        mid_cash += pos.contracts * payout
        pos.contracts = 0.0

    for i, e in enumerate(events):
        if e.type == "game_state":
            new_state = _matchstate_from(e.payload, event_id)
            if state is not None and new_state.score_state != state.score_state:
                last_event_ts = e.local_ts
            if e.payload.get("discrete_event"):
                last_event_ts = e.local_ts
            state = new_state
        elif e.type == "book" and e.payload.get("contract") == CONTRACT:
            p = e.payload
            quote = MarketQuote(
                contract=CONTRACT, bid=p["bid"], ask=p["ask"],
                bid_size=p.get("bid_size", 0.0), ask_size=p.get("ask_size", 0.0),
            )
        elif e.type == "settlement":
            result.outcome = e.payload["outcome"]
            settle(result.outcome)
            continue
        else:
            continue

        if state is None or quote is None:
            continue
        if e.local_ts - last_decision_ts < cadence_s:
            continue
        last_decision_ts = e.local_ts

        snap = build_snapshot(
            state, quote, ts=e.local_ts, params=params,
            seconds_since_event=e.local_ts - last_event_ts,
            embargo_s=cfg.signal.embargo_s, max_spread=cfg.signal.max_spread,
        )
        result.snapshots.append(snap)

        sig: Signal = evaluate(snap, pos, exposure, cfg)
        if on_decision is not None:
            on_decision(snap, sig, pos)
        if sig.action == Action.HOLD:
            continue

        result.n_signals += 1
        fill_book = _book_at_or_after(events, i, e.local_ts + cfg.cost.latency_ms / 1000.0)
        if fill_book is None:
            # no recorded book at/after the latency target -> we cannot honestly
            # fill. Skip (counts against fill rate) rather than fabricate a fill
            # from the stale pre-latency quote, which would bias the sim optimistic.
            continue

        if sig.action == Action.BUY:
            f = simulate_taker_fill("BUY", sig.contracts, fill_book, cfg.cost)
            if f.filled_qty > 0:
                fee = trade_fee(f.price, f.filled_qty, cfg.cost)
                # blended entry price for the position
                new_qty = pos.contracts + f.filled_qty
                pos.entry_px = (pos.entry_px * pos.contracts + f.price * f.filled_qty) / new_qty
                pos.contracts = new_qty
                pos.cell = cell_of(snap)
                cash -= f.filled_qty * f.price + fee
                mid_cash -= f.filled_qty * snap.mid
                exposure.add(snap.event_id, pos.cell, f.filled_qty * f.price)
                result.n_filled += 1
                result.fills.append(FillRecord(
                    e.local_ts, "BUY", f.price, f.filled_qty, fee, sig.reason, snap.mid))

        elif sig.action == Action.SELL and pos.is_long:
            qty = pos.contracts * (sig.scale if sig.scale > 0 else 1.0)
            f = simulate_taker_fill("SELL", qty, fill_book, cfg.cost)
            if f.filled_qty > 0:
                fee = trade_fee(f.price, f.filled_qty, cfg.cost)
                # release exposure at entry cost basis so caps free up for re-entries
                exposure.release(snap.event_id, pos.cell, f.filled_qty * pos.entry_px)
                pos.contracts -= f.filled_qty
                cash += f.filled_qty * f.price - fee
                mid_cash += f.filled_qty * snap.mid
                result.n_filled += 1
                result.fills.append(FillRecord(
                    e.local_ts, "SELL", f.price, f.filled_qty, fee, sig.reason, snap.mid))

    result.realized_pnl = cash
    result.mid_to_mid_pnl = mid_cash
    return result
