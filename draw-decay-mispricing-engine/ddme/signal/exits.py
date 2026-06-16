"""Exit logic (DESIGN.md S11).

The thesis names the exit: sell into the halftime draw-price spike. Codify that
plus its guards (state breaks on goal/card, edge decay, avoid 2H restart vol).
Returns a SELL Signal or None (no exit reason fired). Imported lazily by engine
to avoid a circular import at module load.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from ddme.models import Period, Snapshot
from ddme.signal.config import Config

if TYPE_CHECKING:  # avoid circular import at runtime
    from ddme.signal.engine import Position, Signal


def evaluate_exit(snap: Snapshot, position: "Position", cfg: Config) -> Optional["Signal"]:
    from ddme.signal.engine import Action, Signal  # local import breaks the cycle

    # state broke: a goal/red card means we are no longer in the tied-decay thesis
    if snap.score_state != "TIED":
        return Signal(Action.SELL, "state_broke", scale=1.0)

    # core thesis exit: sell into the halftime repricing
    if snap.is_halftime:
        return Signal(Action.SELL, "ht_reprice", scale=1.0)

    # avoid holding full exposure through the high-vol 2H restart. Period-guarded
    # so 1H stoppage minutes that overlap the configured band don't fire it.
    if (snap.period == Period.SECOND_HALF
            and cfg.exit.restart_min <= snap.match_minute <= cfg.exit.restart_max):
        return Signal(Action.SELL, "restart_vol", scale=1.0)

    # take profit: repricing realized
    if snap.mid >= position.entry_px + cfg.exit.take_profit:
        return Signal(Action.SELL, "target", scale=cfg.exit.tp_clip)

    # edge gone / reversed
    if snap.model_p is not None and (snap.model_p - snap.mid) <= cfg.exit.exit_edge:
        return Signal(Action.SELL, "edge_gone", scale=1.0)

    return None
