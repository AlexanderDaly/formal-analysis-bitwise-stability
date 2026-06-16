"""Pure text rendering of the operator console (DESIGN.md S16e).

`render_operator_view` takes the same objects the engine produces (Snapshot,
Signal, Position) plus computed risk flags and returns a formatted string. Being
pure makes it testable and lets it back either a terminal loop or a Streamlit app.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ddme.models import Snapshot
from ddme.signal.config import Config
from ddme.signal.engine import Position, Signal


@dataclass
class RiskFlags:
    flags: list[str] = field(default_factory=list)

    def add(self, f: str) -> None:
        self.flags.append(f)


def compute_risk(snap: Snapshot, position: Position, cfg: Config) -> RiskFlags:
    """Loud, top-of-screen risk flags (DESIGN.md S9 kill-switch spirit)."""
    r = RiskFlags()
    if snap.data_quality != "OK":
        r.add(f"DATA_QUALITY:{snap.data_quality}")
    if snap.spread > cfg.signal.max_spread:
        r.add(f"WIDE_SPREAD:{snap.spread:.3f}")
    if snap.ask_size < cfg.signal.min_depth:
        r.add(f"THIN_DEPTH:{snap.ask_size:.0f}")
    if snap.event_adjacent:
        r.add("NEAR_EVENT_EMBARGO")
    if cfg.exit.restart_min <= snap.match_minute <= cfg.exit.restart_max:
        r.add("HIGH_VOL_RESTART_WINDOW")
    if position.is_long and snap.score_state != "TIED":
        r.add("POSITION_OFF_THESIS")  # holding draw but match no longer tied
    return r


def _bar(p: float, width: int = 20) -> str:
    n = max(0, min(width, round(p * width)))
    return "█" * n + "·" * (width - n)


def render_operator_view(
    snap: Snapshot,
    signal: Signal,
    position: Position,
    risk: RiskFlags,
    p_home: float | None = None,
    p_away: float | None = None,
    calib_ok: bool | None = None,
) -> str:
    L: list[str] = []
    L.append("=" * 60)
    L.append(f" DRAW DECAY MISPRICING ENGINE — {snap.event_id}   [PAPER]")
    L.append("=" * 60)

    # risk first, loud
    if risk.flags:
        L.append(" !! RISK: " + "  ".join(risk.flags))
    else:
        L.append(" risk: (clear)")

    # clock / score
    L.append(f" clock  {snap.match_minute:5.1f}'  {snap.period.value:<3}"
             f"   score {snap.score_home}-{snap.score_away}  ({snap.score_state})")

    # probability surface
    L.append(" probabilities (model):")
    if p_home is not None:
        L.append(f"   HOME {p_home:5.3f} {_bar(p_home)}")
    if snap.model_p is not None:
        L.append(f"   DRAW {snap.model_p:5.3f} {_bar(snap.model_p)}  <-- target")
    if p_away is not None:
        L.append(f"   AWAY {p_away:5.3f} {_bar(p_away)}")
    cal = "" if calib_ok is None else ("  [calibrated]" if calib_ok else "  [UNCALIBRATED-distrust]")
    L.append(f"   model={snap.model_version}{cal}")

    # market + residual
    L.append(f" market  bid {snap.best_bid:.3f} / ask {snap.best_ask:.3f}"
             f"  spread {snap.spread:.3f}  depth(ask) {snap.ask_size:.0f}")
    if snap.residual is not None:
        sign = "+" if snap.residual >= 0 else ""
        L.append(f" residual  {sign}{snap.residual:.3f}  (model_p - mid)")

    # position
    if position.is_long:
        L.append(f" position  LONG {position.contracts:.0f} DRAW @ {position.entry_px:.3f}")
    else:
        L.append(" position  flat")

    # signal / timing
    edge = f"  net_edge {signal.net_edge:+.3f}" if signal.net_edge else ""
    size = f"  size {signal.contracts:.0f}" if signal.contracts else ""
    scale = f"  scale {signal.scale:.2f}" if signal.scale else ""
    bind = f"  ({signal.binding})" if signal.binding else ""
    L.append(f" SIGNAL  {signal.action.value:<5} {signal.reason}{edge}{size}{scale}{bind}")
    L.append("=" * 60)
    return "\n".join(L)
