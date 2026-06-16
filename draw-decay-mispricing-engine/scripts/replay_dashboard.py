"""Replay an event log through the operator console (DESIGN.md S16e).

Drives the REAL backtest engine via its on_decision hook, so the operator view is
rendered from the exact engine state -- not a parallel code path. Useful for
reviewing a captured (or synthetic) match frame by frame.

Run:
  python scripts/replay_dashboard.py [path/to/match.ndjson]
  (no arg -> generates one synthetic match)
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from ddme.backtest.engine import run_backtest
from ddme.dashboard.render import compute_risk, render_operator_view
from ddme.model.fair_value import fair_value
from ddme.models import MatchState, ModelParams, Period
from ddme.signal.config import Config


def _probs_from_snapshot(snap, params):
    st = MatchState(
        event_id=snap.event_id, minute=snap.match_minute,
        period=snap.period, is_halftime=snap.is_halftime,
        is_active_play=snap.is_active_play,
        score_home=snap.score_home, score_away=snap.score_away,
    )
    return fair_value(st, params)


def main() -> None:
    cfg = Config()
    params = ModelParams()

    if len(sys.argv) > 1:
        log = Path(sys.argv[1])
    else:
        from ddme.synthetic import generate_match
        d = Path(tempfile.mkdtemp(prefix="ddme_dash_"))
        log = d / "match_demo.ndjson"
        outcome = generate_match(log, "match_demo", seed=3)
        print(f"generated synthetic match -> {log} (settles {outcome})\n")

    last_action = {"v": None}

    def hook(snap, signal, position) -> None:
        # only print frames where something changes (signal != HOLD) or risk fires,
        # to keep the console readable; always print BUY/SELL.
        risk = compute_risk(snap, position, cfg)
        interesting = signal.action.value != "HOLD" or risk.flags or position.is_long
        if not interesting:
            return
        probs = _probs_from_snapshot(snap, params)
        print(render_operator_view(
            snap, signal, position, risk,
            p_home=probs.home, p_away=probs.away, calib_ok=True))
        print()

    res = run_backtest(log, params=params, cfg=cfg, cadence_s=10.0, on_decision=hook)
    print(f"FINAL: outcome={res.outcome}  executable_pnl={res.realized_pnl:+.2f}"
          f"  mid_to_mid={res.mid_to_mid_pnl:+.2f}"
          f"  fills={res.n_filled}/{res.n_signals}")


if __name__ == "__main__":
    main()
