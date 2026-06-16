"""Optional Streamlit operator dashboard (DESIGN.md S16e).

Richer UI over the same objects as render.py. Requires `streamlit` (not a core
dep). Run:  streamlit run ddme/dashboard/app.py -- path/to/match.ndjson

This steps through a recorded log and shows the latest operator frame with the
probability surface, residual, market, risk flags, and signal. For a true live
view, point it at a log being appended by scripts/capture_match.py.
"""

from __future__ import annotations

import sys
from pathlib import Path


def _run() -> None:
    import streamlit as st  # lazy: optional dependency

    from ddme.backtest.engine import run_backtest
    from ddme.dashboard.render import compute_risk
    from ddme.model.fair_value import fair_value
    from ddme.models import MatchState, ModelParams
    from ddme.signal.config import Config

    st.set_page_config(page_title="Draw Decay Mispricing Engine", layout="wide")
    st.title("Draw Decay Mispricing Engine — operator view [PAPER]")

    log = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if log is None or not log.exists():
        st.warning("pass a path to an event log: streamlit run app.py -- match.ndjson")
        return

    cfg, params = Config(), ModelParams()
    frames: list = []

    from dataclasses import replace

    def hook(snap, signal, position) -> None:
        # Position is mutated in place by the engine; snapshot a copy so earlier
        # frames don't show later state.
        frames.append((snap, signal, replace(position)))

    res = run_backtest(log, params=params, cfg=cfg, cadence_s=10.0, on_decision=hook)
    if not frames:
        st.info("no decision frames")
        return

    idx = st.slider("frame", 0, len(frames) - 1, len(frames) - 1)
    snap, signal, position = frames[idx]
    st_state = MatchState(
        event_id=snap.event_id, minute=snap.match_minute, period=snap.period,
        score_home=snap.score_home, score_away=snap.score_away)
    probs = fair_value(st_state, params)
    risk = compute_risk(snap, position, cfg)

    if risk.flags:
        st.error("RISK: " + "  ".join(risk.flags))
    c1, c2, c3 = st.columns(3)
    c1.metric("minute", f"{snap.match_minute:.0f}'", snap.score_state)
    c2.metric("DRAW model_p", f"{snap.model_p:.3f}", f"residual {snap.residual:+.3f}")
    c3.metric("market mid", f"{snap.mid:.3f}", f"spread {snap.spread:.3f}")
    st.bar_chart({"prob": {"HOME": probs.home, "DRAW": probs.draw, "AWAY": probs.away}})
    st.write(f"**SIGNAL**: {signal.action.value} — {signal.reason} "
             f"(net_edge {signal.net_edge:+.3f}, size {signal.contracts:.0f})")
    st.caption(f"final: outcome={res.outcome} executable_pnl={res.realized_pnl:+.2f}")


if __name__ == "__main__":
    _run()
