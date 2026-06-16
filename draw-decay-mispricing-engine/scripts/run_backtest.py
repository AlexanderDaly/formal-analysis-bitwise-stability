"""End-to-end backtest on synthetic data (DESIGN.md Day 5).

Generates a synthetic dataset, runs the no-lookahead backtest per match, then
reports model-quality metrics, the residual surface, and the two PnL accountings
(mid-to-mid vs executable). Demonstrates the full pipeline; the numbers are
fixture-driven and prove plumbing, not edge.

Run: python scripts/run_backtest.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from ddme.backtest.cv import walk_forward_folds
from ddme.backtest.engine import run_backtest
from ddme.eval import calibration, metrics, residuals
from ddme.models import ModelParams
from ddme.signal.config import Config
from ddme.synthetic import generate_dataset


def main(n_matches: int = 60) -> None:
    workdir = Path(tempfile.mkdtemp(prefix="ddme_bt_"))
    print(f"workdir: {workdir}")
    outcomes = generate_dataset(workdir, n_matches=n_matches, seed=1)

    params = ModelParams()  # baseline
    cfg = Config()

    all_snaps = []
    results = []
    for eid in sorted(outcomes):
        res = run_backtest(workdir / f"{eid}.ndjson", params=params, cfg=cfg, cadence_s=10.0)
        results.append(res)
        all_snaps.extend(res.snapshots)

    # ---- model quality (calibration is the gate, F4) ----
    draw_p = np.array([s.model_p for s in all_snaps])
    draw_y = np.array([1.0 if outcomes[s.event_id] == "DRAW" else 0.0 for s in all_snaps])
    print("\n=== MODEL QUALITY (all DRAW snapshots) ===")
    print(f"  n snapshots     : {len(all_snaps)}")
    print(f"  Brier           : {metrics.brier_score(draw_p, draw_y):.4f}")
    print(f"  Log loss        : {metrics.log_loss(draw_p, draw_y):.4f}")
    print(f"  ECE             : {calibration.expected_calibration_error(draw_p, draw_y):.4f}")

    # ---- residual surface (S13) ----
    rows = residuals.build_rows(all_snaps, outcomes, horizon_s=60.0)
    for key in ("minute", "score_state", "half", "halftime"):
        print(f"\n=== RESIDUAL by {key} (clean rows; CI = block-bootstrap by match) ===")
        print(f"  {'cell':<12} {'n':>6} {'mean_resid':>11} {'ci95':>20} {'fwd_corr':>9}")
        for g in residuals.group_by(rows, key):
            ci = f"[{g.ci_lo:+.3f},{g.ci_hi:+.3f}]"
            fc = "  nan" if np.isnan(g.forward_corr) else f"{g.forward_corr:+.3f}"
            print(f"  {g.cell:<12} {g.n:>6} {g.mean_residual:>+11.4f} {ci:>20} {fc:>9}")

    # ---- strategy PnL (S12) ----
    exec_pnl = np.array([r.realized_pnl for r in results])
    mid_pnl = np.array([r.mid_to_mid_pnl for r in results])
    n_sig = sum(r.n_signals for r in results)
    n_fill = sum(r.n_filled for r in results)
    equity = np.cumsum(exec_pnl)
    print("\n=== STRATEGY (per match, executable) ===")
    print(f"  matches              : {len(results)}")
    print(f"  signals / fills      : {n_sig} / {n_fill}  (fill rate {n_fill/max(1,n_sig):.2f})")
    print(f"  mid-to-mid PnL (sum) : {mid_pnl.sum():+.2f}  (theoretical upper bound)")
    print(f"  executable PnL (sum) : {exec_pnl.sum():+.2f}  (net of fees+slippage)")
    print(f"  edge captured        : {metrics.edge_captured(exec_pnl.sum(), mid_pnl.sum()):.2f}")
    print(f"  mean PnL / match     : {exec_pnl.mean():+.2f}")
    print(f"  max drawdown         : {metrics.max_drawdown(equity):.2f}")

    # ---- match-level walk-forward (S8) ----
    folds = walk_forward_folds(sorted(outcomes), n_folds=4)
    print("\n=== WALK-FORWARD (executable PnL on test fold) ===")
    pnl_by_match = {r.event_id: r.realized_pnl for r in results}
    for i, fold in enumerate(folds):
        test_pnl = sum(pnl_by_match[m] for m in fold.test)
        print(f"  fold {i}: train={len(fold.train):>3} test={len(fold.test):>3} "
              f"test_pnl={test_pnl:+.2f}")

    print("\nNOTE: synthetic fixture with an injected market lag. Positive numbers")
    print("here validate the pipeline only. Real-market falsification needs real data")
    print("and must pass Appendix B of DESIGN.md.")


if __name__ == "__main__":
    main()
