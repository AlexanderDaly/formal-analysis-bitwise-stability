"""Fit Dixon-Coles rates + isotonic-recalibrate the DRAW model (Tier-1 #1 demo).

Two parts:
  A. Fit league scoring rates + rho from full-time scorelines (MLE).
  B. Show per-cell isotonic recalibration lowering ECE / Brier on the DRAW
     probability OUT-OF-SAMPLE (train on early matches, test on later ones).

This is the falsification gate F4 in action: only after the model is calibrated
in a cell does a residual in that cell mean the *market* is mispriced.

Run: python scripts/fit_model.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from ddme.backtest.engine import run_backtest
from ddme.eval import calibration, metrics
from ddme.eval.recalibration import PerCellCalibrator
from ddme.model.fit import fit_league_rates
from ddme.models import ModelParams
from ddme.synthetic import generate_dataset


def _cell(snap) -> str:
    half = "1H" if snap.match_minute < 45 else "2H"
    return f"{snap.score_state}|{half}"


def part_a_fit_rates(rng: np.random.Generator) -> None:
    # per-match true rates with spread (strong/weak fixtures)
    scores = []
    true_h, true_a = [], []
    for _ in range(800):
        lh = float(rng.lognormal(np.log(1.4), 0.3))
        la = float(rng.lognormal(np.log(1.2), 0.3))
        scores.append((int(rng.poisson(lh)), int(rng.poisson(la))))
        true_h.append(lh)
        true_a.append(la)
    fit = fit_league_rates(scores)
    print("=== A. Dixon-Coles league fit (MLE on full-time scorelines) ===")
    print(f"  matches            : {fit.n_matches}")
    print(f"  fitted lambda_home : {fit.lambda_home:.3f}   (true mean {np.mean(true_h):.3f})")
    print(f"  fitted lambda_away : {fit.lambda_away:.3f}   (true mean {np.mean(true_a):.3f})")
    print(f"  fitted rho         : {fit.rho:+.3f}")
    print(f"  -> {fit.to_model_params().version}")


def part_b_recalibrate(seed: int = 7, n_matches: int = 120) -> None:
    workdir = Path(tempfile.mkdtemp(prefix="ddme_fit_"))
    outcomes = generate_dataset(workdir, n_matches=n_matches, seed=seed)
    params = ModelParams()  # baseline; deliberately not the per-match truth

    eids = sorted(outcomes)
    split = int(0.6 * len(eids))
    train_ids, test_ids = set(eids[:split]), set(eids[split:])

    def gather(ids):
        p, y, cells = [], [], []
        for eid in ids:
            res = run_backtest(workdir / f"{eid}.ndjson", params=params, cadence_s=10.0)
            draw = 1.0 if outcomes[eid] == "DRAW" else 0.0
            for s in res.snapshots:
                if s.model_p is None:
                    continue
                p.append(s.model_p)
                y.append(draw)
                cells.append(_cell(s))
        return np.array(p), np.array(y), np.array(cells, dtype=object)

    ptr, ytr, ctr = gather(train_ids)
    pte, yte, cte = gather(test_ids)

    cal = PerCellCalibrator.fit(ctr, ptr, ytr, min_samples=300)
    pte_cal = np.array([cal.predict_one(c, pp) for c, pp in zip(cte, pte)])

    print("\n=== B. Per-cell isotonic recalibration (out-of-sample) ===")
    print(f"  train snapshots / test snapshots : {len(ptr)} / {len(pte)}")
    print(f"  per-cell maps fitted             : {len(cal.cell_maps)} (+ global fallback)")
    print(f"  {'metric':<10} {'raw':>10} {'calibrated':>12}")
    print(f"  {'ECE':<10} {calibration.expected_calibration_error(pte, yte):>10.4f}"
          f" {calibration.expected_calibration_error(pte_cal, yte):>12.4f}")
    print(f"  {'Brier':<10} {metrics.brier_score(pte, yte):>10.4f}"
          f" {metrics.brier_score(pte_cal, yte):>12.4f}")
    print(f"  {'LogLoss':<10} {metrics.log_loss(pte, yte):>10.4f}"
          f" {metrics.log_loss(pte_cal, yte):>12.4f}")
    print("\nLower calibrated ECE => residuals can now be attributed to the market")
    print("(F4), not to model miscalibration. Synthetic data; proves the pipeline.")


def main() -> None:
    rng = np.random.default_rng(0)
    part_a_fit_rates(rng)
    part_b_recalibrate()


if __name__ == "__main__":
    main()
