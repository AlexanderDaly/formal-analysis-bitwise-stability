"""Model-quality + strategy metrics (DESIGN.md S12).

Model quality gates strategy: if p_hat is not calibrated in a cell, a residual in
that cell is model error, not market mispricing (falsification criterion F4).
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-12


def brier_score(probs: np.ndarray, outcomes: np.ndarray) -> float:
    """Mean squared error of probability vs binary outcome (lower is better)."""
    probs = np.asarray(probs, float)
    outcomes = np.asarray(outcomes, float)
    return float(np.mean((probs - outcomes) ** 2))


def log_loss(probs: np.ndarray, outcomes: np.ndarray) -> float:
    """Binary cross-entropy (lower is better); clipped for numerical safety."""
    probs = np.clip(np.asarray(probs, float), _EPS, 1 - _EPS)
    outcomes = np.asarray(outcomes, float)
    return float(-np.mean(outcomes * np.log(probs) + (1 - outcomes) * np.log(1 - probs)))


def max_drawdown(equity_curve: np.ndarray) -> float:
    """Largest peak-to-trough drop on a cumulative PnL curve (>= 0)."""
    eq = np.asarray(equity_curve, float)
    if eq.size == 0:
        return 0.0
    peak = np.maximum.accumulate(eq)
    return float(np.max(peak - eq))


def edge_captured(executable_pnl: float, mid_to_mid_pnl: float) -> float:
    """Fraction of theoretical mid-to-mid edge that survived fills + fees."""
    if abs(mid_to_mid_pnl) < _EPS:
        return 0.0
    return executable_pnl / mid_to_mid_pnl


def cvar(losses: np.ndarray, alpha: float = 0.05) -> float:
    """Conditional value-at-risk of a loss distribution (mean of worst alpha tail).

    Pass per-trade PnL where a goal/card hit while in position to get goal-shock
    CVaR (DESIGN.md S12). Returns a signed PnL (negative = loss).
    """
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    x = np.asarray(losses, float)
    if x.size == 0:
        return 0.0
    k = max(1, int(np.ceil(alpha * x.size)))
    worst = np.sort(x)[:k]
    return float(np.mean(worst))
