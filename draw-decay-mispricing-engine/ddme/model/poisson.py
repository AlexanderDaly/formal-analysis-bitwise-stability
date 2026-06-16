"""Remaining-goals Poisson convolution.

The core object (DESIGN.md S3.1): given remaining expected goals for each team
(Lambda_h, Lambda_a), build the truncated joint pmf of *additional* goals over
the rest of regulation. Outcome probabilities are then read off by summing the
relevant cells of the joint, after applying any low-score dependence correction.

Independent Poisson is deliberately naive; the Dixon-Coles correction
(dixon_coles.py) is applied on top because the draw probability is dominated by
exactly the correlated low-score cells (0-0, 1-0, 0-1, 1-1).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import poisson

# Soccer scorelines beyond ~10 added goals per side carry negligible mass; the
# truncation error is far below any tradeable threshold.
DEFAULT_JMAX = 10


def remaining_goal_pmf(lam: float, jmax: int = DEFAULT_JMAX) -> np.ndarray:
    """pmf over additional goals 0..jmax for one team, given remaining xG `lam`.

    The vector is renormalized so the truncated mass sums to 1, which keeps the
    joint a proper distribution after the outer product.
    """
    if lam < 0:
        raise ValueError(f"remaining expected goals must be >= 0, got {lam}")
    if jmax < 0:
        raise ValueError(f"jmax must be >= 0, got {jmax}")
    k = np.arange(jmax + 1)
    p = poisson.pmf(k, mu=lam)
    total = p.sum()
    if total <= 0:  # numerically degenerate (e.g. lam huge); fall back to mass at jmax
        p = np.zeros(jmax + 1)
        p[-1] = 1.0
        return p
    return p / total


def joint_goal_pmf(lam_h: float, lam_a: float, jmax: int = DEFAULT_JMAX) -> np.ndarray:
    """Joint pmf P[j, k] of (home additional goals j, away additional goals k).

    Independent-Poisson baseline: outer product of the marginals. Returns an
    (jmax+1, jmax+1) array summing to 1.
    """
    ph = remaining_goal_pmf(lam_h, jmax)
    pa = remaining_goal_pmf(lam_a, jmax)
    return np.outer(ph, pa)


def outcome_probs_from_joint(
    joint: np.ndarray, score_home: int, score_away: int
) -> tuple[float, float, float]:
    """Collapse a joint pmf of *additional* goals into (p_home, p_draw, p_away).

    `score_home`/`score_away` is the current score; final score in cell (j, k) is
    (score_home + j, score_away + k). Renormalizes defensively in case the caller
    passed an unnormalized joint.
    """
    jmax_h, jmax_a = joint.shape
    j_idx = np.arange(jmax_h)[:, None]
    k_idx = np.arange(jmax_a)[None, :]
    final_h = score_home + j_idx
    final_a = score_away + k_idx

    total = joint.sum()
    if total <= 0:
        raise ValueError("joint pmf has non-positive total mass")
    j = joint / total

    p_home = float(j[final_h > final_a].sum())
    p_draw = float(j[final_h == final_a].sum())
    p_away = float(j[final_h < final_a].sum())
    return p_home, p_draw, p_away
