"""Dixon-Coles low-score dependence correction (DESIGN.md S3.2).

Independent Poisson misprices the four lowest-score cells, which are precisely the
cells that dominate the draw probability. Dixon & Coles (1997) multiply those
cells by a factor tau(x, y; lambda_h, lambda_a, rho) and renormalize.

`rho` is a single dependence parameter fit on historical full-time scorelines:
  rho < 0 inflates 0-0 / 1-1 (positive draw dependence, typical in football);
  rho = 0 recovers independent Poisson.

NOTE: the tau factors are defined on the *final* low scores (0,0),(0,1),(1,0),(1,1),
not on the count of additional goals. We therefore correct the joint indexed by
final score, which is why current score is passed in.
"""

from __future__ import annotations

import numpy as np


def tau(x: int, y: int, lam_h: float, lam_a: float, rho: float) -> float:
    """Dixon-Coles multiplicative correction for a single final-score cell."""
    if x == 0 and y == 0:
        return 1.0 - lam_h * lam_a * rho
    if x == 0 and y == 1:
        return 1.0 + lam_h * rho
    if x == 1 and y == 0:
        return 1.0 + lam_a * rho
    if x == 1 and y == 1:
        return 1.0 - rho
    return 1.0


def apply_dixon_coles(
    joint: np.ndarray,
    score_home: int,
    score_away: int,
    lam_h: float,
    lam_a: float,
    rho: float,
) -> np.ndarray:
    """Apply the DC correction to a joint pmf of *additional* goals, renormalize.

    Only cells whose *final* score lands in {0,1}x{0,1} are touched. With rho=0
    the joint is returned unchanged (up to renormalization). The correction can
    in principle produce a small negative cell for extreme rho; we clip at 0 to
    keep a valid distribution and warn-free behaviour for research use.
    """
    if rho == 0.0:
        # match the nonzero path's contract: return a normalized copy, never the
        # caller's array (avoids aliasing side effects).
        total = joint.sum()
        if total <= 0:
            raise ValueError("joint pmf has non-positive total mass")
        return joint / total
    out = joint.copy()
    jmax_h, jmax_a = joint.shape
    # Only final scores 0 or 1 are affected; map to additional-goal indices.
    for fx in (0, 1):
        j = fx - score_home
        if j < 0 or j >= jmax_h:
            continue
        for fy in (0, 1):
            k = fy - score_away
            if k < 0 or k >= jmax_a:
                continue
            out[j, k] *= tau(fx, fy, lam_h, lam_a, rho)
    out = np.clip(out, 0.0, None)
    total = out.sum()
    if total <= 0:
        raise ValueError("Dixon-Coles correction produced non-positive mass; check rho")
    return out / total
