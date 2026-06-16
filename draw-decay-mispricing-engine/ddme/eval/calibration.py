"""Calibration: reliability bins + expected calibration error (DESIGN.md S12).

This is the GATE, not a nice-to-have. Plot/report residual means only in cells
where ECE is small; otherwise the "residual" is just model miscalibration (F4).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ReliabilityBin:
    lo: float
    hi: float
    mean_pred: float
    mean_obs: float
    n: int


def reliability_curve(
    probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 10
) -> list[ReliabilityBin]:
    probs = np.asarray(probs, float)
    outcomes = np.asarray(outcomes, float)
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    if probs.shape != outcomes.shape:
        raise ValueError(f"probs/outcomes shape mismatch: {probs.shape} vs {outcomes.shape}")
    if probs.size and (probs.min() < 0.0 or probs.max() > 1.0):
        raise ValueError("probs must lie in [0, 1]")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[ReliabilityBin] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
        n = int(mask.sum())
        if n == 0:
            continue
        bins.append(ReliabilityBin(
            lo=float(lo), hi=float(hi),
            mean_pred=float(probs[mask].mean()),
            mean_obs=float(outcomes[mask].mean()),
            n=n,
        ))
    return bins


def expected_calibration_error(
    probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 10
) -> float:
    """Sample-weighted mean |mean_pred - mean_obs| over reliability bins."""
    bins = reliability_curve(probs, outcomes, n_bins)
    total = sum(b.n for b in bins)
    if total == 0:
        return float("nan")
    return float(sum(b.n * abs(b.mean_pred - b.mean_obs) for b in bins) / total)
