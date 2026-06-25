"""Isotonic recalibration of model probabilities (DESIGN.md S12, Tier-1 #1).

Calibration is the *gate* for the whole hypothesis (falsification criterion F4):
a residual `p_hat(DRAW) - mid(DRAW)` is only market mispricing if `p_hat` is
calibrated in that cell. This module learns a monotone map `p_hat -> p_cal` from
held-out (prediction, outcome) pairs via isotonic regression, so the residual is
measured against a calibrated model rather than a raw one.

Isotonic regression is implemented here with the pool-adjacent-violators (PAV)
algorithm in NumPy -- no scikit-learn dependency, keeping the package lean.

Three levels:
  * `IsotonicCalibrator`  -- one monotone map for a single probability.
  * `PerCellCalibrator`   -- a map per conditioning cell, with a global fallback
        when a cell has too few samples (avoids overfitting sparse cells).
  * `ThreeWayCalibrator`  -- calibrates HOME/DRAW/AWAY independently then
        renormalises the triple to sum to 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_EPS = 1e-9


def _pav(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Pool-adjacent-violators: weighted isotonic (non-decreasing) fit of y."""
    n = len(y)
    # each block: (weighted value, total weight, count)
    vals = list(y.astype(float))
    wts = list(w.astype(float))
    # stacks of block means and weights
    bvals: list[float] = []
    bwts: list[float] = []
    bcnt: list[int] = []
    for i in range(n):
        v, ww, c = vals[i], wts[i], 1
        # merge while previous block violates monotonicity
        while bvals and bvals[-1] > v:
            pv, pw, pc = bvals.pop(), bwts.pop(), bcnt.pop()
            v = (v * ww + pv * pw) / (ww + pw)
            ww = ww + pw
            c = c + pc
        bvals.append(v)
        bwts.append(ww)
        bcnt.append(c)
    # expand blocks back to length n
    out = np.empty(n)
    pos = 0
    for v, c in zip(bvals, bcnt):
        out[pos:pos + c] = v
        pos += c
    return out


@dataclass
class IsotonicCalibrator:
    """Monotone map from raw probability to calibrated probability."""

    x: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0]))
    y: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0]))
    n_fit: int = 0

    @classmethod
    def fit(cls, probs, outcomes, sample_weight=None) -> "IsotonicCalibrator":
        p = np.asarray(probs, float)
        o = np.asarray(outcomes, float)
        if p.shape != o.shape:
            raise ValueError("probs and outcomes must have the same shape")
        if p.size == 0:
            return cls()
        w = np.ones_like(p) if sample_weight is None else np.asarray(sample_weight, float)
        if w.shape != p.shape:
            raise ValueError("sample_weight must have the same shape as probs")
        if np.any(w < 0):
            raise ValueError("sample_weight must be non-negative (weighted PAV)")
        if np.all(w == 0):
            return cls()  # no information -> unfitted identity map

        order = np.argsort(p, kind="mergesort")
        ps, os_, ws = p[order], o[order], w[order]
        # collapse duplicate predictions to a single weighted point (PAV needs this)
        uniq, inv = np.unique(ps, return_inverse=True)
        wsum = np.zeros(len(uniq))
        owsum = np.zeros(len(uniq))
        np.add.at(wsum, inv, ws)
        np.add.at(owsum, inv, os_ * ws)
        ymean = owsum / np.clip(wsum, _EPS, None)
        yiso = _pav(ymean, wsum)
        return cls(x=uniq, y=np.clip(yiso, 0.0, 1.0), n_fit=int(p.size))

    def predict(self, probs):
        p = np.asarray(probs, float)
        if self.n_fit == 0 or self.x.size == 0:  # unfitted -> identity
            return np.clip(p, 0.0, 1.0)
        # np.interp handles a one-point fitted map too: it returns the learned
        # constant (empirical rate) for all inputs, so constant-prob cells still
        # get calibrated rather than passed through unchanged.
        return np.clip(np.interp(p, self.x, self.y), 0.0, 1.0)

    def predict_one(self, prob: float) -> float:
        return float(self.predict(np.array([prob]))[0])

    def to_dict(self) -> dict:
        return {"x": self.x.tolist(), "y": self.y.tolist(), "n_fit": self.n_fit}

    @classmethod
    def from_dict(cls, d: dict) -> "IsotonicCalibrator":
        return cls(x=np.asarray(d["x"], float), y=np.asarray(d["y"], float),
                   n_fit=int(d.get("n_fit", 0)))


@dataclass
class PerCellCalibrator:
    """One IsotonicCalibrator per conditioning cell, with a global fallback.

    Cells with fewer than `min_samples` observations fall back to the global map,
    which avoids fitting noise in sparse cells (the overfit-mirage risk in S13).
    """

    cell_maps: dict[str, IsotonicCalibrator] = field(default_factory=dict)
    global_map: IsotonicCalibrator = field(default_factory=IsotonicCalibrator)
    min_samples: int = 200

    @classmethod
    def fit(cls, cells, probs, outcomes, min_samples: int = 200) -> "PerCellCalibrator":
        cells = np.asarray(cells, dtype=object)
        p = np.asarray(probs, float)
        o = np.asarray(outcomes, float)
        if not (cells.shape == p.shape == o.shape):
            raise ValueError("cells, probs, and outcomes must have the same shape")
        if min_samples <= 0:
            raise ValueError("min_samples must be > 0")
        global_map = IsotonicCalibrator.fit(p, o)
        cell_maps: dict[str, IsotonicCalibrator] = {}
        for cell in np.unique(cells):
            mask = cells == cell
            if int(mask.sum()) >= min_samples:
                cell_maps[str(cell)] = IsotonicCalibrator.fit(p[mask], o[mask])
        return cls(cell_maps=cell_maps, global_map=global_map, min_samples=min_samples)

    def predict_one(self, cell, prob: float) -> float:
        # keys are stored as str(cell) in fit(); normalize here so non-string
        # cells (tuples/ints) hit their own map instead of silently falling back.
        cal = self.cell_maps.get(str(cell), self.global_map)
        return cal.predict_one(prob)

    def to_dict(self) -> dict:
        return {
            "min_samples": self.min_samples,
            "global": self.global_map.to_dict(),
            "cells": {k: v.to_dict() for k, v in self.cell_maps.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PerCellCalibrator":
        return cls(
            cell_maps={k: IsotonicCalibrator.from_dict(v) for k, v in d["cells"].items()},
            global_map=IsotonicCalibrator.from_dict(d["global"]),
            min_samples=int(d.get("min_samples", 200)),
        )


@dataclass
class ThreeWayCalibrator:
    """Calibrate HOME/DRAW/AWAY independently, then renormalise to sum to 1."""

    home: IsotonicCalibrator = field(default_factory=IsotonicCalibrator)
    draw: IsotonicCalibrator = field(default_factory=IsotonicCalibrator)
    away: IsotonicCalibrator = field(default_factory=IsotonicCalibrator)

    @classmethod
    def fit(cls, probs_hda, outcomes) -> "ThreeWayCalibrator":
        """`probs_hda` is (N,3) of (p_home,p_draw,p_away); `outcomes` in {HOME,DRAW,AWAY}."""
        P = np.asarray(probs_hda, float)
        out = np.asarray(outcomes, dtype=object)
        if P.ndim != 2 or P.shape[1] != 3:
            raise ValueError("probs_hda must have shape (N, 3)")
        if out.shape[0] != P.shape[0]:
            raise ValueError("outcomes length must match probs_hda rows")
        if not np.all(np.isin(out, np.array(["HOME", "DRAW", "AWAY"], dtype=object))):
            raise ValueError("outcomes must be one of HOME/DRAW/AWAY")
        return cls(
            home=IsotonicCalibrator.fit(P[:, 0], out == "HOME"),
            draw=IsotonicCalibrator.fit(P[:, 1], out == "DRAW"),
            away=IsotonicCalibrator.fit(P[:, 2], out == "AWAY"),
        )

    def predict(self, p_home: float, p_draw: float, p_away: float) -> tuple[float, float, float]:
        h = self.home.predict_one(p_home)
        d = self.draw.predict_one(p_draw)
        a = self.away.predict_one(p_away)
        s = h + d + a
        if s <= _EPS:  # degenerate -> fall back to (renormalised) raw inputs
            s0 = p_home + p_draw + p_away
            if s0 <= _EPS:
                return 1 / 3, 1 / 3, 1 / 3
            return p_home / s0, p_draw / s0, p_away / s0
        return h / s, d / s, a / s

    def to_dict(self) -> dict:
        return {"home": self.home.to_dict(), "draw": self.draw.to_dict(),
                "away": self.away.to_dict()}

    @classmethod
    def from_dict(cls, d: dict) -> "ThreeWayCalibrator":
        return cls(
            home=IsotonicCalibrator.from_dict(d["home"]),
            draw=IsotonicCalibrator.from_dict(d["draw"]),
            away=IsotonicCalibrator.from_dict(d["away"]),
        )
