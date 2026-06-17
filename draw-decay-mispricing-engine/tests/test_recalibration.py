"""Isotonic recalibration: monotonicity, ECE improvement, 3-way (S12)."""

from __future__ import annotations

import numpy as np

from ddme.eval.calibration import expected_calibration_error
from ddme.eval.recalibration import (
    IsotonicCalibrator,
    PerCellCalibrator,
    ThreeWayCalibrator,
)


def test_isotonic_is_monotone():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 2000)
    y = (rng.uniform(0, 1, 2000) < p).astype(float)
    cal = IsotonicCalibrator.fit(p, y)
    grid = np.linspace(0, 1, 50)
    out = cal.predict(grid)
    assert np.all(np.diff(out) >= -1e-9)  # non-decreasing
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_isotonic_improves_ece_on_miscalibrated_model():
    rng = np.random.default_rng(1)
    q = rng.uniform(0, 1, 5000)            # true probability
    y = (rng.uniform(0, 1, 5000) < q).astype(float)
    p_raw = q ** 2                          # systematically under-confident model
    ece_raw = expected_calibration_error(p_raw, y)

    cal = IsotonicCalibrator.fit(p_raw, y)
    p_cal = cal.predict(p_raw)
    ece_cal = expected_calibration_error(p_cal, y)

    assert ece_cal < ece_raw
    assert ece_cal < 0.05


def test_per_cell_falls_back_to_global_when_sparse():
    rng = np.random.default_rng(2)
    p = rng.uniform(0, 1, 1000)
    y = (rng.uniform(0, 1, 1000) < p).astype(float)
    cells = np.array(["big"] * 950 + ["tiny"] * 50, dtype=object)
    cal = PerCellCalibrator.fit(cells, p, y, min_samples=200)
    assert "big" in cal.cell_maps        # enough samples -> own map
    assert "tiny" not in cal.cell_maps   # too few -> uses global fallback
    # predicting an unseen cell must not raise (uses global)
    assert 0.0 <= cal.predict_one("never_seen", 0.4) <= 1.0


def test_three_way_renormalises_to_one():
    rng = np.random.default_rng(3)
    n = 3000
    P = rng.dirichlet([2, 2, 2], size=n)   # random valid HDA triples
    draw = (rng.uniform(0, 1, n) < P[:, 1]).astype(bool)
    # build outcomes consistent-ish with P
    outcomes = np.where(draw, "DRAW",
                        np.where(P[:, 0] >= P[:, 2], "HOME", "AWAY")).astype(object)
    cal = ThreeWayCalibrator.fit(P, outcomes)
    h, d, a = cal.predict(0.3, 0.35, 0.35)
    assert abs((h + d + a) - 1.0) < 1e-9
    assert all(0.0 <= x <= 1.0 for x in (h, d, a))


def test_isotonic_roundtrip_serialization():
    rng = np.random.default_rng(4)
    p = rng.uniform(0, 1, 500)
    y = (rng.uniform(0, 1, 500) < p).astype(float)
    cal = IsotonicCalibrator.fit(p, y)
    restored = IsotonicCalibrator.from_dict(cal.to_dict())
    assert np.allclose(cal.predict(p), restored.predict(p))
