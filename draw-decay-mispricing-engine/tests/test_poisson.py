"""Property tests for the convolution core (DESIGN.md Day 2)."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from ddme.model.poisson import (
    joint_goal_pmf,
    outcome_probs_from_joint,
    remaining_goal_pmf,
)


@given(lam=st.floats(min_value=0.0, max_value=8.0))
def test_marginal_sums_to_one(lam: float) -> None:
    p = remaining_goal_pmf(lam)
    assert abs(p.sum() - 1.0) < 1e-9
    assert (p >= 0).all()


@given(
    lam_h=st.floats(min_value=0.0, max_value=6.0),
    lam_a=st.floats(min_value=0.0, max_value=6.0),
)
def test_joint_sums_to_one(lam_h: float, lam_a: float) -> None:
    j = joint_goal_pmf(lam_h, lam_a)
    assert abs(j.sum() - 1.0) < 1e-9


@given(
    lam_h=st.floats(min_value=0.0, max_value=6.0),
    lam_a=st.floats(min_value=0.0, max_value=6.0),
    sh=st.integers(min_value=0, max_value=3),
    sa=st.integers(min_value=0, max_value=3),
)
def test_outcome_probs_partition(lam_h: float, lam_a: float, sh: int, sa: int) -> None:
    j = joint_goal_pmf(lam_h, lam_a)
    p_home, p_draw, p_away = outcome_probs_from_joint(j, sh, sa)
    assert abs((p_home + p_draw + p_away) - 1.0) < 1e-9
    for p in (p_home, p_draw, p_away):
        assert -1e-12 <= p <= 1.0 + 1e-9


def test_zero_remaining_locks_current_score() -> None:
    # No remaining goals => current score is final with probability 1.
    j = joint_goal_pmf(0.0, 0.0)
    # tied now -> draw certain
    _, p_draw, _ = outcome_probs_from_joint(j, 1, 1)
    assert abs(p_draw - 1.0) < 1e-9
    # home ahead now -> home certain
    p_home, _, _ = outcome_probs_from_joint(j, 2, 1)
    assert abs(p_home - 1.0) < 1e-9
