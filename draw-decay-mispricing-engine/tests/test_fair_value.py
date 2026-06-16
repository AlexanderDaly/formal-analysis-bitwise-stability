"""Behavioural tests for fair_value, incl. the central decay property.

DESIGN.md S4: in a tied state, draw probability must rise monotonically toward 1
as the clock decays. This is the mechanical effect the whole hypothesis is about
-- if it does not hold, the model is broken before any market comparison.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ddme.model.fair_value import fair_value
from ddme.models import MatchState, ModelParams


def _state(minute: float, sh: int = 0, sa: int = 0, **kw) -> MatchState:
    return MatchState(event_id="t", minute=minute, score_home=sh, score_away=sa, **kw)


@given(minute=st.floats(min_value=0.0, max_value=92.0))
@settings(max_examples=50)
def test_probs_sum_to_one(minute: float) -> None:
    p = fair_value(_state(minute))
    assert abs((p.home + p.draw + p.away) - 1.0) < 1e-9


def test_draw_prob_monotone_increasing_when_tied() -> None:
    params = ModelParams()
    minutes = np.linspace(0, 92, 24)
    draws = [fair_value(_state(m, 0, 0), params).draw for m in minutes]
    diffs = np.diff(draws)
    # allow tiny numerical wiggle but require overall non-decreasing trend
    assert (diffs > -1e-9).all(), f"draw prob not monotone: {draws}"
    assert draws[-1] > draws[0] + 0.2


def test_draw_prob_approaches_one_at_full_time_when_tied() -> None:
    p = fair_value(_state(92.0, 1, 1))
    assert p.draw > 0.99


def test_leading_team_favoured_late() -> None:
    p = fair_value(_state(85.0, 1, 0))
    assert p.home > p.draw > p.away


def test_red_card_shifts_strong_model() -> None:
    params = ModelParams(mode="strong", version="strong-0.1.0")
    base = fair_value(_state(30.0, 0, 0), params)
    # away team down to 10 men -> home intensity up, away down -> home more likely
    carded = fair_value(_state(30.0, 0, 0, red_away=1), params)
    assert carded.home > base.home
    assert carded.away < base.away


def test_dixon_coles_increases_draw_mass_vs_independent() -> None:
    indep = ModelParams(rho=0.0)
    dc = ModelParams(rho=-0.08)
    s = _state(10.0, 0, 0)
    assert fair_value(s, dc).draw > fair_value(s, indep).draw


def test_negative_minute_rejected() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        _state(-1.0)
