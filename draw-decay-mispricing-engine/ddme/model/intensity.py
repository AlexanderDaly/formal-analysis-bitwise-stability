"""Remaining expected goals (Lambda_h, Lambda_a) for baseline and strong models.

DESIGN.md S3.5 / S4 / S5a. This is the only place that differs between the
baseline (pure clock decay) and the strong (state-aware) model; everything
downstream (convolution, outcome collapse) is shared. Microstructure features
(spread, liquidity, fees) deliberately never enter here.
"""

from __future__ import annotations

from ddme.models import MatchState, ModelParams, Period


def remaining_fraction(minute: float, t_total: float) -> float:
    """Fraction of regulation still to play, clamped to [0, 1]."""
    return max(0.0, min(1.0, (t_total - minute) / t_total))


def baseline_remaining_xg(state: MatchState, params: ModelParams) -> tuple[float, float]:
    """Flat-intensity remaining xG (DESIGN.md S4).

    Lambda = pre-match per-90 rate * remaining fraction. No live events. During
    halftime there is no play, so remaining fraction is unchanged but goal flow
    is zero until 2H resumes -- the fraction already encodes only remaining play
    minutes because `minute` is regulation-elapsed.
    """
    f = remaining_fraction(state.minute, params.t_total)
    return params.lambda_home0 * f, params.lambda_away0 * f


def _live_rate_blend(
    base_per90: float, live_xg: float | None, minute: float, weight: float
) -> float:
    """Blend pre-match per-90 rate with the observed live xG run-rate.

    Live run-rate = (xG so far) / (elapsed fraction of 90). Early in the match the
    live estimate is noisy, so the blend weight is scaled down by elapsed time.
    """
    if live_xg is None or minute <= 0:
        return base_per90
    elapsed_frac = min(1.0, minute / 90.0)
    if elapsed_frac <= 0:
        return base_per90
    live_per90 = live_xg / elapsed_frac
    # shrink the live weight when little time has elapsed (low confidence)
    w = weight * elapsed_frac
    return (1 - w) * base_per90 + w * live_per90


def strong_remaining_xg(state: MatchState, params: ModelParams) -> tuple[float, float]:
    """State-aware remaining xG (DESIGN.md S5a).

    Multiplicative adjustments on top of the baseline rate:
      - live xG blend (when available)
      - red cards (self down, opponent up)
      - game-state (leader eases, trailer pushes)
      - late-half phase uplift
    Kept small and interpretable to limit overfitting (DESIGN.md S5).
    """
    f = remaining_fraction(state.minute, params.t_total)

    rate_h = _live_rate_blend(
        params.lambda_home0, state.xg_home, state.minute, params.live_xg_weight
    )
    rate_a = _live_rate_blend(
        params.lambda_away0, state.xg_away, state.minute, params.live_xg_weight
    )

    # red cards
    if state.red_home > 0:
        rate_h *= params.redcard_self_mult ** state.red_home
        rate_a *= params.redcard_opp_mult ** state.red_home
    if state.red_away > 0:
        rate_a *= params.redcard_self_mult ** state.red_away
        rate_h *= params.redcard_opp_mult ** state.red_away

    # game-state: only meaningful when not tied
    d = state.score_home - state.score_away
    if d > 0:  # home leads
        rate_h *= params.leader_mult
        rate_a *= params.trailer_mult
    elif d < 0:  # away leads
        rate_a *= params.leader_mult
        rate_h *= params.trailer_mult

    # late-half phase uplift (last ~10 min of either half)
    in_late_half = (35.0 <= state.minute <= 45.0) or (80.0 <= state.minute)
    if in_late_half:
        rate_h *= params.phase_late_uplift
        rate_a *= params.phase_late_uplift

    return rate_h * f, rate_a * f


def remaining_xg(state: MatchState, params: ModelParams) -> tuple[float, float]:
    """Dispatch to baseline or strong remaining-xG per params.mode.

    Once the feed marks full time, no goals remain regardless of the fixed
    `t_total` prior: lock remaining xG to 0 so fair_value collapses onto the
    observed result instead of projecting phantom goals past the final whistle.
    """
    if state.period == Period.FULLTIME:
        return 0.0, 0.0
    if params.mode == "baseline":
        return baseline_remaining_xg(state, params)
    return strong_remaining_xg(state, params)
