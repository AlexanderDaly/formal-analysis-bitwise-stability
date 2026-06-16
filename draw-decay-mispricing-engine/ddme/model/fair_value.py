"""Public fair-value entry point (DESIGN.md S3.6 / pseudocode 16a).

Ties the layers together:
  state -> remaining xG (baseline|strong) -> joint goal pmf -> Dixon-Coles
        -> outcome probabilities (HOME/DRAW/AWAY).

Returns a Probs object. Microstructure (spread/fees/slippage/liquidity) is NOT
handled here -- by design the output is a pure outcome estimate so the residual
(p_hat - market mid) is attributable to the market, not to our cost model.
"""

from __future__ import annotations

from pydantic import BaseModel

from ddme.model.dixon_coles import apply_dixon_coles
from ddme.model.intensity import remaining_xg
from ddme.model.poisson import joint_goal_pmf, outcome_probs_from_joint
from ddme.models import Contract, MatchState, ModelParams


class Probs(BaseModel):
    """Model probabilities for the three regular-time outcomes (sum ~= 1)."""

    home: float
    draw: float
    away: float
    lambda_home: float
    lambda_away: float
    model_version: str

    def get(self, contract: Contract) -> float:
        try:
            return {"HOME": self.home, "DRAW": self.draw, "AWAY": self.away}[contract]
        except KeyError:
            raise ValueError(f"contract must be HOME|DRAW|AWAY, got {contract!r}")


def fair_value(state: MatchState, params: ModelParams | None = None) -> Probs:
    """Compute live fair-value probabilities for HOME / DRAW / AWAY."""
    params = params or ModelParams()

    lam_h, lam_a = remaining_xg(state, params)

    joint = joint_goal_pmf(lam_h, lam_a, jmax=params.jmax)
    joint = apply_dixon_coles(
        joint, state.score_home, state.score_away, lam_h, lam_a, params.rho
    )

    p_home, p_draw, p_away = outcome_probs_from_joint(
        joint, state.score_home, state.score_away
    )

    return Probs(
        home=p_home,
        draw=p_draw,
        away=p_away,
        lambda_home=lam_h,
        lambda_away=lam_a,
        model_version=params.version,
    )
