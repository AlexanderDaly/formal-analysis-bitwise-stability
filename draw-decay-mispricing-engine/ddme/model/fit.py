"""Maximum-likelihood fitting of the Dixon-Coles model (DESIGN.md S3.2, Tier-1 #1).

Closes falsification criterion F4: a residual is only *market* mispricing if the
model is calibrated. That starts with fitting -- not guessing -- the scoring
rates and the low-score dependence `rho` from historical full-time scorelines.

Two entry points:
  * `fit_league_rates(scores)`   -> league-average (lambda_home, lambda_away, rho)
        for the no-team-identity case; plugs straight into ModelParams.
  * `fit_dixon_coles(matches)`   -> canonical per-team attack/defence ratings +
        home advantage + rho; derive per-match lambdas via `DixonColesFit.rates`.

Both maximise the Dixon-Coles log-likelihood (independent Poisson with the
low-score `tau` correction), optionally with exponential time-decay weighting of
older matches (Dixon & Coles 1997).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.stats import poisson

# rho is bounded: outside this range tau can go negative for plausible rates.
RHO_BOUNDS = (-0.2, 0.2)
_EPS = 1e-12


def _tau(hg: np.ndarray, ag: np.ndarray, lh: np.ndarray, la: np.ndarray, rho: float) -> np.ndarray:
    """Vectorised Dixon-Coles low-score correction for arrays of scores/rates."""
    t = np.ones_like(lh, dtype=float)
    m00 = (hg == 0) & (ag == 0)
    m01 = (hg == 0) & (ag == 1)
    m10 = (hg == 1) & (ag == 0)
    m11 = (hg == 1) & (ag == 1)
    t[m00] = 1.0 - lh[m00] * la[m00] * rho
    t[m01] = 1.0 + lh[m01] * rho
    t[m10] = 1.0 + la[m10] * rho
    t[m11] = 1.0 - rho
    return t


def _time_weights(ages_days: np.ndarray | None, half_life_days: float | None, n: int) -> np.ndarray:
    if ages_days is None or half_life_days is None:
        return np.ones(n)
    if half_life_days <= 0:
        raise ValueError("half_life_days must be > 0")
    ages = np.asarray(ages_days, float)
    if ages.shape != (n,):
        raise ValueError("ages_days must have one entry per match")
    xi = math.log(2.0) / float(half_life_days)
    return np.exp(-xi * ages)


def _validate_goals(arr: np.ndarray, what: str) -> np.ndarray:
    """Ensure goal counts are non-negative integers (no silent float truncation)."""
    a = np.asarray(arr, float)
    if np.any(a < 0) or not np.all(np.equal(a, np.floor(a))):
        raise ValueError(f"{what} must be non-negative integers")
    return a.astype(int)


def _neg_log_lik(hg, ag, lh, la, rho, weights) -> float:
    tau = np.clip(_tau(hg, ag, lh, la, rho), _EPS, None)
    ll = np.log(tau) + poisson.logpmf(hg, lh) + poisson.logpmf(ag, la)
    return float(-np.sum(weights * ll))


# --------------------------------------------------------------------------
# League-level fit (no team identity): directly usable as ModelParams anchors
# --------------------------------------------------------------------------
@dataclass
class LeagueFit:
    lambda_home: float
    lambda_away: float
    rho: float
    n_matches: int
    neg_log_lik: float

    def to_model_params(self, base=None):
        """Return a ModelParams anchored on the fitted rates (imported lazily)."""
        from ddme.models import ModelParams

        base = base or ModelParams()
        return base.model_copy(update={
            "lambda_home0": self.lambda_home,
            "lambda_away0": self.lambda_away,
            "rho": self.rho,
            "version": f"fitted-league-n{self.n_matches}",
        })


def fit_league_rates(
    scores: Sequence[tuple[int, int]],
    ages_days: Sequence[float] | None = None,
    half_life_days: float | None = None,
) -> LeagueFit:
    """Fit constant home/away scoring rates + rho from full-time scorelines.

    `scores` is a sequence of (home_goals, away_goals). Returns rates that can be
    dropped into ModelParams(lambda_home0=..., lambda_away0=..., rho=...).
    """
    if len(scores) < 5:
        raise ValueError("need at least 5 matches to fit league rates")
    arr = np.asarray(scores, float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("scores must be a sequence of (home_goals, away_goals)")
    arr = _validate_goals(arr, "scores")
    hg, ag = arr[:, 0], arr[:, 1]
    w = _time_weights(np.asarray(ages_days) if ages_days is not None else None,
                      half_life_days, len(scores))

    def nll(theta: np.ndarray) -> float:
        log_lh, log_la, rho = theta
        lh = np.full(len(hg), math.exp(log_lh))
        la = np.full(len(ag), math.exp(log_la))
        return _neg_log_lik(hg, ag, lh, la, rho, w)

    x0 = np.array([math.log(max(hg.mean(), 0.1)), math.log(max(ag.mean(), 0.1)), -0.05])
    res = minimize(nll, x0, method="L-BFGS-B",
                   bounds=[(-3, 3), (-3, 3), RHO_BOUNDS])
    if not res.success or not np.isfinite(res.fun):
        raise RuntimeError(f"fit_league_rates did not converge: {res.message}")
    log_lh, log_la, rho = res.x
    return LeagueFit(
        lambda_home=math.exp(log_lh),
        lambda_away=math.exp(log_la),
        rho=float(rho),
        n_matches=len(scores),
        neg_log_lik=float(res.fun),
    )


# --------------------------------------------------------------------------
# Canonical team-level Dixon-Coles fit
# --------------------------------------------------------------------------
@dataclass
class DixonColesFit:
    teams: list[str]
    attack: dict[str, float]
    defence: dict[str, float]
    home_adv: float
    rho: float
    n_matches: int
    neg_log_lik: float

    def rates(self, home: str, away: str) -> tuple[float, float]:
        """Per-match (lambda_home, lambda_away) for a fixture between two teams."""
        lam_h = math.exp(self.attack[home] - self.defence[away] + self.home_adv)
        lam_a = math.exp(self.attack[away] - self.defence[home])
        return lam_h, lam_a


def fit_dixon_coles(
    matches: Sequence[tuple[str, str, int, int]],
    ages_days: Sequence[float] | None = None,
    half_life_days: float | None = None,
) -> DixonColesFit:
    """Fit per-team attack/defence + home advantage + rho.

    `matches` is a sequence of (home_team, away_team, home_goals, away_goals).
    Identifiability: attack ratings are constrained to sum to zero (the last
    team's attack is derived from the rest).
    """
    teams = sorted({m[0] for m in matches} | {m[1] for m in matches})
    n = len(teams)
    if n < 2 or len(matches) < n:
        raise ValueError("need >=2 teams and at least one match per team to fit")
    idx = {t: i for i, t in enumerate(teams)}

    home_i = np.array([idx[m[0]] for m in matches])
    away_i = np.array([idx[m[1]] for m in matches])
    hg = _validate_goals([m[2] for m in matches], "match home goals")
    ag = _validate_goals([m[3] for m in matches], "match away goals")
    w = _time_weights(np.asarray(ages_days) if ages_days is not None else None,
                      half_life_days, len(matches))

    # params: attack[0..n-2] (last derived), defence[0..n-1], home_adv, rho
    n_att = n - 1

    def unpack(theta: np.ndarray):
        att_free = theta[:n_att]
        attack = np.concatenate([att_free, [-att_free.sum()]])  # sum-to-zero
        defence = theta[n_att:n_att + n]
        home_adv = theta[-2]
        rho = theta[-1]
        return attack, defence, home_adv, rho

    def nll(theta: np.ndarray) -> float:
        attack, defence, home_adv, rho = unpack(theta)
        lh = np.exp(attack[home_i] - defence[away_i] + home_adv)
        la = np.exp(attack[away_i] - defence[home_i])
        return _neg_log_lik(hg, ag, lh, la, rho, w)

    x0 = np.concatenate([np.zeros(n_att), np.zeros(n), [0.25, -0.05]])
    bounds = [(-3, 3)] * n_att + [(-3, 3)] * n + [(-1, 1), RHO_BOUNDS]
    res = minimize(nll, x0, method="L-BFGS-B", bounds=bounds)
    if not res.success or not np.isfinite(res.fun):
        raise RuntimeError(f"fit_dixon_coles did not converge: {res.message}")
    attack, defence, home_adv, rho = unpack(res.x)
    return DixonColesFit(
        teams=teams,
        attack={t: float(attack[i]) for t, i in idx.items()},
        defence={t: float(defence[i]) for t, i in idx.items()},
        home_adv=float(home_adv),
        rho=float(rho),
        n_matches=len(matches),
        neg_log_lik=float(res.fun),
    )
