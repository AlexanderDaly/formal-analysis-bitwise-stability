"""Synthetic match + market generator (DESIGN.md Day 3 fallback data).

IMPORTANT: this is a TEST FIXTURE, not evidence. It deliberately injects a
market lag so the pipeline has a known ground truth to detect: the "true" draw
probability decays mechanically, and the market mid follows it with an
exponential lag, catching up at halftime (the HT repricing spike). A positive
residual here proves the PLUMBING works -- it says nothing about real markets.

Mechanics:
  - per-match true scoring rates drawn around the model defaults (adds realistic
    model error on top of the lag);
  - goals simulated as Poisson processes; score evolves over time;
  - true fair value computed with the TRUE rates;
  - market mid = exponentially-lagged true draw prob, snapped to truth at HT;
  - DRAW book quoted around the (lagged) mid with a fixed spread + depth;
  - settlement = final regular-time score state.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ddme.eventlog.writer import EventLogWriter
from ddme.model.fair_value import fair_value
from ddme.models import MatchState, ModelParams, Period

TICK_S = 10.0          # generator cadence (wall-clock == match seconds here)
MATCH_SECONDS = 90 * 60
HT_START_MIN = 45.0
HT_TICKS = 6           # number of halftime ticks (market catches up here)
SPREAD = 0.04
DEPTH = 500.0
LAG_HALFLIFE_S = 150.0  # market repricing lag


def _sample_goal_times(rng: np.random.Generator, rate_per90: float) -> list[float]:
    n = rng.poisson(rate_per90)
    return sorted(float(rng.uniform(0, 90)) for _ in range(int(n)))


def generate_match(
    path: str | Path,
    event_id: str,
    seed: int,
    base_params: ModelParams | None = None,
) -> str:
    """Write one synthetic match event log; return the settled outcome."""
    base = base_params or ModelParams()
    rng = np.random.default_rng(seed)

    # per-match true rates (model error: model uses fixed defaults)
    true_h = max(0.2, base.lambda_home0 * rng.lognormal(0, 0.25))
    true_a = max(0.2, base.lambda_away0 * rng.lognormal(0, 0.25))
    true_params = ModelParams(lambda_home0=true_h, lambda_away0=true_a, rho=base.rho)

    home_goals = _sample_goal_times(rng, true_h)
    away_goals = _sample_goal_times(rng, true_a)

    def score_at(minute: float) -> tuple[int, int]:
        return (sum(g <= minute for g in home_goals),
                sum(g <= minute for g in away_goals))

    alpha = 1.0 - math.exp(-TICK_S / LAG_HALFLIFE_S)
    mkt_draw = None
    prev_score = (0, 0)

    writer = EventLogWriter(path)
    ts = 0.0
    minute = 0.0
    step_min = TICK_S / 60.0

    def true_draw(minute: float, sh: int, sa: int) -> float:
        st = MatchState(event_id=event_id, minute=minute, score_home=sh, score_away=sa)
        return fair_value(st, true_params).draw

    while minute < 90.0:
        # halftime phase: pause clock, market snaps to truth (repricing spike)
        at_ht = HT_START_MIN <= minute < HT_START_MIN + 0.001
        sh, sa = score_at(minute)
        tdraw = true_draw(minute, sh, sa)
        if mkt_draw is None:
            mkt_draw = tdraw
        mkt_draw += alpha * (tdraw - mkt_draw) + float(rng.normal(0, 0.004))
        mkt_draw = min(0.97, max(0.03, mkt_draw))

        discrete = (sh, sa) != prev_score
        prev_score = (sh, sa)
        period = Period.FIRST_HALF if minute < 45 else Period.SECOND_HALF

        _emit(writer, ts, minute, period, sh, sa, mkt_draw, discrete,
              is_ht=False, active=True)

        # insert HT block when crossing 45'
        if abs(minute - HT_START_MIN) < step_min and minute < HT_START_MIN:
            pass  # handled below after the loop body via explicit HT injection
        ts += TICK_S
        minute += step_min

        # inject halftime once we reach 45'
        if minute >= HT_START_MIN and (minute - step_min) < HT_START_MIN:
            sh, sa = score_at(HT_START_MIN)
            tdraw = true_draw(HT_START_MIN, sh, sa)
            mkt_draw = tdraw  # snap to truth: the repricing spike
            for _ in range(HT_TICKS):
                _emit(writer, ts, HT_START_MIN, Period.HALFTIME, sh, sa, mkt_draw,
                      discrete=False, is_ht=True, active=False)
                ts += TICK_S

    sh, sa = score_at(90.0)
    outcome = "DRAW" if sh == sa else ("HOME" if sh > sa else "AWAY")
    writer.append(ts, "settlement", {"outcome": outcome})
    writer.close()
    return outcome


def _emit(writer, ts, minute, period, sh, sa, mkt_draw, discrete, is_ht, active):
    writer.append(ts, "game_state", {
        "minute": round(minute, 3),
        "period": period.value,
        "score_home": sh, "score_away": sa,
        "is_halftime": is_ht, "is_active_play": active,
        "discrete_event": discrete,
    })
    bid = round(max(0.01, mkt_draw - SPREAD / 2), 4)
    ask = round(min(0.99, mkt_draw + SPREAD / 2), 4)
    writer.append(ts, "book", {
        "contract": "DRAW", "bid": bid, "ask": ask,
        "bid_size": DEPTH, "ask_size": DEPTH,
    })


def generate_dataset(out_dir: str | Path, n_matches: int = 40, seed: int = 0) -> dict[str, str]:
    """Generate `n_matches` logs; return {event_id: outcome}."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    outcomes: dict[str, str] = {}
    for i in range(n_matches):
        eid = f"match_{i:03d}"
        outcomes[eid] = generate_match(out / f"{eid}.ndjson", eid, seed=seed + i)
    return outcomes
