"""Dixon-Coles fitting: parameter recovery + sanity (DESIGN.md S3.2)."""

from __future__ import annotations

import numpy as np

from ddme.model.fit import fit_dixon_coles, fit_league_rates


def _poisson_scores(rng, lh, la, n):
    return list(zip(rng.poisson(lh, n).tolist(), rng.poisson(la, n).tolist()))


def test_league_rate_recovery():
    rng = np.random.default_rng(0)
    scores = _poisson_scores(rng, 1.7, 1.05, 4000)
    fit = fit_league_rates(scores)
    assert abs(fit.lambda_home - 1.7) < 0.1
    assert abs(fit.lambda_away - 1.05) < 0.1
    # independent Poisson data -> rho should sit near 0
    assert abs(fit.rho) < 0.05


def test_league_to_model_params():
    rng = np.random.default_rng(1)
    fit = fit_league_rates(_poisson_scores(rng, 1.4, 1.2, 1000))
    params = fit.to_model_params()
    assert abs(params.lambda_home0 - fit.lambda_home) < 1e-9
    assert params.version.startswith("fitted-league")


def test_too_few_matches_raises():
    import pytest

    with pytest.raises(ValueError):
        fit_league_rates([(1, 0), (0, 0)])


def test_non_integer_goals_rejected():
    import pytest

    with pytest.raises(ValueError):
        fit_league_rates([(1.9, 0), (0, 1), (2, 2), (1, 1), (0, 0), (3, 1)])


def test_bad_time_decay_rejected():
    import pytest

    scores = [(1, 0), (0, 1), (2, 2), (1, 1), (0, 0), (3, 1)]
    with pytest.raises(ValueError):
        fit_league_rates(scores, ages_days=[1, 2, 3, 4, 5, 6], half_life_days=0)
    with pytest.raises(ValueError):
        fit_league_rates(scores, ages_days=[1, 2], half_life_days=30)  # wrong length


def test_team_fit_ranks_strong_above_weak():
    rng = np.random.default_rng(2)
    # STRONG scores a lot and concedes little; WEAK the reverse; MID in between.
    rates = {
        ("STRONG", "WEAK"): (2.6, 0.5),
        ("WEAK", "STRONG"): (0.5, 2.6),
        ("STRONG", "MID"): (2.0, 0.8),
        ("MID", "STRONG"): (0.8, 2.0),
        ("MID", "WEAK"): (1.8, 0.7),
        ("WEAK", "MID"): (0.7, 1.8),
    }
    matches = []
    for _ in range(300):
        for (h, a), (lh, la) in rates.items():
            matches.append((h, a, int(rng.poisson(lh)), int(rng.poisson(la))))
    fit = fit_dixon_coles(matches)
    assert fit.attack["STRONG"] > fit.attack["MID"] > fit.attack["WEAK"]
    # STRONG concedes least -> highest defence rating (defence is subtracted)
    assert fit.defence["STRONG"] > fit.defence["WEAK"]
    # home advantage should be positive in a balanced home/away schedule... here
    # the schedule isn't symmetric, but rates() must yield sane positive lambdas.
    lh, la = fit.rates("STRONG", "WEAK")
    assert lh > la > 0
