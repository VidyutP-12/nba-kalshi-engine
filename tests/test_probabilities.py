"""Tests for the probability model, its scores, and name matching."""

import numpy as np
import pandas as pd
import pytest

from nba_kalshi.evaluation.metrics import brier_score, calibration_table
from nba_kalshi.markets.names import name_key
from nba_kalshi.models.distributions import negative_binomial_pmf, poisson_pmf, prob_at_least
from nba_kalshi.models.stat_model import StatModel


class TestNegativeBinomial:
    def test_adds_up_to_one_with_the_right_mean_and_variance(self):
        mean, r = 21.0, 6.05  # Cooper Flagg's points, 2025-26
        pmf = [negative_binomial_pmf(k, mean, r) for k in range(400)]
        assert sum(pmf) == pytest.approx(1.0)
        assert sum(k * p for k, p in enumerate(pmf)) == pytest.approx(mean)
        assert sum((k - mean) ** 2 * p for k, p in enumerate(pmf)) == pytest.approx(mean + mean**2 / r)

    def test_huge_r_is_poisson(self):
        assert negative_binomial_pmf(20, 21.0, 1e7) == pytest.approx(poisson_pmf(20, 21.0), rel=1e-4)

    def test_prob_at_least(self):
        assert prob_at_least(0, 21.0, 6.0) == pytest.approx(1.0)
        assert prob_at_least(1, 2.0) == pytest.approx(1 - np.exp(-2.0))
        assert prob_at_least(35, 21.0, 6.05) > prob_at_least(35, 21.0)  # fatter tail than Poisson


def test_model_recovers_mean_and_spread():
    rng = np.random.default_rng(0)
    x = rng.uniform(10, 30, 20_000)
    p = 1 / 2.5  # this makes the variance 2.5 times the mean
    train = pd.DataFrame({"x": x, "pts": rng.negative_binomial(x * p / (1 - p), p)})
    model = StatModel.fit("pts", train, ["x"])
    assert model.predict_mean(pd.DataFrame({"x": [20.0]}))[0] == pytest.approx(20, abs=0.5)
    a, b = model.variance_line
    assert a + 20 * b == pytest.approx(50, rel=0.05)
    assert model.r_at(20) == pytest.approx(20**2 / 30, rel=0.1)


def test_brier_score():
    assert brier_score([1.0, 0.0], [1, 0]) == 0
    assert brier_score([0.5, 0.5], [1, 0]) == pytest.approx(0.25)


def test_calibration_table_groups_and_handles_certainty():
    table = calibration_table([0.12, 0.18, 1.0], [0, 1, 1])
    assert table == [(pytest.approx(0.15), 0.5, 2), (1.0, 1, 1)]


def test_name_key_matches_both_spellings():
    assert name_key("Nikola Jokić") == name_key("Nikola Jokic")
    assert name_key("Bobby Portis Jr.") == name_key("Bobby Portis")
    assert name_key("De'Aaron Fox") == name_key("DeAaron Fox")
