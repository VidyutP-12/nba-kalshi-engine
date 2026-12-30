"""Tests for nba_kalshi.models.distributions."""

import math

import pytest

from nba_kalshi.models.distributions import dispersion_index
from nba_kalshi.models.distributions import poisson_pmf


def test_poisson_pmf_known_value():
    # P(X = 0) is e^(-mean)
    assert poisson_pmf(0, 2.0) == pytest.approx(math.exp(-2.0))


def test_poisson_probabilities_add_up_to_one():
    assert sum(poisson_pmf(k, 25.0) for k in range(100)) == pytest.approx(1.0)


def test_poisson_mean_is_the_mean():
    assert sum(k * poisson_pmf(k, 6.5) for k in range(60)) == pytest.approx(6.5)

def test_dispersion_index():
    assert dispersion_index([0, 4, 8]) == pytest.approx(4.0)
