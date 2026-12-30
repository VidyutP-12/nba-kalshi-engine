import pytest

from nba_kalshi.features.team import defensive_rating, estimate_possessions


def test_estimate_possessions():
    assert estimate_possessions(fga=88, fta=20, oreb=10, tov=13) == pytest.approx(99.8)


def test_defensive_rating():
    assert defensive_rating(opp_pts=110, opp_possessions=100) == pytest.approx(110)

