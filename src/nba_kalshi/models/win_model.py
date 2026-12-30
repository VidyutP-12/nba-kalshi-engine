"""How likely is each team to win, before and during the game?

The home team's final lead is roughly normal: today's lead, plus what we expected of
the rest of the game, plus luck. The luck shrinks with the square root of the time left,
so a 10-point lead means little early on and nearly everything with two minutes to go.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import pandas as pd

REGULATION = 2880
# Fitted on 3,690 games (2022-23 to 2024-25) and checked on 1,230 games of 2025-26.
PULL, LUCK = 1.62, 20.2
HOME_EDGE, LEARNING_RATE, SUMMER = 2.3, 0.06, 0.6
_NORMAL = NormalDist()


def home_win_probability(lead: float, seconds_left: float, expected_margin: float) -> float:
    """``lead`` is home minus away right now, ``expected_margin`` the same before the game."""
    share = min(max(seconds_left, 1.0) / REGULATION, 1.0)
    return _NORMAL.cdf((lead + PULL * expected_margin * share) / (LUCK * math.sqrt(share)))


def margin_from_price(probability: float) -> float:
    """Turn a pregame price into the margin it implies, so Kalshi's own view can be used."""
    return _NORMAL.inv_cdf(min(max(probability, 0.01), 0.99)) * LUCK / PULL


def rate_teams(teams: pd.DataFrame) -> tuple[dict[str, float], dict[str, float]]:
    """Go through every game in order, updating how many points better than average each team is.

    Returns the ratings after the last game, and the home margin expected BEFORE each game (by game_id).
    """
    ratings: dict[str, float] = {}
    before: dict[str, float] = {}
    season = None
    for game_id, game in teams.sort_values(["game_date", "game_id", "is_home"]).groupby("game_id", sort=False):
        if game["is_home"].tolist() != [0, 1]:
            continue  # neutral court
        away, home = game.to_dict("records")
        if home["season"] != season:
            season, ratings = home["season"], {team: SUMMER * r for team, r in ratings.items()}
        expected = before[game_id] = expected_margin(ratings, home["team_abbr"], away["team_abbr"])
        change = LEARNING_RATE * (min(max(home["pts"] - away["pts"], -25), 25) - expected)
        ratings[home["team_abbr"]] = ratings.get(home["team_abbr"], 0.0) + change
        ratings[away["team_abbr"]] = ratings.get(away["team_abbr"], 0.0) - change
    return ratings, before


def expected_margin(ratings: dict[str, float], home: str, away: str) -> float:
    return ratings.get(home, 0.0) - ratings.get(away, 0.0) + HOME_EDGE
