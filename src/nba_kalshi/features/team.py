"""Team-level numbers: possessions, and later pace and defensive rating.

Why possessions?
    A possession is one turn with the ball. Fast teams play more of them, so
    everyone in the game gets more chances to score, rebound and assist.
    Dividing by possessions lets us compare a fast team with a slow one.
"""

from __future__ import annotations


def estimate_possessions(fga: int, fta: int, oreb: int, tov: int) -> float:
    """Estimate how many possessions a team used in one game.

    The box score does not count possessions, so we work them out from how
    possessions end:
        + fga          a shot attempt usually ends a possession
        + 0.44 * fta   about 44% of free throws end one (many come in pairs, or after a made basket)
        + tov          a turnover ends one
        - oreb         an offensive rebound keeps the same possession going

    Example: fga=88, fta=20, oreb=10, tov=13 -> 99.8
    """
    return fga + 0.44 * fta + tov - oreb

def defensive_rating(opp_pts: int, opp_possessions: float) -> float:
    """Points allowed per 100 opponent possessions. Lower is better defense."""
    return opp_pts / opp_possessions * 100