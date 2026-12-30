"""Player-level features, built only from games before the prediction date."""

from __future__ import annotations

import statistics


def recent_average(games: list, stat: str) -> float | None:
    """Average of one stat over a list of games, or None if there are no games.

    ``stat`` is a column name such as 'pts', so ``game[stat]`` reads that number.
    """
    if not games:
        return None
    values = [game[stat] for game in games]
    return statistics.mean(values)

def blended_average(recent: float, season: float, weight: float) -> float:
    """Mix two averages. weight=1 trusts only recent games, weight=0 only the season."""
    return weight * recent + (1 - weight) * season
