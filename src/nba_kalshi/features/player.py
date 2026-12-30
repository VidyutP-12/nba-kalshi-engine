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