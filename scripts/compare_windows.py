"""Which recent average predicts a player's next game best?

Usage (from the project root, venv active):
    python scripts/compare_windows.py
    python scripts/compare_windows.py --stat reb --season 2026-27

This is a small walk-forward test. For every game, each method may only use
the games BEFORE it, makes a prediction, and is then scored on what really
happened. That is what using the model live would feel like, so there is no
data leakage.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from itertools import groupby

from nba_kalshi.config import load_settings
from nba_kalshi.evaluation.metrics import mean_absolute_error
from nba_kalshi.features.player import recent_average
from nba_kalshi.storage.db import connect

MIN_GAMES = 20      # wait until every method has enough history to be compared fairly
MIN_MINUTES = 20.0  # only regular players; Kalshi does not list the end of the bench
STREAK = 5.0        # "hot" = last 10 at least this far above the season average

# Each method picks which past games to average. Games are oldest first, so
# history[-10:] means "the last 10".
METHODS = {
    "last game": lambda history: history[-1:],
    "last 5": lambda history: history[-5:],
    "last 10": lambda history: history[-10:],
    "last 20": lambda history: history[-20:],
    "whole season": lambda history: history,
}


def collect_predictions(rows: list, stat: str) -> tuple[list[float], dict[str, list[float]]]:
    """Walk through every player's season. Rows must be sorted by player, then date."""
    actual: list[float] = []
    predicted: dict[str, list[float]] = {name: [] for name in METHODS}
    for _, player_rows in groupby(rows, key=lambda row: row["player_id"]):
        games = list(player_rows)
        for i in range(MIN_GAMES, len(games)):
            history = games[:i]  # everything before game i, and nothing else
            if recent_average(history, "minutes") < MIN_MINUTES:
                continue
            actual.append(games[i][stat])
            for name, choose in METHODS.items():
                predicted[name].append(recent_average(choose(history), stat))
    return actual, predicted


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stat", choices=("pts", "reb", "ast"), default="pts")
    parser.add_argument("--season", default="2025-26")
    args = parser.parse_args(argv)

    conn = connect(load_settings().db_path)
    rows = conn.execute(
        "SELECT * FROM player_game_logs WHERE season = ? ORDER BY player_id, game_date, game_id", (args.season,)
    ).fetchall()
    conn.close()
    actual, predicted = collect_predictions(rows, args.stat)
    if not actual:
        print(f"No players with more than {MIN_GAMES} games in {args.season}.")
        return 1

    print(f"{args.stat}, {args.season}: {len(actual):,} predictions\n")
    print(f"{'method':<14}average miss")
    for name, values in predicted.items():
        print(f"{name:<14}{mean_absolute_error(actual, values):.2f}")

    hot = [
        (a, last10, season)
        for a, last10, season in zip(actual, predicted["last 10"], predicted["whole season"])
        if last10 - season >= STREAK
    ]
    if hot:
        after, last10, season = (statistics.mean(column) for column in zip(*hot))
        print(f"\nHot streaks (last 10 at least {STREAK:.0f} above season average): {len(hot)} cases")
        print(f"  season average    {season:.1f}")
        print(f"  last 10 average   {last10:.1f}")
        print(f"  the next game     {after:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
