"""Are our probabilities any good? Train on 2025-26, score on unseen 2026-27 games.

Usage (from the project root, venv active):
    python scripts/evaluate_probabilities.py

For every game and every threshold (like "20+ points") three methods give a
probability:
    history    how often he reached it in his earlier games this season
    Poisson    our predicted mean, with a Poisson spread
    neg. bin.  the same mean, with a negative binomial spread

Who is missing comes from the 5 PM injury report, where we have saved one.
"""

from __future__ import annotations

import sys

import pandas as pd

from nba_kalshi.config import load_settings
from nba_kalshi.evaluation.metrics import brier_score, calibration_table
from nba_kalshi.features.builder import build_features, load_tables
from nba_kalshi.models.distributions import prob_at_least
from nba_kalshi.models.stat_model import StatModel, feature_columns
from nba_kalshi.storage.db import connect, players_ruled_out

# Typical Kalshi thresholds.
THRESHOLDS = {"pts": (10, 15, 20, 25, 30, 35), "reb": (4, 6, 8, 10, 12), "ast": (2, 4, 6, 8, 10)}


def earlier_results(table: pd.DataFrame, stat: str) -> pd.Series:
    """For each row, the list of the player's results earlier that season."""
    lists = pd.Series(index=table.index, dtype=object)
    for _, games in table.groupby(["season", "player_id"]):
        values = games[stat].tolist()
        for position, index in enumerate(games.index):
            lists.at[index] = values[:position]
    return lists


def main() -> int:
    conn = connect(load_settings().db_path)
    players, teams = load_tables(conn)
    ruled_out = {}
    games = players.loc[players["season"] == "2026-27", ["game_id", "game_date"]].drop_duplicates()
    for game_id, day in games.itertuples(index=False):
        reported = players_ruled_out(conn, day, f"{day}T17:00")
        if reported is not None:
            ruled_out[game_id] = reported
    conn.close()
    print(f"Injury report used for {len(ruled_out)} of {len(games)} test games "
          "(the rest use who actually played, which is hindsight)")
    table = build_features(players, teams, ruled_out)

    for stat, thresholds in THRESHOLDS.items():
        table["earlier"] = earlier_results(table, stat)
        data = table[(table["games_before"] >= 20) & (table["minutes_season"] >= 20)]
        data = data.dropna(subset=feature_columns(stat))
        train, test = data[data["season"] == "2025-26"], data[data["season"] == "2026-27"]
        model = StatModel.fit(stat, train)

        predictions: dict[str, list[float]] = {"history": [], "Poisson": [], "neg. bin.": []}
        outcomes: list[int] = []
        for mean, actual, earlier in zip(model.predict_mean(test), test[stat], test["earlier"]):
            for k in thresholds:
                predictions["history"].append(sum(v >= k for v in earlier) / len(earlier))
                predictions["Poisson"].append(prob_at_least(k, mean))
                predictions["neg. bin."].append(model.prob_at_least(k, mean))
                outcomes.append(int(actual >= k))

        a, b = model.variance_line
        print(f"\n{stat}: {len(test):,} games, {len(outcomes):,} yes/no questions, variance = {a:.1f} + {b:.2f} x mean")
        print("  Brier score (lower is better)")
        for name, values in predictions.items():
            print(f"    {name:<10} {brier_score(values, outcomes):.4f}")
        print("  Calibration of the negative binomial")
        print("    we said   it happened   questions")
        for said, happened, count in calibration_table(predictions["neg. bin."], outcomes):
            print(f"    {said:>6.0%}   {happened:>11.0%}   {count:>9,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
