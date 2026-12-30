"""Race machine learning against our simple model, week by week through this season.

Usage (from the project root, venv active):
    python -m pip install -r requirements-ml.txt
    python scripts/ingest_nba.py --seasons 2022-23 2023-24 2024-25    # optional: more history
    python scripts/compare_models.py

Every model trains only on games before each week, as in scripts/backtest.py.
THE RULE: a new model replaces the simple one only if the whole 95% range of the
difference is below zero, and the gain is big enough to be worth the complexity.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from datetime import date

import pandas as pd

from nba_kalshi.config import load_settings
from nba_kalshi.data.nba_stats import season_for_date
from nba_kalshi.evaluation.metrics import bootstrap_by_group
from nba_kalshi.features.builder import build_features, load_tables
from nba_kalshi.forecasting import training_rows
from nba_kalshi.models.stat_model import StatModel, feature_columns
from nba_kalshi.models.tree_model import TreeStatModel
from nba_kalshi.storage.db import connect, players_ruled_out

THRESHOLDS = {"pts": (10, 15, 20, 25, 30, 35), "reb": (4, 6, 8, 10, 12), "ast": (2, 4, 6, 8, 10)}


def main() -> int:
    season = season_for_date(date.today())
    conn = connect(load_settings().db_path)
    players, teams = load_tables(conn)
    games = players.loc[players["season"] == season, ["game_id", "game_date"]].drop_duplicates()
    ruled_out = {}
    for game_id, day in games.itertuples(index=False):
        reported = players_ruled_out(conn, day, f"{day}T17:00")
        if reported is not None:
            ruled_out[game_id] = reported
    conn.close()
    table = build_features(players, teams, ruled_out)
    table = table.dropna(subset=[c for stat in THRESHOLDS for c in feature_columns(stat)])
    test = table[(table["season"] == season) & (table["games_before"] >= 10) & (table["minutes_season"] >= 20)]
    days = pd.to_datetime(test["game_date"])
    weeks = (days - pd.to_timedelta(days.dt.weekday, unit="D")).dt.date

    available = table["season"].nunique()
    models = {"simple, 2 seasons": (StatModel, 2), "with trees, 2 seasons": (TreeStatModel, 2)}
    if available > 2:
        models[f"simple, {available} seasons"] = (StatModel, available)
        models[f"with trees, {available} seasons"] = (TreeStatModel, available)
    print(f"Seasons in the database: {', '.join(sorted(table['season'].unique()))}")

    errors, game_ids = defaultdict(list), defaultdict(list)
    for monday, week in test.groupby(weeks):
        for stat, thresholds in THRESHOLDS.items():
            game_ids[stat] += [g for g in week["game_id"] for _ in thresholds]
            for name, (kind, seasons) in models.items():
                model = kind.fit(stat, training_rows(table, monday.isoformat(), seasons))
                errors[stat, name] += [
                    (model.prob_at_least(k, mean) - (actual >= k)) ** 2
                    for mean, actual in zip(model.predict_mean(week), week[stat]) for k in thresholds
                ]

    baseline = next(iter(models))
    print(f"{len(test):,} player games this season. 'Difference' is against '{baseline}': below zero is better.\n")
    print(f"{'stat':<5} {'model':<23} {'Brier':>7} {'difference':>11}   95% range")
    for stat in THRESHOLDS:
        for name in models:
            values = errors[stat, name]
            line = f"{stat:<5} {name:<23} {sum(values) / len(values):>7.4f}"
            if name != baseline:
                gaps = [new - old for new, old in zip(values, errors[stat, baseline])]
                difference, low, high = bootstrap_by_group(gaps, game_ids[stat])
                line += f" {difference:>+11.5f}   {low:+.5f} to {high:+.5f}"
            print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
