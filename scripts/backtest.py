"""Walk-forward backtest: live through this season one week at a time.

Usage (from the project root, venv active):
    python scripts/backtest.py

Each Monday it trains on every game before that day, then forecasts the week.
That is how the model would really have been used, so it never trains on the
future. "history" is the simple rival: how often the player reached the number
in his earlier games this season. The injury report is the 5 PM one.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from datetime import date, timedelta

import pandas as pd

from nba_kalshi.config import load_settings
from nba_kalshi.data.nba_stats import season_for_date
from nba_kalshi.evaluation.metrics import bootstrap_by_group, brier_score
from nba_kalshi.features.builder import build_features, load_tables
from nba_kalshi.forecasting import training_rows
from nba_kalshi.models.stat_model import StatModel, feature_columns
from nba_kalshi.storage.db import connect, players_ruled_out

# Typical Kalshi thresholds.
THRESHOLDS = {"pts": (10, 15, 20, 25, 30, 35), "reb": (4, 6, 8, 10, 12), "ast": (2, 4, 6, 8, 10)}
MIN_GAMES, MIN_MINUTES = 10, 20  # which players we forecast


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
    print(f"Season {season}: injury report available for {len(ruled_out)} of {len(games)} games "
          "(the others use who actually played, which is hindsight)")

    table = build_features(players, teams, ruled_out)
    table = table.dropna(subset=[c for stat in THRESHOLDS for c in feature_columns(stat)])
    results = {key: list(rows.itertuples(index=False)) for key, rows in
               table[["season", "player_id", "game_date", *THRESHOLDS]].groupby(["season", "player_id"])}
    test = table[(table["season"] == season) & (table["games_before"] >= MIN_GAMES)
                 & (table["minutes_season"] >= MIN_MINUTES)]
    days = pd.to_datetime(test["game_date"])
    weeks = (days - pd.to_timedelta(days.dt.weekday, unit="D")).dt.date

    rows = defaultdict(list)  # (stat, month) -> (game, ours, history, happened)
    for monday, week in test.groupby(weeks):
        train = training_rows(table, monday.isoformat())
        for stat, thresholds in THRESHOLDS.items():
            model = StatModel.fit(stat, train)
            for mean, game in zip(model.predict_mean(week), week.itertuples(index=False)):
                earlier = [getattr(g, stat) for g in results[season, game.player_id] if g.game_date < game.game_date]
                if not earlier:
                    continue
                for k in thresholds:
                    history = sum(v >= k for v in earlier) / len(earlier)
                    rows[stat, game.game_date[:7]].append(
                        (game.game_id, model.prob_at_least(k, mean), history, int(getattr(game, stat) >= k)))

    print("\nBrier score (lower is better). 'Difference' is ours minus history: below zero means we were better.")
    print(f"{'stat':<5} {'month':<8} {'games':>5} {'ours':>7} {'history':>8} {'difference':>11}   95% range")
    for stat in THRESHOLDS:
        months = sorted(month for s, month in rows if s == stat)
        for month in (*months, "all"):
            data = [r for m in months if month in (m, "all") for r in rows[stat, m]]
            game_ids, ours, history, happened = zip(*data)
            gaps = [(o - w) ** 2 - (h - w) ** 2 for o, h, w in zip(ours, history, happened)]
            difference, low, high = bootstrap_by_group(gaps, game_ids)
            print(f"{stat:<5} {month:<8} {len(set(game_ids)):>5} {brier_score(ours, happened):>7.4f} "
                  f"{brier_score(history, happened):>8.4f} {difference:>+11.4f}   {low:+.4f} to {high:+.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
