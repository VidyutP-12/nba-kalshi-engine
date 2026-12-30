"""Walk-forward backtest: live through a season one week at a time.

Each Monday the model trains on every game before that day, then forecasts the
week. That is how it would really have been used, so it never trains on the future.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

import pandas as pd

from nba_kalshi.features.builder import build_features, load_tables
from nba_kalshi.forecasting import training_rows
from nba_kalshi.models.stat_model import StatModel, feature_columns
from nba_kalshi.storage.db import players_ruled_out

# Typical Kalshi thresholds.
THRESHOLDS = {"pts": (10, 15, 20, 25, 30, 35), "reb": (4, 6, 8, 10, 12), "ast": (2, 4, 6, 8, 10)}
MIN_GAMES, MIN_MINUTES = 10, 20  # which players we forecast


@dataclass(frozen=True)
class Backtest:
    games: list[dict]  # one per player game and stat: the predicted mean, our variance, the actual result
    questions: list[dict]  # one per threshold: our probability, the simple rival's, what happened


def season_table(conn: sqlite3.Connection, season: str) -> tuple[pd.DataFrame, int, int]:
    """The feature table, using the 5 PM injury report for ``season``.

    Also returns how many of that season's games had a report, and how many there are.
    Games without one use who actually played, which is hindsight.
    """
    players, teams = load_tables(conn)
    games = players.loc[players["season"] == season, ["game_id", "game_date"]].drop_duplicates()
    ruled_out = {}
    for game_id, day in games.itertuples(index=False):
        reported = players_ruled_out(conn, day, f"{day}T17:00")
        if reported is not None:
            ruled_out[game_id] = reported
    table = build_features(players, teams, ruled_out)
    needed = [column for stat in THRESHOLDS for column in feature_columns(stat)]
    return table.dropna(subset=needed), len(ruled_out), len(games)


def walk_forward(table: pd.DataFrame, season: str) -> Backtest:
    """Forecast every week of ``season``, training only on earlier games.

    The simple rival is "history": how often the player reached the number in his
    earlier games this season.
    """
    this_season = table[table["season"] == season]
    results = {player: list(rows.itertuples(index=False)) for player, rows in
               this_season[["player_id", "game_date", *THRESHOLDS]].groupby("player_id")}
    test = this_season[(this_season["games_before"] >= MIN_GAMES) & (this_season["minutes_season"] >= MIN_MINUTES)]
    days = pd.to_datetime(test["game_date"])
    weeks = (days - pd.to_timedelta(days.dt.weekday, unit="D")).dt.date

    games, questions = [], []
    for monday, week in test.groupby(weeks):
        train = training_rows(table, monday.isoformat())
        for stat, thresholds in THRESHOLDS.items():
            model = StatModel.fit(stat, train)
            a, b = model.variance_line
            for mean, game in zip(model.predict_mean(week), week.itertuples(index=False)):
                actual = getattr(game, stat)
                shared = dict(stat=stat, game_id=game.game_id, month=game.game_date[:7])
                games.append(dict(shared, mean=float(mean), variance=max(a + b * mean, mean), actual=int(actual)))
                earlier = [getattr(g, stat) for g in results[game.player_id] if g.game_date < game.game_date]
                if not earlier:
                    continue
                for k in thresholds:
                    questions.append(dict(shared, ours=model.prob_at_least(k, mean),
                                          history=sum(v >= k for v in earlier) / len(earlier), won=int(actual >= k)))
    return Backtest(games, questions)
