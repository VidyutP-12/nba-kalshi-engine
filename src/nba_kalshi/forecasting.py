"""Forecast today's open Kalshi markets, using only what is known at a given moment.

Everything takes a time ``now``, so the same code makes tonight's forecasts and
replays past days. Results, injury reports and prices from after ``now`` are
never read.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime, timezone

import pandas as pd

from nba_kalshi.data.nba_stats import season_for_date
from nba_kalshi.features.builder import STATS, add_upcoming_games, build_features, load_tables
from nba_kalshi.features.minutes import expected_minutes
from nba_kalshi.markets.names import name_key
from nba_kalshi.markets.parsing import parse_event_ticker
from nba_kalshi.models.stat_model import StatModel, feature_columns
from nba_kalshi.storage.db import players_ruled_out

# Change this whenever the model changes, so its track record is kept apart from older ones.
MODEL_VERSION = "nb-2"  # nb-1: until 2026-12-29. nb-2 added shot attempts, latest minutes, last season, opponent allows.
MIN_GAMES = 10  # a player needs this many games this season
TRAIN_MINUTES = 15


@dataclass(frozen=True)
class Forecasts:
    games: list[dict]  # today's games that have not started
    rows: list[dict]  # one per market, ready for save_predictions
    unplayed: int  # recent games whose results we do not have yet
    has_injury_report: bool
    facts: dict[tuple[str, int], dict] = field(default_factory=dict)  # (game_id, player_id) -> his features


def training_rows(table: pd.DataFrame, before: str, seasons: int = 2) -> pd.DataFrame:
    """Every game before a date by players with enough history and minutes.

    Uses the current season and the one before it by default, so downloading older
    seasons does not quietly change the live model.
    """
    current = int(season_for_date(date.fromisoformat(before))[:4])
    return table[
        (table["game_date"] < before)
        & (table["season"].str[:4].astype(int) > current - seasons)
        & (table["games_before"] >= MIN_GAMES)
        & (table["minutes_season"] >= TRAIN_MINUTES)
    ]


def missing_results(conn: sqlite3.Connection, today: str) -> int:
    """Regular-season games scheduled before today that have no results in the database."""
    return conn.execute(
        "SELECT COUNT(*) FROM schedule WHERE game_type = 'Regular Season' AND game_date < ? "
        "AND game_id NOT IN (SELECT game_id FROM team_game_logs)", (today,)
    ).fetchone()[0]


@dataclass(frozen=True)
class Pregame:
    means: dict[tuple[str, str, str], tuple[StatModel, float, int]]  # (stat, game, name key) -> (model, mean, player_id)
    table: pd.DataFrame  # one row of features per player, with his expected_minutes
    teams: pd.DataFrame  # the team game logs behind it


def pregame_forecasts(conn: sqlite3.Connection, games: list[dict], today: str, ruled_out: set[int]) -> Pregame:
    """What we expect of every player in ``games`` (all on ``today``), using only earlier games."""
    players, teams = (t[t["game_date"] < today] for t in load_tables(conn))
    reports = {g["game_id"]: ruled_out for g in games}
    table = build_features(*add_upcoming_games(players, teams, games), reports)
    train = training_rows(table, today)
    upcoming = table[
        table["game_id"].isin(reports) & (table["games_before"] >= MIN_GAMES) & ~table["player_id"].isin(ruled_out)
    ].copy()
    upcoming["expected_minutes"] = expected_minutes(train, upcoming)
    means = {}
    for stat in STATS:
        model = StatModel.fit(stat, train)
        rows = upcoming.dropna(subset=feature_columns(stat))
        for mean, game_id, player_id, name in zip(
            model.predict_mean(rows), rows["game_id"], rows["player_id"], rows["player_name"]
        ):
            means[stat, game_id, name_key(name)] = (model, float(mean), int(player_id))
    return Pregame(means, upcoming, teams)


def forecast_markets(conn: sqlite3.Connection, now: datetime) -> Forecasts:
    """Forecast every market in the last snapshot taken by ``now`` (an Eastern time)."""
    today, as_of = now.date().isoformat(), now.strftime("%Y-%m-%dT%H:%M")
    games = [
        dict(g) for g in conn.execute("SELECT * FROM schedule WHERE game_date = ?", (today,))
        if g["tipoff_utc"] and datetime.fromisoformat(g["tipoff_utc"]) > now
    ]
    ruled_out = players_ruled_out(conn, today, as_of)
    unplayed = missing_results(conn, today)
    now_utc = now.astimezone(timezone.utc).isoformat(timespec="seconds")
    snapshot_ts = conn.execute(
        "SELECT MAX(snapshot_ts) FROM kalshi_market_snapshots WHERE snapshot_ts <= ?", (now_utc,)
    ).fetchone()[0]
    if not games or snapshot_ts is None:
        return Forecasts(games, [], unplayed, ruled_out is not None)

    pregame = pregame_forecasts(conn, games, today, ruled_out or set())
    means, upcoming = pregame.means, pregame.table

    game_ids = {(g["away_abbr"], g["home_abbr"]): g["game_id"] for g in games}
    forecasts = []
    for m in conn.execute(
        "SELECT * FROM kalshi_market_snapshots WHERE snapshot_ts = ? "
        "AND yes_bid IS NOT NULL AND yes_ask IS NOT NULL", (snapshot_ts,)
    ):
        day, away, home = parse_event_ticker(m["event_ticker"])
        game_id = game_ids.get((away, home)) if day.isoformat() == today else None
        found = means.get((m["stat"], game_id, name_key(m["player_name"])))
        if found is None:
            continue
        model, mean, player_id = found
        forecasts.append(dict(
            ticker=m["ticker"], snapshot_ts=snapshot_ts, model_version=MODEL_VERSION, created_at=now_utc,
            game_id=game_id, player_id=player_id, player_name=m["player_name"], stat=m["stat"],
            threshold=m["threshold"], mean=mean, p_yes=model.prob_at_least(m["threshold"], mean),
            yes_bid=m["yes_bid"], yes_ask=m["yes_ask"], no_ask=m["no_ask"],
            yes_bid_size=m["yes_bid_size"], yes_ask_size=m["yes_ask_size"],  # shown, but not saved with forecasts
        ))
    facts = {(row["game_id"], row["player_id"]): row for row in upcoming.to_dict("records")}
    return Forecasts(games, forecasts, unplayed, ruled_out is not None, facts)
