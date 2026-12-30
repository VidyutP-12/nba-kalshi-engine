"""Build the model's input table: one row per player per game.

THE RULE: a row may only use information from before that game. Everything
here follows the same two steps, in this order:
    1. ``shift(1)``: move each player's numbers down one row, so game 10 sees
       games 1-9 and never its own result.
    2. average what is left.
Forgetting step 1 is data leakage. ``tests/test_builder.py`` checks this by
changing future games and confirming that earlier rows do not move.

pandas in one paragraph
    A DataFrame is a table in memory. ``df["pts"]`` is a column, and math on
    a column applies to every row at once. ``groupby("player_id")`` runs a
    calculation separately for each player, like GROUP BY in SQL.
"""

from __future__ import annotations

import sqlite3

import pandas as pd

STATS = ("pts", "reb", "ast")
WINDOWS = (5, 10, 20)
REGULAR_MINUTES = 15
RECENT_TEAM_GAMES = 10
PRIOR_GAMES = 10  # last season counts like this many games of the current one
HALF_LIFE = 8  # in the decayed average, a game counts half as much 8 games later


def load_tables(conn: sqlite3.Connection) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read player and team game logs, oldest first."""
    players = pd.read_sql_query("SELECT * FROM player_game_logs ORDER BY game_date, game_id, player_id", conn)
    teams = pd.read_sql_query("SELECT * FROM team_game_logs ORDER BY game_date, game_id, team_id", conn)
    return players, teams


def add_upcoming_games(
    players: pd.DataFrame, teams: pd.DataFrame, games: list[dict]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Append placeholder rows for games not played yet, so they get features too.

    Each game needs game_id, season, game_date, home_abbr and away_abbr. All games
    must be on one date, later than every played game. A team's players are those
    whose latest game was for that team, within its last RECENT_TEAM_GAMES games.
    The results in these rows are dummies. No feature reads its own row's
    result, so the dummies have no effect.
    """
    new_players, new_teams = [], []
    latest = players.sort_values(["game_date", "game_id"]).groupby("player_id").tail(1)
    for game in games:
        for abbr, opponent, is_home in (
            (game["home_abbr"], game["away_abbr"], 1), (game["away_abbr"], game["home_abbr"], 0)
        ):
            past = teams[(teams["team_abbr"] == abbr) & (teams["season"] == game["season"])]
            if past.empty:
                continue
            recent = past.sort_values("game_date").tail(RECENT_TEAM_GAMES)["game_id"]
            shared = dict(game_id=game["game_id"], season=game["season"], game_date=game["game_date"],
                          team_id=int(past["team_id"].iloc[0]), team_abbr=abbr, opponent_abbr=opponent,
                          is_home=is_home)
            new_teams.append(dict(shared, minutes=240.0, pts=0, reb=0, ast=0, fga=1, fta=0, oreb=0, tov=0))
            roster = latest[(latest["team_id"] == shared["team_id"]) & latest["game_id"].isin(recent)]
            for player in roster[["player_id", "player_name"]].to_dict("records"):
                new_players.append(dict(shared, **player, minutes=0.0, pts=0, reb=0, ast=0, fga=0, fta=0))
    if not new_players:
        return players, teams
    return (
        pd.concat([players, pd.DataFrame(new_players)], ignore_index=True),
        pd.concat([teams, pd.DataFrame(new_teams)], ignore_index=True),
    )


def _past_mean(df: pd.DataFrame, keys: list[str], column: str) -> pd.Series:
    """Average of a column over each group's earlier rows only."""
    grouped = df.groupby(keys)[column]
    games_before = grouped.cumcount()
    # Running total minus this game's own value = total of the earlier games.
    return (grouped.cumsum() - df[column]) / games_before.where(games_before > 0)


def team_context(teams: pd.DataFrame) -> pd.DataFrame:
    """Each team's pace and defense going INTO each game.

    Returns game_id, team_id, pace, def_rating, and allows_pts / allows_reb / allows_ast (what
    its opponents get per game). All are divided by the league average so far,
    so 1.05 means "5% more than a typical team".
    """
    t = teams.copy()
    t["poss"] = t["fga"] + 0.44 * t["fta"] - t["oreb"] + t["tov"]
    other = t[["game_id", "team_id", *STATS, "poss"]].rename(
        columns={"team_id": "opp_id", "poss": "opp_poss", **{stat: f"opp_{stat}" for stat in STATS}}
    )
    t = t.merge(other, on="game_id")
    t = t[t["team_id"] != t["opp_id"]].sort_values(["game_date", "game_id", "team_id"])
    # Possessions per 48 minutes, so overtime games do not look fast.
    t["game_pace"] = (t["poss"] + t["opp_poss"]) / 2 * 240 / t["minutes"]
    t["game_def"] = 100 * t["opp_pts"] / t["opp_poss"]

    keys = ["season", "team_id"]
    measures = {"pace": "game_pace", "def_rating": "game_def", **{f"allows_{stat}": f"opp_{stat}" for stat in STATS}}
    # League average from days strictly before this one.
    daily = t.groupby(["season", "game_date"])[list(measures.values())].agg(["sum", "count"])
    totals = daily.groupby("season").cumsum().groupby("season").shift(1)
    league = pd.DataFrame(
        {f"league_{name}": totals[column]["sum"] / totals[column]["count"] for name, column in measures.items()}
    ).reset_index()
    t = t.merge(league, on=["season", "game_date"], how="left")
    for name, column in measures.items():
        t[name] = _past_mean(t, keys, column) / t[f"league_{name}"]
    return t[["game_id", "team_id", "opp_id", *measures]]


def last_season_pull(df: pd.DataFrame, stat: str) -> pd.Series:
    """How far last season's average should pull this season's average up or down.

    Early on, a player's average this season is mostly luck, so we mix in last
    season as if it were PRIOR_GAMES extra games. The pull fades as he plays
    more. It is 0 for players who have no last season.
    """
    year = df["season"].str[:4].astype(int)
    last = df[stat].groupby([df["player_id"], year + 1]).mean().rename("last").reset_index()
    last.columns = ["player_id", "year", "last"]
    average = pd.DataFrame({"player_id": df["player_id"], "year": year}).merge(
        last, on=["player_id", "year"], how="left")["last"].to_numpy()
    gap = average - df[f"{stat}_season"]
    return (gap * PRIOR_GAMES / (df["games_before"] + PRIOR_GAMES)).where(pd.notna(average), 0.0)


def missing_teammates(df: pd.DataFrame, ruled_out: dict[str, set[int]] | None = None) -> pd.DataFrame:
    """What each team is missing from regular players who are not playing in a game.

    A regular averages at least REGULAR_MINUTES and played for this team in its
    last RECENT_TEAM_GAMES games. ``missing_pts`` adds up the season averages
    of the regulars who are out, so 40 means "40 points a game are sitting out".

    ``ruled_out`` maps a game_id to the players the injury report had out.
    For those games we use the report, which is what we would have known
    live. For other games we fall back on who actually played, which is fine
    for training but knows a little more than we would have before tip-off.
    """
    ruled_out = ruled_out or {}
    rows = []
    for (_, team_id), team in df.groupby(["season", "team_id"]):
        regulars: dict[int, tuple] = {}  # player_id -> (game number last played, his averages)
        for number, (game_id, game) in enumerate(team.groupby("game_id", sort=False)):
            playing = set(game["player_id"])
            reported = ruled_out.get(game_id)
            out = [
                averages
                for player_id, (last_played, minutes, averages) in regulars.items()
                if (player_id not in playing if reported is None else player_id in reported)
                and number - last_played <= RECENT_TEAM_GAMES
                and minutes >= REGULAR_MINUTES
            ]
            rows.append((game_id, team_id, *(sum(a[i] for a in out) for i in range(len(STATS)))))
            columns = ["player_id", "minutes_season", *(f"{stat}_season" for stat in STATS)]
            for player_id, minutes, *averages in game[columns].itertuples(index=False):
                if minutes == minutes:  # False only for NaN, i.e. his first game
                    regulars[player_id] = (number, minutes, averages)
    return pd.DataFrame(rows, columns=["game_id", "team_id", *(f"missing_{stat}" for stat in STATS)])


def build_features(
    players: pd.DataFrame, teams: pd.DataFrame, ruled_out: dict[str, set[int]] | None = None
) -> pd.DataFrame:
    """One row per player per game: identifiers, features, and the actual results.

    The actual results (pts, reb, ast, minutes) are what models try to
    predict. They must never be used as inputs.
    """
    df = players.sort_values(["game_date", "game_id", "player_id"]).reset_index(drop=True)
    keys = ["season", "player_id"]
    grouped = df.groupby(keys)

    df["games_before"] = grouped.cumcount()
    group_columns = [df[key] for key in keys]
    for stat in (*STATS, "minutes"):
        df[f"{stat}_season"] = _past_mean(df, keys, stat)
        past = grouped[stat].shift(1).groupby(group_columns)  # step 1, then average below
        for n in WINDOWS:
            df[f"{stat}_last{n}"] = past.rolling(n).mean().droplevel(keys)
        df[f"{stat}_decay"] = past.ewm(halflife=HALF_LIFE).mean().droplevel(keys)
    for shots in ("fga", "fta"):  # shot attempts: steadier than points, because makes are partly luck
        past = grouped[shots].shift(1).groupby(group_columns)
        df[f"{shots}_decay"] = past.ewm(halflife=HALF_LIFE).mean().droplevel(keys)
    past = grouped["minutes"].shift(1).groupby(group_columns)  # his very latest role
    df["minutes_last1"] = past.rolling(1).mean().droplevel(keys)
    df["minutes_last3"] = past.rolling(3).mean().droplevel(keys)
    for stat in STATS:
        df[f"{stat}_last_season_pull"] = last_season_pull(df, stat)
        # Total stat / total minutes. More stable than averaging each game's rate.
        df[f"{stat}_per_min"] = df[f"{stat}_season"] / df["minutes_season"].where(df["minutes_season"] > 0)

    days = pd.to_datetime(df["game_date"])
    df["rest_days"] = (days - days.groupby([df["season"], df["player_id"]]).shift(1)).dt.days
    df["back_to_back"] = (df["rest_days"] == 1).astype(int)

    context = team_context(teams)
    own = context.rename(columns={"pace": "team_pace"})[["game_id", "team_id", "opp_id", "team_pace"]]
    opponent = context.drop(columns="opp_id").rename(
        columns={"team_id": "opp_id", "pace": "opp_pace", "def_rating": "opp_def",
                 **{f"allows_{stat}": f"opp_allows_{stat}" for stat in STATS}}
    )
    table = (
        df.merge(own, on=["game_id", "team_id"], how="left")
        .merge(opponent, on=["game_id", "opp_id"], how="left")
        .merge(missing_teammates(df, ruled_out), on=["game_id", "team_id"], how="left")
    )
    # A player's averages already include games where a teammate was out. What is
    # new tonight is how much MORE (or less) is missing than in his recent games.
    grouped = table.groupby(keys)
    for stat in STATS:
        past = grouped[f"missing_{stat}"].shift(1).groupby([table[key] for key in keys])
        usual = past.ewm(halflife=HALF_LIFE).mean().droplevel(keys)
        table[f"extra_missing_{stat}"] = table[f"missing_{stat}"] - usual
    return table
