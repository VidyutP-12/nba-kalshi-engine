"""Save what the live desk said while games were on, so it can be scored afterwards."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

from nba_kalshi.evaluation.metrics import bootstrap_by_group
from nba_kalshi.markets.economics import cost_per_contract

SCHEMA = """
CREATE TABLE IF NOT EXISTS live_forecasts (
    created_at TEXT NOT NULL, ticker TEXT NOT NULL, game_id TEXT NOT NULL, player_id TEXT NOT NULL,
    stat TEXT NOT NULL,              -- pts, reb, ast or win
    threshold INTEGER NOT NULL, minutes_left REAL NOT NULL, p_yes REAL NOT NULL, yes_bid REAL NOT NULL, yes_ask REAL NOT NULL,
    PRIMARY KEY (ticker, created_at)
);
CREATE TABLE IF NOT EXISTS live_alerts (
    created_at TEXT NOT NULL, ticker TEXT NOT NULL, side TEXT NOT NULL, price REAL NOT NULL, title TEXT NOT NULL,
    game_id TEXT NOT NULL, player_id TEXT NOT NULL, stat TEXT NOT NULL, threshold INTEGER NOT NULL, p_yes REAL NOT NULL,
    PRIMARY KEY (ticker, side, created_at)
);
"""


def prepare(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)


def _stamp(now: datetime) -> str:
    return now.astimezone(timezone.utc).isoformat(timespec="seconds")


def save_forecasts(conn: sqlite3.Connection, now: datetime, rows: list[dict], left: dict[str, float]) -> int:
    """Live markets only, and only undecided ones: prices of 1 or 99 cents teach us nothing."""
    values = [
        (_stamp(now), r["ticker"], r["game_id"], str(r["player_id"]), r["stat"], r["threshold"], left[r["game_id"]],
         r["p_yes"], r["yes_bid"], r["yes_ask"])
        for r in rows if r["live"] and 0.05 <= (r["yes_bid"] + r["yes_ask"]) / 2 <= 0.95
    ]
    with conn:
        conn.executemany("INSERT OR IGNORE INTO live_forecasts VALUES (?,?,?,?,?,?,?,?,?,?)", values)
    return len(values)


def save_alerts(conn: sqlite3.Connection, alerts: list[dict]) -> None:
    with conn:
        conn.executemany("INSERT OR IGNORE INTO live_alerts VALUES (?,?,?,?,?,?,?,?,?,?)", [
            (_stamp(a["time"]), a["row"]["ticker"], a["row"]["side"], a["row"]["price"], a["title"], a["row"]["game_id"],
             str(a["row"]["player_id"]), a["row"]["stat"], a["row"]["threshold"], a["row"]["p_yes"])
            for a in alerts if a["kind"] == "pick"])


def _won(conn: sqlite3.Connection, row: sqlite3.Row) -> int | None:
    """Did YES win? None if the result is not in the database (or the player did not play)."""
    if row["stat"] == "win":
        found = conn.execute("SELECT win FROM team_game_logs WHERE game_id = ? AND team_abbr = ?",
                             (row["game_id"], row["ticker"].rsplit("-", 1)[1])).fetchone()
        return None if found is None or found[0] is None else int(found[0])
    found = conn.execute("SELECT pts, reb, ast FROM player_game_logs WHERE game_id = ? AND player_id = ?",
                         (row["game_id"], int(row["player_id"]))).fetchone()
    return None if found is None else int(found[row["stat"]] >= row["threshold"])


def record(conn: sqlite3.Connection) -> dict:
    """How the live forecasts and alerts have done so far, once games are final."""
    gaps, games = [], []
    for row in conn.execute("SELECT * FROM live_forecasts"):
        won = _won(conn, row)
        if won is not None:
            market = (row["yes_bid"] + row["yes_ask"]) / 2
            gaps.append((row["p_yes"] - won) ** 2 - (market - won) ** 2)
            games.append(row["game_id"])
    profits, alert_games = [], []
    for row in conn.execute("SELECT * FROM live_alerts"):
        won = _won(conn, row)
        if won is not None:
            profits.append((won if row["side"] == "YES" else 1 - won) - cost_per_contract(row["price"], 100))
            alert_games.append(row["game_id"])
    out = dict(forecasts=len(gaps), games=len(set(games)), alerts=len(profits), won=sum(p > 0 for p in profits), profit=sum(profits))
    if len(set(games)) > 1:
        out["difference"], out["low"], out["high"] = bootstrap_by_group(gaps, games)
    return out
