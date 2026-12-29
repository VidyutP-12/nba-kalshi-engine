"""SQLite storage: schema creation and read/write helpers.

SQLite in one paragraph
    A relational database stored in a single file. Data lives in tables
    (like spreadsheets with strict column types); you read and write it with
    SQL. Python ships with the ``sqlite3`` module, so there is nothing to
    install and no server to run.

Design choices
    - ``PRIMARY KEY (player_id, game_id)``: one row per player per game.
      The database itself refuses duplicates.
    - "Upsert" (INSERT ... ON CONFLICT DO UPDATE): re-running the
      ingestion updates existing rows instead of duplicating them, so the
      download script is safe to run any number of times ("idempotent").
    - Parameterized queries (``?`` placeholders): never build SQL by
      pasting strings together. Placeholders prevent SQL injection and
      quoting bugs.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterable, Mapping
from pathlib import Path

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS player_game_logs (
    player_id      INTEGER NOT NULL,
    game_id        TEXT    NOT NULL,
    season         TEXT    NOT NULL,   -- e.g. '2026-27'
    season_type    TEXT    NOT NULL,   -- 'Regular Season' or 'Playoffs'
    game_date      TEXT    NOT NULL,   -- ISO date 'YYYY-MM-DD' (sorts correctly as text)
    player_name    TEXT    NOT NULL,
    team_id        INTEGER NOT NULL,
    team_abbr      TEXT    NOT NULL,
    opponent_abbr  TEXT    NOT NULL,
    is_home        INTEGER NOT NULL,   -- 1 = home, 0 = away (SQLite has no boolean type)
    win            INTEGER,            -- 1 = win, 0 = loss, NULL = unknown
    minutes        REAL    NOT NULL,
    pts            INTEGER NOT NULL,
    reb            INTEGER NOT NULL,
    ast            INTEGER NOT NULL,
    oreb           INTEGER NOT NULL,
    dreb           INTEGER NOT NULL,
    fg3m           INTEGER NOT NULL,
    stl            INTEGER NOT NULL,
    blk            INTEGER NOT NULL,
    tov            INTEGER NOT NULL,
    pf             INTEGER NOT NULL,
    fgm            INTEGER NOT NULL,
    fga            INTEGER NOT NULL,
    ftm            INTEGER NOT NULL,
    fta            INTEGER NOT NULL,
    plus_minus     INTEGER,
    PRIMARY KEY (player_id, game_id)
);

-- Indexes make common lookups fast (like a book's index).
CREATE INDEX IF NOT EXISTS idx_pgl_player_date ON player_game_logs (player_id, game_date);
CREATE INDEX IF NOT EXISTS idx_pgl_date ON player_game_logs (game_date);

-- One row per market per snapshot. Prices change constantly, so we keep
-- every snapshot: this table becomes our historical price record.
CREATE TABLE IF NOT EXISTS kalshi_market_snapshots (
    snapshot_ts    TEXT    NOT NULL,   -- UTC ISO timestamp when we fetched it
    ticker         TEXT    NOT NULL,
    event_ticker   TEXT    NOT NULL,
    series_ticker  TEXT    NOT NULL,
    stat           TEXT    NOT NULL,
    player_name    TEXT    NOT NULL,
    threshold      INTEGER NOT NULL,   -- YES iff stat >= threshold
    status         TEXT    NOT NULL,
    yes_bid        REAL,
    yes_ask        REAL,
    no_bid         REAL,
    no_ask         REAL,
    yes_bid_size   REAL,
    yes_ask_size   REAL,
    volume         REAL,
    open_interest  REAL,
    close_time     TEXT,
    PRIMARY KEY (ticker, snapshot_ts)
);

CREATE INDEX IF NOT EXISTS idx_kms_event ON kalshi_market_snapshots (event_ticker, snapshot_ts);
"""

# Column order used when inserting. Must match the keys of each row dict.
GAME_LOG_COLUMNS: tuple[str, ...] = (
    "player_id", "game_id", "season", "season_type", "game_date", "player_name",
    "team_id", "team_abbr", "opponent_abbr", "is_home", "win", "minutes",
    "pts", "reb", "ast", "oreb", "dreb", "fg3m", "stl", "blk", "tov", "pf",
    "fgm", "fga", "ftm", "fta", "plus_minus",
)


def connect(db_path: Path | str) -> sqlite3.Connection:
    """Open (or create) the database and make sure the schema exists.

    Pass ``":memory:"`` for a temporary in-memory database (used in tests).
    """
    if db_path != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row  # rows behave like dicts: row["pts"]
    conn.executescript(SCHEMA)
    return conn


def upsert_player_game_logs(conn: sqlite3.Connection, rows: Iterable[Mapping[str, object]]) -> int:
    """Insert rows, or update them if (player_id, game_id) already exists.

    Returns:
        Number of rows written.
    """
    placeholders = ", ".join("?" for _ in GAME_LOG_COLUMNS)
    updates = ", ".join(
        f"{col} = excluded.{col}" for col in GAME_LOG_COLUMNS if col not in ("player_id", "game_id")
    )
    sql = (
        f"INSERT INTO player_game_logs ({', '.join(GAME_LOG_COLUMNS)}) "
        f"VALUES ({placeholders}) "
        f"ON CONFLICT (player_id, game_id) DO UPDATE SET {updates}"
    )
    values = [tuple(row[col] for col in GAME_LOG_COLUMNS) for row in rows]
    with conn:  # a transaction: all rows are saved, or none are
        conn.executemany(sql, values)
    logger.info("Upserted %d player-game rows", len(values))
    return len(values)


SNAPSHOT_COLUMNS: tuple[str, ...] = (
    "ticker", "event_ticker", "series_ticker", "stat", "player_name", "threshold",
    "status", "yes_bid", "yes_ask", "no_bid", "no_ask", "yes_bid_size", "yes_ask_size",
    "volume", "open_interest", "close_time",
)


def insert_market_snapshots(
    conn: sqlite3.Connection, snapshot_ts: str, markets: Iterable[object]
) -> int:
    """Store one snapshot of many markets, all stamped with the same time.

    ``markets`` are ``PropMarket`` objects (anything with the attributes in
    SNAPSHOT_COLUMNS works). ``getattr(obj, "name")`` reads an attribute by
    its name as a string, the same as ``obj.name``.
    """
    columns = ("snapshot_ts", *SNAPSHOT_COLUMNS)
    sql = (
        f"INSERT OR IGNORE INTO kalshi_market_snapshots ({', '.join(columns)}) "
        f"VALUES ({', '.join('?' for _ in columns)})"
    )
    values = [(snapshot_ts, *(getattr(m, col) for col in SNAPSHOT_COLUMNS)) for m in markets]
    with conn:
        conn.executemany(sql, values)
    logger.info("Stored %d market snapshots at %s", len(values), snapshot_ts)
    return len(values)


def count_rows(conn: sqlite3.Connection, season: str | None = None) -> int:
    """Number of player-game rows, optionally for one season."""
    if season is None:
        return conn.execute("SELECT COUNT(*) FROM player_game_logs").fetchone()[0]
    return conn.execute(
        "SELECT COUNT(*) FROM player_game_logs WHERE season = ?", (season,)
    ).fetchone()[0]


def player_recent_games(conn: sqlite3.Connection, player_name: str, before_date: str, n: int = 10) -> list[sqlite3.Row]:
    """The player's last n games strictly BEFORE before_date ('YYYY-MM-DD'), newest first."""
    sql = """
        SELECT * FROM player_game_logs
        WHERE player_name = ? AND game_date < ?
        ORDER BY game_date DESC
        LIMIT ?
    """
    return conn.execute(sql, (player_name, before_date, n)).fetchall()
