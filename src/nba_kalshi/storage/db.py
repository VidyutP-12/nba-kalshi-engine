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

-- One row per team per game: team totals, used for pace and defensive rating.
CREATE TABLE IF NOT EXISTS team_game_logs (
    team_id        INTEGER NOT NULL,
    game_id        TEXT    NOT NULL,
    season         TEXT    NOT NULL,
    season_type    TEXT    NOT NULL,
    game_date      TEXT    NOT NULL,
    team_abbr      TEXT    NOT NULL,
    opponent_abbr  TEXT    NOT NULL,
    is_home        INTEGER NOT NULL,
    win            INTEGER,
    minutes        REAL    NOT NULL,   -- player-minutes: 240 without overtime
    pts            INTEGER NOT NULL,
    fgm            INTEGER NOT NULL,
    fga            INTEGER NOT NULL,
    fg3m           INTEGER NOT NULL,
    fg3a           INTEGER NOT NULL,
    ftm            INTEGER NOT NULL,
    fta            INTEGER NOT NULL,
    oreb           INTEGER NOT NULL,
    dreb           INTEGER NOT NULL,
    reb            INTEGER NOT NULL,
    ast            INTEGER NOT NULL,
    stl            INTEGER NOT NULL,
    blk            INTEGER NOT NULL,
    tov            INTEGER NOT NULL,
    pf             INTEGER NOT NULL,
    PRIMARY KEY (team_id, game_id)
);

CREATE INDEX IF NOT EXISTS idx_tgl_team_date ON team_game_logs (team_abbr, game_date);

-- One row per game, including games not played yet.
CREATE TABLE IF NOT EXISTS schedule (
    game_id        TEXT    PRIMARY KEY,
    season         TEXT    NOT NULL,
    game_type      TEXT    NOT NULL,   -- 'Regular Season', 'Playoffs', 'Play-In', 'NBA Cup Final'
    game_date      TEXT    NOT NULL,   -- US Eastern date
    tipoff_utc     TEXT,
    home_abbr      TEXT    NOT NULL,
    away_abbr      TEXT    NOT NULL,
    status         INTEGER NOT NULL    -- 1 = scheduled, 2 = live, 3 = final
);

CREATE INDEX IF NOT EXISTS idx_schedule_date ON schedule (game_date);

-- Our forecasts, saved before the games. Rows are never changed afterwards.
CREATE TABLE IF NOT EXISTS predictions (
    ticker         TEXT    NOT NULL,
    snapshot_ts    TEXT    NOT NULL,   -- the price snapshot it was compared with
    model_version  TEXT    NOT NULL,
    created_at     TEXT    NOT NULL,   -- UTC
    game_id        TEXT    NOT NULL,
    player_id      INTEGER NOT NULL,
    player_name    TEXT    NOT NULL,
    stat           TEXT    NOT NULL,
    threshold      INTEGER NOT NULL,
    mean           REAL    NOT NULL,   -- e.g. 24.3 expected points
    p_yes          REAL    NOT NULL,   -- our probability that stat >= threshold
    yes_bid        REAL    NOT NULL,
    yes_ask        REAL    NOT NULL,
    no_ask         REAL,
    PRIMARY KEY (ticker, snapshot_ts, model_version)
);

-- What the official injury report said at a given time.
CREATE TABLE IF NOT EXISTS injury_reports (
    report_time    TEXT    NOT NULL,   -- US Eastern, 'YYYY-MM-DDTHH:MM'
    game_date      TEXT    NOT NULL,
    player_id      INTEGER NOT NULL,
    player_name    TEXT    NOT NULL,
    status         TEXT    NOT NULL,   -- out, doubtful, questionable, probable or available
    PRIMARY KEY (game_date, player_id, report_time)
);
"""

# Column order used when inserting. Must match the keys of each row dict.
GAME_LOG_COLUMNS: tuple[str, ...] = (
    "player_id", "game_id", "season", "season_type", "game_date", "player_name",
    "team_id", "team_abbr", "opponent_abbr", "is_home", "win", "minutes",
    "pts", "reb", "ast", "oreb", "dreb", "fg3m", "stl", "blk", "tov", "pf",
    "fgm", "fga", "ftm", "fta", "plus_minus",
)

TEAM_LOG_COLUMNS: tuple[str, ...] = (
    "team_id", "game_id", "season", "season_type", "game_date", "team_abbr",
    "opponent_abbr", "is_home", "win", "minutes", "pts", "fgm", "fga", "fg3m",
    "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf",
)

SCHEDULE_COLUMNS: tuple[str, ...] = (
    "game_id", "season", "game_type", "game_date", "tipoff_utc",
    "home_abbr", "away_abbr", "status",
)


def connect(db_path: Path | str, **options) -> sqlite3.Connection:
    """Open (or create) the database and make sure the schema exists.

    Pass ``":memory:"`` for a temporary in-memory database (used in tests).
    """
    if db_path != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, **options)
    conn.row_factory = sqlite3.Row  # rows behave like dicts: row["pts"]
    conn.executescript(SCHEMA)
    return conn


def _upsert(
    conn: sqlite3.Connection,
    table: str,
    columns: tuple[str, ...],
    key: tuple[str, ...],
    rows: Iterable[Mapping[str, object]],
) -> int:
    """Insert rows, or update them if a row with the same ``key`` already exists.

    ``table`` and the column names always come from constants in this file,
    never from user input, so building them into the SQL string is safe.
    """
    updates = ", ".join(f"{col} = excluded.{col}" for col in columns if col not in key)
    sql = (
        f"INSERT INTO {table} ({', '.join(columns)}) "
        f"VALUES ({', '.join('?' for _ in columns)}) "
        f"ON CONFLICT ({', '.join(key)}) DO UPDATE SET {updates}"
    )
    values = [tuple(row[col] for col in columns) for row in rows]
    with conn:  # a transaction: all rows are saved, or none are
        conn.executemany(sql, values)
    logger.info("Upserted %d rows into %s", len(values), table)
    return len(values)


def upsert_player_game_logs(conn: sqlite3.Connection, rows: Iterable[Mapping[str, object]]) -> int:
    """Save player game rows. Returns the number of rows written."""
    return _upsert(conn, "player_game_logs", GAME_LOG_COLUMNS, ("player_id", "game_id"), rows)


def upsert_team_game_logs(conn: sqlite3.Connection, rows: Iterable[Mapping[str, object]]) -> int:
    """Save team game rows. Returns the number of rows written."""
    return _upsert(conn, "team_game_logs", TEAM_LOG_COLUMNS, ("team_id", "game_id"), rows)


def save_injury_report(conn: sqlite3.Connection, report_time: str, rows: Iterable[Mapping[str, object]]) -> int:
    """Save one parsed report. Returns the number of players in it."""
    columns = ("report_time", "game_date", "player_id", "player_name", "status")
    stamped = [{**row, "report_time": report_time} for row in rows]
    return _upsert(conn, "injury_reports", columns, ("game_date", "player_id", "report_time"), stamped)


def player_statuses(conn: sqlite3.Connection, game_date: str, as_of: str) -> dict[int, str]:
    """player_id -> latest injury status for a date, among reports by ``as_of`` (Eastern time)."""
    rows = conn.execute(
        "SELECT player_id, status, MAX(report_time) FROM injury_reports "
        "WHERE game_date = ? AND report_time <= ? GROUP BY player_id", (game_date, as_of))
    return {row["player_id"]: row["status"] for row in rows}


PREDICTION_COLUMNS = (
    "ticker", "snapshot_ts", "model_version", "created_at", "game_id", "player_id", "player_name",
    "stat", "threshold", "mean", "p_yes", "yes_bid", "yes_ask", "no_ask",
)


def save_predictions(conn: sqlite3.Connection, rows: Iterable[Mapping[str, object]]) -> int:
    """Save forecasts. An existing row is left as it was. Returns how many were new."""
    sql = (
        f"INSERT OR IGNORE INTO predictions ({', '.join(PREDICTION_COLUMNS)}) "
        f"VALUES ({', '.join('?' for _ in PREDICTION_COLUMNS)})"
    )
    before = conn.total_changes
    with conn:
        conn.executemany(sql, [tuple(row[c] for c in PREDICTION_COLUMNS) for row in rows])
    return conn.total_changes - before


def last_predictions(conn: sqlite3.Connection, model_version: str) -> list[dict]:
    """For every market, one model's last forecast made before tip-off."""
    sql = """
        SELECT p.*, s.game_date, MAX(p.created_at) FROM predictions p JOIN schedule s USING (game_id)
        WHERE p.model_version = ? AND datetime(p.created_at) < datetime(s.tipoff_utc)
        GROUP BY p.ticker ORDER BY s.game_date, p.ticker
    """
    return [dict(row) for row in conn.execute(sql, (model_version,))]


def players_ruled_out(conn: sqlite3.Connection, game_date: str, as_of: str) -> set[int] | None:
    """Players listed as out or doubtful for a date, from the last report by ``as_of``.

    ``as_of`` is Eastern time, 'YYYY-MM-DDTHH:MM'. Later reports are ignored,
    so asking about the past never uses news from after that moment.
    Returns None if no report covered that date yet.
    """
    rows = conn.execute(
        """
        SELECT player_id, status FROM injury_reports
        WHERE game_date = ? AND report_time = (
            SELECT MAX(report_time) FROM injury_reports WHERE game_date = ? AND report_time <= ?)
        """,
        (game_date, game_date, as_of),
    ).fetchall()
    if not rows:
        return None
    return {row["player_id"] for row in rows if row["status"] in ("out", "doubtful")}


def upsert_schedule(conn: sqlite3.Connection, rows: Iterable[Mapping[str, object]]) -> int:
    """Save scheduled games. A postponed game keeps its id, so its date is updated."""
    return _upsert(conn, "schedule", SCHEDULE_COLUMNS, ("game_id",), rows)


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
