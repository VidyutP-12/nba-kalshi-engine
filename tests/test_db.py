"""Tests for nba_kalshi.storage.db using a throwaway in-memory database."""

import json
from pathlib import Path

import pytest

from nba_kalshi.data.nba_stats import parse_game_logs
from nba_kalshi.storage.db import connect, count_rows, upsert_player_game_logs
from src.nba_kalshi.storage.db import player_recent_games

FIXTURE = Path(__file__).parent / "fixtures" / "leaguegamelog_sample.json"


@pytest.fixture
def conn():
    connection = connect(":memory:")
    yield connection
    connection.close()


@pytest.fixture
def rows() -> list[dict]:
    raw = json.loads(FIXTURE.read_text())
    return parse_game_logs(raw, "2026-27", "Regular Season")


def test_insert_rows(conn, rows):
    upsert_player_game_logs(conn, rows)
    assert count_rows(conn) == 3


def test_upsert_is_idempotent(conn, rows):
    # Running the same ingestion twice must not create duplicates.
    upsert_player_game_logs(conn, rows)
    upsert_player_game_logs(conn, rows)
    assert count_rows(conn) == 3


def test_upsert_updates_changed_values(conn, rows):
    # e.g. the NBA corrects a stat after the game
    upsert_player_game_logs(conn, rows)
    corrected = dict(rows[0], pts=27)
    upsert_player_game_logs(conn, [corrected])
    pts = conn.execute(
        "SELECT pts FROM player_game_logs WHERE player_id = ? AND game_id = ?",
        (corrected["player_id"], corrected["game_id"]),
    ).fetchone()["pts"]
    assert pts == 27


def test_count_rows_by_season(conn, rows):
    upsert_player_game_logs(conn, rows)
    assert count_rows(conn, "2026-27") == 3
    assert count_rows(conn, "1999-00") == 0


def test_connect_creates_file(tmp_path):
    db_file = tmp_path / "nested" / "test.sqlite"
    connect(db_file).close()
    assert db_file.exists()

def test_recent_games_excludes_game_on_the_date(conn, rows):
    # Leakage guard: a game ON before_date must not be returned.
    upsert_player_game_logs(conn, rows)
    result = player_recent_games(conn, "Test Player A", before_date="2026-10-23")
    assert len(result) == 1
    assert result[0]["game_date"] == "2026-10-21"


def test_recent_games_newest_first(conn, rows):
    upsert_player_game_logs(conn, rows)
    result = player_recent_games(conn, "Test Player A", before_date="2026-10-24", n=2)
    assert len(result) == 2
    assert result[0]["game_date"] == "2026-10-23"   # the newer game comes first