"""Tests for team game logs and the schedule. No network.

The fixtures are small *synthetic* responses with the same shape as the real
stats.nba.com ones.
"""

import json
from datetime import date
from pathlib import Path

import pytest

from nba_kalshi.data.nba_stats import load_season_game_logs, parse_team_game_logs
from nba_kalshi.data.schedule import load_season_schedule, parse_schedule
from nba_kalshi.storage.db import connect, upsert_schedule, upsert_team_game_logs

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def raw_team() -> dict:
    return json.loads((FIXTURES / "leaguegamelog_team_sample.json").read_text())


@pytest.fixture
def raw_schedule() -> dict:
    return json.loads((FIXTURES / "schedule_sample.json").read_text())


@pytest.fixture
def conn():
    connection = connect(":memory:")
    yield connection
    connection.close()


class TestTeamGameLogs:
    def test_parses_home_and_away_rows(self, raw_team):
        home, away = parse_team_game_logs(raw_team, "2026-27", "Regular Season")
        assert (home["team_abbr"], home["is_home"], home["win"], home["pts"]) == ("AAA", 1, 1, 112)
        assert (away["opponent_abbr"], away["is_home"], away["win"], away["tov"]) == ("AAA", 0, 0, 14)

    def test_upsert_is_idempotent(self, conn, raw_team):
        rows = parse_team_game_logs(raw_team, "2026-27", "Regular Season")
        upsert_team_game_logs(conn, rows)
        upsert_team_game_logs(conn, rows)
        assert conn.execute("SELECT COUNT(*) FROM team_game_logs").fetchone()[0] == 2

    def test_player_and_team_logs_use_different_cache_files(self, tmp_path, raw_team):
        kwargs = dict(fetcher=lambda season, kind: raw_team, sleep=lambda s: None, today=date(2026, 12, 29))
        load_season_game_logs("2026-27", "Regular Season", tmp_path, **kwargs)
        load_season_game_logs("2026-27", "Regular Season", tmp_path, log_type="team", **kwargs)
        assert len(list((tmp_path / "nba").glob("*.json"))) == 2

    def test_rejects_unknown_log_type(self, tmp_path):
        with pytest.raises(ValueError):
            load_season_game_logs("2026-27", "Regular Season", tmp_path, log_type="coach")


class TestSchedule:
    def test_keeps_real_games_with_known_teams(self, raw_schedule):
        # 4 raw games: one is preseason and one has no teams yet.
        rows = parse_schedule(raw_schedule, "2026-27")
        assert [r["game_id"] for r in rows] == ["0022600001", "0022600450"]

    def test_fields(self, raw_schedule):
        row = parse_schedule(raw_schedule, "2026-27")[1]
        assert (row["home_abbr"], row["away_abbr"], row["status"]) == ("CCC", "AAA", 1)
        assert row["game_date"] == "2026-12-30"  # Eastern date, although tip-off is Dec 31 in UTC
        assert row["tipoff_utc"].startswith("2026-12-31")

    def test_postponed_game_is_updated_not_duplicated(self, conn, raw_schedule):
        rows = parse_schedule(raw_schedule, "2026-27")
        upsert_schedule(conn, rows)
        upsert_schedule(conn, [dict(rows[1], game_date="2027-01-15")])
        dates = conn.execute("SELECT game_date FROM schedule WHERE game_id = '0022600450'").fetchall()
        assert [d["game_date"] for d in dates] == ["2027-01-15"]

    def test_uses_cache(self, tmp_path, raw_schedule):
        calls = []

        def fetcher(season):
            calls.append(season)
            return raw_schedule

        kwargs = dict(fetcher=fetcher, sleep=lambda s: None, today=date(2026, 12, 29))
        load_season_schedule("2026-27", tmp_path, **kwargs)
        load_season_schedule("2026-27", tmp_path, **kwargs)
        assert calls == ["2026-27"]
