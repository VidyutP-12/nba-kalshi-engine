"""Tests for nba_kalshi.data.nba_stats. No network: the API is replaced by fakes.

The fixture file holds a small *synthetic* response with the same shape as
the real stats.nba.com LeagueGameLog response.
"""

import json
from datetime import date
from pathlib import Path

import pytest

from nba_kalshi.data.nba_stats import load_season_game_logs, parse_game_logs, season_for_date

FIXTURE = Path(__file__).parent / "fixtures" / "leaguegamelog_sample.json"


@pytest.fixture
def raw_response() -> dict:
    return json.loads(FIXTURE.read_text())


class FakeFetcher:
    """Stands in for the network. Records calls and can fail N times first."""

    def __init__(self, response: dict, failures: int = 0):
        self.response = response
        self.failures = failures
        self.calls = 0

    def __call__(self, season: str, season_type: str) -> dict:
        self.calls += 1
        if self.calls <= self.failures:
            raise ConnectionError("simulated network failure")
        return self.response


def no_sleep(seconds: float) -> None:
    """Replaces time.sleep so tests run instantly."""


class TestSeasonForDate:
    @pytest.mark.parametrize(
        ("day", "expected"),
        [
            (date(2026, 12, 20), "2026-27"),
            (date(2027, 3, 1), "2026-27"),
            (date(2026, 10, 1), "2026-27"),
            (date(2026, 9, 30), "2025-26"),
            (date(2009, 11, 1), "2009-10"),
        ],
    )
    def test_season_labels(self, day, expected):
        assert season_for_date(day) == expected


class TestParseGameLogs:
    def test_parses_every_row(self, raw_response):
        rows = parse_game_logs(raw_response, "2026-27", "Regular Season")
        assert len(rows) == 3

    def test_home_game(self, raw_response):
        row = parse_game_logs(raw_response, "2026-27", "Regular Season")[0]
        assert row["is_home"] == 1
        assert row["opponent_abbr"] == "BBB"
        assert row["win"] == 1

    def test_away_game_and_string_minutes(self, raw_response):
        row = parse_game_logs(raw_response, "2026-27", "Regular Season")[1]
        assert row["is_home"] == 0
        assert row["opponent_abbr"] == "AAA"
        assert row["win"] == 0
        assert row["minutes"] == pytest.approx(28.5)

    def test_missing_result_becomes_none(self, raw_response):
        row = parse_game_logs(raw_response, "2026-27", "Regular Season")[2]
        assert row["win"] is None
        assert row["plus_minus"] is None


class TestLoadSeasonGameLogs:
    def test_downloads_then_uses_cache_for_past_season(self, tmp_path, raw_response):
        fetcher = FakeFetcher(raw_response)
        kwargs = dict(fetcher=fetcher, sleep=no_sleep, today=date(2026, 12, 20))
        load_season_game_logs("2025-26", "Regular Season", tmp_path, **kwargs)
        load_season_game_logs("2025-26", "Regular Season", tmp_path, **kwargs)
        assert fetcher.calls == 1  # second call came from the cache

    def test_refresh_ignores_cache(self, tmp_path, raw_response):
        fetcher = FakeFetcher(raw_response)
        kwargs = dict(fetcher=fetcher, sleep=no_sleep, today=date(2026, 12, 20))
        load_season_game_logs("2025-26", "Regular Season", tmp_path, **kwargs)
        load_season_game_logs("2025-26", "Regular Season", tmp_path, refresh=True, **kwargs)
        assert fetcher.calls == 2

    def test_current_season_cache_expires(self, tmp_path, raw_response):
        fetcher = FakeFetcher(raw_response)
        kwargs = dict(fetcher=fetcher, sleep=no_sleep, today=date(2026, 12, 20))
        load_season_game_logs("2026-27", "Regular Season", tmp_path, **kwargs)
        load_season_game_logs("2026-27", "Regular Season", tmp_path, max_age_hours=0, **kwargs)
        assert fetcher.calls == 2

    def test_retries_then_succeeds(self, tmp_path, raw_response):
        fetcher = FakeFetcher(raw_response, failures=2)
        result = load_season_game_logs(
            "2025-26", "Regular Season", tmp_path, fetcher=fetcher, sleep=no_sleep
        )
        assert fetcher.calls == 3
        assert result == raw_response

    def test_gives_up_after_max_attempts(self, tmp_path, raw_response):
        fetcher = FakeFetcher(raw_response, failures=10)
        with pytest.raises(ConnectionError):
            load_season_game_logs(
                "2025-26", "Regular Season", tmp_path, fetcher=fetcher, sleep=no_sleep, max_attempts=3
            )
        assert fetcher.calls == 3

    def test_rejects_unknown_season_type(self, tmp_path):
        with pytest.raises(ValueError):
            load_season_game_logs("2025-26", "Preseason", tmp_path)
