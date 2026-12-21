"""Tests for nba_kalshi.config. monkeypatch sets environment variables just for one test."""

import pytest

from nba_kalshi.config import PROJECT_ROOT, load_settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for name in ("DATA_DIR", "NBA_REQUEST_DELAY_SECONDS", "LOG_LEVEL"):
        monkeypatch.delenv(name, raising=False)
    # Point at an empty .env so the developer's real .env doesn't affect tests.
    empty_env = tmp_path / ".env"
    empty_env.write_text("")
    return empty_env


def test_defaults(clean_env):
    settings = load_settings(clean_env)
    assert settings.data_dir == PROJECT_ROOT / "data"
    assert settings.nba_request_delay_seconds == 1.0
    assert settings.db_path.name == "nba_kalshi.sqlite"


def test_environment_overrides(monkeypatch, clean_env, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("NBA_REQUEST_DELAY_SECONDS", "2.5")
    settings = load_settings(clean_env)
    assert settings.data_dir == tmp_path
    assert settings.nba_request_delay_seconds == 2.5


@pytest.mark.parametrize("bad", ["abc", "-1"])
def test_invalid_delay_raises(monkeypatch, clean_env, bad):
    monkeypatch.setenv("NBA_REQUEST_DELAY_SECONDS", bad)
    with pytest.raises(ValueError):
        load_settings(clean_env)
