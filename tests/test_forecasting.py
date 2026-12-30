"""End-to-end test of the forecast, on the made-up league from test_builder."""

from datetime import datetime

import pytest

from nba_kalshi import forecasting
from nba_kalshi.data.injury_report import EASTERN
from nba_kalshi.storage.db import connect, save_injury_report
from test_builder import make_league

TODAY = "2026-12-08"  # the day after the league's last game


@pytest.fixture
def conn(monkeypatch):
    players, teams = make_league()
    names = {1: "AAA", 2: "BBB"}
    for table in (players, teams):
        table["team_abbr"] = table["team_id"].map(names)
        table["opponent_abbr"] = table["team_id"].map({1: "BBB", 2: "AAA"})
    players["player_name"] = "Player N" + players["player_id"].astype(str)
    monkeypatch.setattr(forecasting, "load_tables", lambda conn: (players, teams))

    conn = connect(":memory:")
    conn.execute(f"INSERT INTO schedule VALUES ('NEW','2026-27','Regular Season','{TODAY}','{TODAY}T23:00:00Z','AAA','BBB',1)")
    columns = [r["name"] for r in conn.execute("PRAGMA table_info(kalshi_market_snapshots)")]
    for taken, bid in (("17:00", 0.40), ("22:00", 0.50)):
        for player in (10, 11):
            row = {c: "" for c in columns} | dict(
                snapshot_ts=f"{TODAY}T{taken}:00+00:00", ticker=f"T{player}", event_ticker="KXNBAPTS-26DEC08BBBAAA",
                series_ticker="KXNBAPTS", stat="pts", player_name=f"Player N{player}", threshold=15,
                yes_bid=bid, yes_ask=bid + 0.02, no_ask=1 - bid)
            conn.execute(f"INSERT INTO kalshi_market_snapshots VALUES ({','.join('?' * len(columns))})", [row[c] for c in columns])
    save_injury_report(conn, f"{TODAY}T12:00", [dict(game_date=TODAY, player_id=11, player_name="x", status="out")])
    return conn


def at(hour, minute=0):
    return datetime(2026, 12, 8, hour, minute, tzinfo=EASTERN)


def test_forecast_uses_the_prices_and_players_known_at_that_time(conn):
    early = forecasting.forecast_markets(conn, at(13))
    assert [(r["ticker"], r["yes_bid"]) for r in early.rows] == [("T10", 0.40)]  # player 11 is out
    assert 0 < early.rows[0]["p_yes"] < 1
    assert forecasting.forecast_markets(conn, at(17, 30)).rows[0]["yes_bid"] == 0.50


def test_no_forecast_once_the_game_has_started(conn):
    assert forecasting.forecast_markets(conn, at(18, 30)).games == []
