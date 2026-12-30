"""Tests for saving forecasts, scoring them, and the margin of error."""

import math

import pytest

from nba_kalshi.evaluation.market import score
from nba_kalshi.evaluation.metrics import bootstrap_by_group
from nba_kalshi.storage.db import connect, last_predictions, save_predictions


def forecast(**changes) -> dict:
    row = dict(ticker="T1", snapshot_ts="2026-12-29T20:00:00+00:00", model_version="v1",
               created_at="2026-12-29T20:00:05+00:00", game_id="G1", player_id=1, player_name="A", stat="pts",
               threshold=20, mean=21.0, p_yes=0.60, yes_bid=0.44, yes_ask=0.46, no_ask=0.56)
    return {**row, **changes}


@pytest.fixture
def conn():
    conn = connect(":memory:")
    conn.execute("INSERT INTO schedule VALUES ('G1','2026-27','Regular Season','2026-12-29','2026-12-30T00:00:00Z','DAL','MIA',3)")
    return conn


def add_result(conn, pts):
    columns = [r["name"] for r in conn.execute("PRAGMA table_info(player_game_logs)")]
    row = {c: 0 for c in columns} | dict(player_id=1, game_id="G1", season="2026-27", season_type="Regular Season",
                                         game_date="2026-12-29", player_name="A", team_abbr="DAL",
                                         opponent_abbr="MIA", minutes=30.0, pts=pts)
    conn.execute(f"INSERT INTO player_game_logs VALUES ({','.join('?' * len(columns))})", [row[c] for c in columns])


def test_saved_forecasts_are_never_changed(conn):
    assert save_predictions(conn, [forecast()]) == 1
    assert save_predictions(conn, [forecast(p_yes=0.99)]) == 0
    assert last_predictions(conn, "v1")[0]["p_yes"] == 0.60


def test_only_the_last_forecast_before_tipoff_counts(conn):
    save_predictions(conn, [
        forecast(),
        forecast(snapshot_ts="2", created_at="2026-12-29T23:30:00+00:00", p_yes=0.7),
        forecast(snapshot_ts="3", created_at="2026-12-30T01:00:00+00:00", p_yes=0.8),  # game under way
        forecast(snapshot_ts="4", created_at="2026-12-29T23:45:00+00:00", p_yes=0.9, model_version="v2"),
    ])
    assert [r["p_yes"] for r in last_predictions(conn, "v1")] == [0.7]


def test_score(conn):
    assert score(conn, [forecast()]) == []  # no result yet, or he sat out
    add_result(conn, pts=20)
    (row,) = score(conn, [forecast()])
    assert row["won"] == 1
    assert row["market"] == pytest.approx(0.45)
    assert row["profit"] == pytest.approx(1 - 0.46 - 0.02)  # payout minus price minus fee


def test_bootstrap_by_group():
    values, groups = [1.0, -1.0] * 100, list(range(200))
    average, low, high = bootstrap_by_group(values, groups)
    assert average == 0
    assert low == pytest.approx(-0.14, abs=0.03) and high == pytest.approx(0.14, abs=0.03)  # 1.96 / sqrt(200)

    # The same 200 numbers in 10 games that each move together: a much wider range.
    together = [1.0] * 100 + [-1.0] * 100
    _, low_games, high_games = bootstrap_by_group(together, [i // 20 for i in range(200)])
    assert high_games - low_games > 3 * (high - low)

    assert math.isnan(bootstrap_by_group([1.0, 2.0], ["G1", "G1"])[1])
