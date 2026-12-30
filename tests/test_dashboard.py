"""Tests for the dashboard page and the walk-forward backtest."""

from datetime import datetime

import pytest

from nba_kalshi.dashboard import render
from nba_kalshi.data.injury_report import EASTERN
from nba_kalshi.evaluation import backtest
from nba_kalshi.features.builder import build_features
from nba_kalshi.forecasting import Forecasts
from test_builder import make_league
from test_recommend import market

NOW = datetime(2026, 12, 29, 18, 0, tzinfo=EASTERN)
GAME = dict(game_id="G1", away_abbr="MIA", home_abbr="DAL")
FACTS = dict(pts_season=18.0, pts_last5=22.0, minutes_last3=30.0, minutes_season=30.0, extra_missing_pts=0.0,
             opp_def=1.0, team_pace=1.0, opp_pace=1.0, games_before=30)


def test_page_shows_picks_and_escapes_names():
    row = market(0.59, player_name="<script>bad</script>", snapshot_ts="2026-12-29T22:30:00+00:00")
    page = render(Forecasts([GAME], [row], 0, True, {("G1", 1): FACTS}), {}, [], NOW)
    assert "YES on &lt;script&gt;bad" in page and "<script>bad" not in page
    assert "MIA at DAL" in page and "05:30 PM" in page
    assert "Unproven" in page


def test_page_without_games_or_picks():
    assert "No more games today" in render(Forecasts([], [], 0, True), {}, [], NOW)
    row = market(0.45, snapshot_ts="2026-12-29T22:30:00+00:00")
    assert "No opportunities" in render(Forecasts([GAME], [row], 0, True, {("G1", 1): FACTS}), {}, [], NOW)


def test_page_shows_results():
    row = market(0.59, won=1, market=0.45, profit=0.5, game_date="2026-12-28")
    page = render(Forecasts([], [], 0, True), {}, [row], NOW)
    assert "1 of 1 won, +0.52 dollars" in page  # 1.00 minus price 0.46 minus fee 0.02


def test_walk_forward_trains_only_on_earlier_weeks(monkeypatch):
    seen = []
    real_fit = backtest.StatModel.fit
    monkeypatch.setattr(backtest, "MIN_GAMES", 14)
    monkeypatch.setattr(backtest.StatModel, "fit",
                        lambda stat, train: seen.append(train["game_date"].max()) or real_fit(stat, train))
    result = backtest.walk_forward(build_features(*make_league(30)), "2026-27")
    assert result.questions and len(seen) >= 6
    first_forecast = build_features(*make_league(30)).query("games_before == 14")["game_date"].min()
    assert seen[0] < first_forecast
    assert seen == sorted(seen)
    assert all(0 <= q["ours"] <= 1 for q in result.questions)
