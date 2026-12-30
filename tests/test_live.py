from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from nba_kalshi.combos import MARGIN, build_combos, highest_price
from nba_kalshi.data.live_feed import BoxLine, KalshiFeed, LiveGame, read_line
from nba_kalshi.data.play_by_play import Game, elapsed_seconds, replay
from nba_kalshi.forecasting import Pregame
from nba_kalshi.live import MOST_ALERTS, ROUNDS_BEFORE_ALERT, Desk
from nba_kalshi.markets.economics import cost_per_contract
from nba_kalshi.markets.names import name_key
from nba_kalshi.markets.parsing import PropMarket
from nba_kalshi.models.live_model import LiveModel, features, flatten
from nba_kalshi.models.stat_model import StatModel
from nba_kalshi.models.win_model import home_win_probability, margin_from_price
from nba_kalshi.recommend import evaluate
from nba_kalshi.storage import live_log
from nba_kalshi.storage.db import connect

NOW = datetime(2026, 12, 29, 20, 0, tzinfo=timezone.utc)
MODELS = LiveModel.load_all()


def event(clock, kind, person=0, period=1, sub="", home=0, away=0, team=1, made=None, helper=0, order=0):
    return dict(period=period, clock=clock, actionType=kind, subType=sub, personId=person, teamId=team, scoreHome=home,
                scoreAway=away, shotResult=made, assistPersonId=helper, orderNumber=order)


EVENTS = [
    event("PT11M00.00S", "2pt", 10, made="Made", helper=11, home=2, order=1),
    event("PT10M00.00S", "rebound", 10, home=2, order=2),
    event("PT08M00.00S", "substitution", 10, sub="out", home=2, order=3),
    event("PT08M00.00S", "substitution", 12, sub="in", home=2, order=4),
    event("PT06M00.00S", "3pt", 12, made="Missed", home=2, order=5),
    event("PT05M00.00S", "foul", 12, sub="personal", home=2, order=6),
    event("PT05M00.00S", "foul", 13, sub="technical", home=2, order=7),
]


class TestPlayByPlay:
    def test_clock(self):
        assert elapsed_seconds(1, "PT12M00.00S") == 0
        assert elapsed_seconds(2, "PT06M00.00S") == elapsed_seconds(2, "6:00") == 1080
        assert elapsed_seconds(5, "PT05M00.00S") == 2880  # overtime is 5 minutes
        with pytest.raises(ValueError):
            elapsed_seconds(1, "soon")

    def test_numbers_and_minutes(self):
        game = Game()
        for e in EVENTS:
            game.apply(e)
        starter, passer, sub = game.players[10], game.players[11], game.players[12]
        assert (starter.pts, starter.reb, starter.fga) == (2, 1, 1)
        assert game.seconds_played(starter) == 240  # on from the start, off at 8:00
        assert passer.ast == 1 and game.seconds_played(passer) == 420
        assert (sub.pts, sub.fga, sub.fouls) == (0, 1, 1) and game.seconds_played(sub) == 180
        assert 13 not in game.players  # a technical foul can be given to someone on the bench

    def test_replay_stops_before_later_events(self):
        now, game = next(replay(EVENTS, [180]))
        assert now == 180 and game.players[10].reb == 1 and 12 not in game.players



class TestModels:
    def test_win_probability(self):
        assert home_win_probability(0, 2880, 0) == pytest.approx(0.5)
        assert home_win_probability(10, 120, 0) > 0.95 > home_win_probability(10, 2400, 0) > 0.6
        assert home_win_probability(0, 2880, margin_from_price(0.7)) == pytest.approx(0.7)

    def test_blowout_and_fouls_lower_a_stars_rest(self):
        def rest(lead=0, fouls=2):  # a 25-point scorer, start of the fourth quarter
            row = features(20, 25, 35, 27, 2, fouls, 15, 4, lead, 0, 12)
            return MODELS["pts"].expected_rest(row)[0]

        assert rest(lead=28) < 0.5 * rest()
        assert rest(lead=-28) < 0.5 * rest()
        assert rest(fouls=5) < rest()

    def test_probabilities(self):
        model = MODELS["pts"]
        assert model.prob_at_least(20, 21, 5.0, 12) == 1.0
        assert model.prob_at_least(25, 20, 6.0, 12) > model.prob_at_least(30, 20, 6.0, 12) > 0

    def test_saved_trees_match_lightgbm(self):
        lightgbm = pytest.importorskip("lightgbm")
        rng = np.random.default_rng(0)
        x = features(*(rng.uniform(0, 30, 3000) for _ in range(10)), rng.uniform(2, 45, 3000))
        y = rng.poisson(x[:, 2] / 3 + 1)
        booster = lightgbm.train(dict(objective="poisson", num_leaves=12, verbosity=-1, num_threads=1), lightgbm.Dataset(x, y), 20)
        ours = LiveModel.from_saved(dict(spread=[1, 0, 0], trees=[flatten(t["tree_structure"]) for t in booster.dump_model()["tree_info"]]))
        assert ours.expected_rest(x) == pytest.approx(np.maximum(booster.predict(x) * x[:, 2], 0.02), rel=1e-3)


def row(ticker, game, p=0.60, bid=0.50, ask=0.51):
    return dict(ticker=ticker, game_id=game, player_id=ticker, player_name=ticker, stat="pts", threshold=20, mean=20.0,
                p_yes=p, yes_bid=bid, yes_ask=ask, no_ask=1 - bid, live=False, player=None, title=ticker)


class TestCombos:
    picks = [evaluate(row(t, g))[0] for t, g in (("a", "1"), ("b", "2"), ("c", "2"), ("d", "3"))]

    def test_only_different_games_at_similar_times(self):
        starts = {"1": NOW, "2": NOW + timedelta(minutes=30), "3": NOW + timedelta(hours=3)}
        combos = build_combos(self.picks, starts)
        assert combos
        for combo in combos:
            games = [p.row["game_id"] for p in combo.legs]
            assert len(set(games)) == len(games) and "3" not in games
            assert combo.contracts() * cost_per_contract(combo.leg_prices, 100) <= 5

    def test_highest_price_keeps_the_margin(self):
        price = highest_price(0.30)
        assert 0.30 / cost_per_contract(price, 100) - 1 >= MARGIN > 0.30 / cost_per_contract(price + 0.01, 100) - 1
        assert highest_price(0.005) == 0


GAME = dict(game_id="G1", game_date="2026-12-29", home_abbr="DAL", away_abbr="CHI", tipoff_utc="2026-12-29T19:00:00+00:00")


def make_desk():
    table = pd.DataFrame([dict(game_id="G1", player_id=10, player_name="Star Man", is_home=1, expected_minutes=35.0)])
    teams = pd.DataFrame(columns=["game_date", "game_id", "is_home", "season", "team_abbr", "pts"])
    model = StatModel("pts", (), np.array([0.0]), (5.0, 2.0))
    return Desk(Pregame({("pts", "G1", name_key("Star Man")): (model, 24.0, 10)}, table, teams), MODELS, [GAME])


def board(status=2, home=60, away=55):
    return [dict(game_id="G1", status=status, text="", tipoff_utc="", home="DAL", away="CHI", home_score=home,
                 away_score=away, period=3, elapsed=1500.0)]


def state(points=14, gained=2, now=1500.0):
    return {"G1": LiveGame(now, 60, 55, 0, {name_key("Star Man"): BoxLine(18, points, fga=10, gained=gained)})}


def prop(bid, ask, threshold=25):
    return PropMarket(f"P{threshold}", "KXNBAPTS-26DEC29CHIDAL", "KXNBAPTS", "pts", "Star Man", threshold, "open", bid, ask,
                      1 - ask, 1 - bid, 100, 100, 0, 0, "", "")


class TestDesk:
    def fair(self):
        return make_desk().update(NOW, board(), state(), [prop(0.5, 0.52)], [])["rows"][0]["p_yes"]

    def test_alert_must_last_and_does_not_repeat(self):
        desk, bid = make_desk(), round(self.fair() - 0.13, 2)
        prices = [prop(bid, bid + 0.01)]
        for _ in range(ROUNDS_BEFORE_ALERT - 1):
            assert not desk.update(NOW, board(), state(), prices, [])["alerts"]
        assert len(desk.update(NOW, board(), state(), prices, [])["alerts"]) == 1
        assert len(desk.update(NOW + timedelta(minutes=5), board(), state(), prices, [])["alerts"]) == 1

    def test_no_forecast_without_a_box_score_or_near_the_end(self):
        assert not make_desk().update(NOW, board(), {}, [prop(0.5, 0.52)], [])["rows"]
        assert not make_desk().update(NOW, board(), state(now=2800.0), [prop(0.5, 0.52)], [])["rows"]
        assert not make_desk().update(NOW, board(), state(gained=None), [prop(0.5, 0.52)], [])["rows"]  # just started watching

    def test_not_too_many_alerts(self):
        desk, bid = make_desk(), round(self.fair() - 0.13, 2)
        old = dict(id=1, time=NOW, kind="pick", title="", text="", row=None)
        desk.alerts = [dict(old) for _ in range(MOST_ALERTS)]
        later = NOW + timedelta(minutes=20)
        for when, expected in ((NOW, MOST_ALERTS), (later, MOST_ALERTS + 1)):
            for _ in range(ROUNDS_BEFORE_ALERT):
                desk.update(when, board(), state(), [prop(bid, bid + 0.01)], [])
            assert len(desk.alerts) == expected

    def test_disputed_numbers_are_not_used(self):
        desk, checking = make_desk(), state(25)
        desk.watch("YES", [("P25", "YES")], 0.30, ["G1"])
        desk.update(NOW, board(), state(), [prop(0.5, 0.52)], [])
        checking["G1"].players[name_key("Star Man")].disputed = frozenset({"pts"})
        result = desk.update(NOW, board(), checking, [prop(0.5, 0.52, threshold=30)], [])
        assert not result["rows"] and result["tracked"][0]["advice"] != "Won."

    def test_tracked_position(self):
        desk, fair = make_desk(), self.fair()
        desk.watch("YES", [("P25", "YES")], 0.30, ["G1"])
        advice = lambda *args: desk.update(NOW, *args, [])["tracked"][0]["advice"]
        low, high = round(fair - 0.05, 2), round(fair + 0.2, 2)
        assert advice(board(), state(), [prop(low, low + 0.02)]).startswith("Hold")
        assert advice(board(), state(), [prop(high, high + 0.02)]).startswith("Sell")
        assert desk.alerts[-1]["kind"] == "sell"
        assert advice(board(), state(25), []) == "Won."
        assert advice(board(status=3), state(20), []) == "Lost."

    def test_team_market(self):
        market = dict(ticker="KXNBAGAME-26DEC29CHIDAL-CHI", event_ticker="KXNBAGAME-26DEC29CHIDAL", yes_bid=0.4, yes_ask=0.41,
                      no_ask=0.6, yes_bid_size=9, yes_ask_size=9)
        found = make_desk().update(NOW, board(home=80, away=55), state(), [], [market])["rows"][0]
        assert found["p_yes"] < 0.1 and found["lead"] == -25


class FakeKalshi:
    """Answers like Kalshi's live data, for one game."""

    def __init__(self):
        self.details = {}

    def get_json(self, path, params):
        if path == "/milestones":
            assert params["related_event_ticker"] == "KXNBAGAME-26DEC29CHIDAL"
            return {"milestones": [dict(id="M1", type="basketball_game")]}
        assert (path, params["milestone_ids"]) == ("/live_data/batch", ["M1"])
        return {"live_datas": [dict(milestone_id="M1", details=self.details)]}

    def play(self, period, clock, minutes, home=0, away=0, **more):
        stats = {"u1": dict(minutes=minutes, points=8, rebounds=3, assists=1, field_goals_attempted=6,
                              field_goals_made=3, three_points_made=0, free_throws_made=2),
                 "u2": dict(minutes=5, points=1), "u3": dict(minutes=0)}
        self.details = dict(period=period, period_remaining_time=clock, home_points=home, away_points=away,
                            status="inprogress", player_stats=stats) | more


class TestFeed:
    def make(self):
        kalshi = FakeKalshi()
        feed = KalshiFeed(kalshi)
        feed.follow([GAME])
        feed.learn_names([replace(prop(0.5, 0.52), player_uuid="u1"), replace(prop(0.5, 0.52), player_name="Bench Man", player_uuid="u3")])
        return kalshi, feed

    def test_reads_scores_and_players(self):
        kalshi, feed = self.make()
        kalshi.play(2, "6:00", 14, home=40, away=35)
        kalshi.details["player_stats"]["u1"]["disputed_stats"] = ["assists", "points_rebounds_assists"]
        [game], states = feed.read()
        assert (game["status"], game["text"], game["home"], game["home_score"]) == (2, "Q2 6:00", "DAL", 40)
        players = states["G1"].players
        assert states["G1"].now == 1080 and list(players) == [name_key("Star Man")]  # one has no market, one has not played
        assert players[name_key("Star Man")] == BoxLine(14, 8, 3, 1, 6, 2, 0, None, frozenset({"ast"}))  # fouls left out means none

    def test_points_must_add_up(self):
        fine = dict(minutes=9, points=7, field_goals_made=2, three_points_made=1, free_throws_made=2)
        assert not read_line(fine).disputed
        assert read_line(fine | dict(three_points_made=0)).disputed == {"pts"}
        assert read_line(fine | dict(disputed_stats=["field_goals_made"])).disputed == {"pts"}

    def test_remembers_who_has_been_playing(self):
        kalshi, feed = self.make()
        kalshi.play(2, "6:00", 14, home=40, away=35)
        feed.read()
        kalshi.play(2, "4:00", 16, home=44, away=35)
        assert feed.read()[1]["G1"].players[name_key("Star Man")].gained == 2
        kalshi.play(2, "2:00", 16, home=44, away=35)
        assert feed.read()[1]["G1"].players[name_key("Star Man")].gained == 0
        kalshi.play(2, "0:00", 16, home=50, away=35)
        assert feed.read()[1]["G1"].run == 10

    def test_not_started_late_or_over(self):
        kalshi, feed = self.make()
        kalshi.play(0, "12:00", 0, status="scheduled")
        scores, states = feed.read()
        assert scores[0]["status"] == 1 and not states
        kalshi.play(3, "1:00", 20, live_data_delayed=True)
        scores, states = feed.read()
        assert scores[0]["status"] == 2 and not states
        kalshi.play(4, "0:00", 33, status="closed")
        scores, states = feed.read()
        assert scores[0]["status"] == 3 and states["G1"].players


def test_live_record():
    conn = connect(":memory:")
    live_log.prepare(conn)
    base = dict(game_id="G1", player_id=10, stat="pts", threshold=20, p_yes=0.7, yes_bid=0.5, yes_ask=0.52, live=True, ticker="T")
    assert live_log.save_forecasts(conn, NOW, [base, dict(base, ticker="U", live=False)], {"G1": 20.0}) == 1
    live_log.save_alerts(conn, [dict(time=NOW, kind="pick", title="x", row=dict(base, side="YES", price=0.5))])
    assert live_log.record(conn)["forecasts"] == 0  # not finished yet
    columns = [c[1] for c in conn.execute("PRAGMA table_info(player_game_logs)")]
    values = {c: 0 for c in columns} | dict(player_id=10, game_id="G1", pts=22, game_date="2026-12-29", season="2026-27",
                                            season_type="Regular Season", player_name="Star Man", team_abbr="DAL", opponent_abbr="CHI")
    conn.execute(f"INSERT INTO player_game_logs ({','.join(columns)}) VALUES ({','.join('?' * len(columns))})", [values[c] for c in columns])
    result = live_log.record(conn)
    assert (result["forecasts"], result["alerts"], result["won"]) == (1, 1, 1) and result["profit"] == pytest.approx(0.48, abs=0.01)
