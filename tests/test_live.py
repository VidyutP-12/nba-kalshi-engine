from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from nba_kalshi.combos import MARGIN, build_combos, highest_price
from nba_kalshi.data.live_feed import follow_game, scoreboard
from nba_kalshi.data.play_by_play import Game, elapsed_seconds, replay
from nba_kalshi.forecasting import Pregame
from nba_kalshi.live import Desk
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
        assert elapsed_seconds(2, "PT06M00.00S") == 1080
        assert elapsed_seconds(5, "PT05M00.00S") == 2880  # overtime is 5 minutes
        with pytest.raises(ValueError):
            elapsed_seconds(1, "12:00")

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

    def test_recent_points_forget_the_past(self):
        game = Game()
        game.apply(EVENTS[0])
        assert game.recent_points(game.players[10]) == 2
        game.now += 400
        assert game.recent_points(game.players[10]) == 0


class TestModels:
    def test_win_probability(self):
        assert home_win_probability(0, 2880, 0) == pytest.approx(0.5)
        assert home_win_probability(10, 120, 0) > 0.95 > home_win_probability(10, 2400, 0) > 0.6
        assert home_win_probability(0, 2880, margin_from_price(0.7)) == pytest.approx(0.7)

    def test_blowout_and_fouls_lower_a_stars_rest(self):
        def rest(lead=0, fouls=2):  # a 25-point scorer, start of the fourth quarter
            row = features(20, 25, 35, 27, 1, fouls, 15, 5, 5, lead, 0, 12)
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
        x = features(*(rng.uniform(0, 30, 3000) for _ in range(11)), rng.uniform(2, 45, 3000))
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


def state(points=14):
    game = Game()
    game.apply(event("PT11M00.00S", "2pt", 10, made="Missed"))
    game.players[10].pts, game.now = points, 1500.0
    return {"G1": game}


def prop(bid, ask, threshold=25):
    return PropMarket(f"P{threshold}", "KXNBAPTS-26DEC29CHIDAL", "KXNBAPTS", "pts", "Star Man", threshold, "open", bid, ask,
                      1 - ask, 1 - bid, 100, 100, 0, 0, "", "")


class TestDesk:
    def fair(self):
        return make_desk().update(NOW, board(), state(), [prop(0.5, 0.52)], [])["rows"][0]["p_yes"]

    def test_alert_needs_two_rounds_and_does_not_repeat(self):
        desk, bid = make_desk(), round(self.fair() - 0.13, 2)
        prices = [prop(bid, bid + 0.01)]
        assert not desk.update(NOW, board(), state(), prices, [])["alerts"]
        assert len(desk.update(NOW, board(), state(), prices, [])["alerts"]) == 1
        assert len(desk.update(NOW + timedelta(minutes=5), board(), state(), prices, [])["alerts"]) == 1

    def test_no_forecast_without_play_by_play_or_near_the_end(self):
        assert not make_desk().update(NOW, board(), {}, [prop(0.5, 0.52)], [])["rows"]
        late = state()
        late["G1"].now = 2800.0
        assert not make_desk().update(NOW, board(), late, [prop(0.5, 0.52)], [])["rows"]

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


def test_feed_parsing():
    team = lambda name, score: dict(teamTricode=name, score=score)
    pages = {
        "scoreboard/todaysScoreboard_00.json": {"scoreboard": {"games": [dict(
            gameId="G1", gameStatus=2, gameStatusText="Q1 5:00 ", gameTimeUTC="x", period=1, gameClock="PT04M00.00S",
            homeTeam=team("DAL", 2), awayTeam=team("CHI", 0))]}},
        "playbyplay/playbyplay_G1.json": {"game": {"actions": EVENTS[::-1]}},
    }

    class Reply:
        def __init__(self, page):
            self.page = page

        def raise_for_status(self):
            pass

        def json(self):
            return self.page

    get = lambda url, **_: Reply(pages[url.split("liveData/")[1]])
    game = scoreboard(get)[0]
    assert (game["home"], game["home_score"], game["elapsed"], game["text"]) == ("DAL", 2, 480, "Q1 5:00")
    assert follow_game(game, get).now == 480  # the scoreboard's clock is ahead of the last event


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
