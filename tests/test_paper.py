from datetime import date, datetime, timedelta, timezone

import pytest

from nba_kalshi.live import ROUNDS_BEFORE_ALERT, key
from nba_kalshi.markets.economics import trading_fee
from nba_kalshi.paper import MOST_PER_BET, PaperAccount, contracts_for, open_account
from nba_kalshi.recommend import evaluate
from nba_kalshi.storage.db import connect

NOW = datetime(2026, 12, 30, 20, 0, tzinfo=timezone.utc)
DAY = "2026-12-30"


def row(player="a", game="G1", p=0.60, bid=0.48, ask=0.50, live=True, size=100):
    return dict(ticker=f"T-{player}", game_id=game, player_id=player, player_name=player, stat="pts", threshold=20, mean=20.0,
                p_yes=p, yes_bid=bid, yes_ask=ask, no_ask=1 - bid, yes_bid_size=size, yes_ask_size=size, live=live, title=player)


def make(cash=24.0):
    conn = connect(":memory:")
    open_account(conn, date(2026, 12, 30), 7, cash)
    return PaperAccount(conn)


def play(account, rows, day=DAY, rounds=ROUNDS_BEFORE_ALERT + 1, starts=None):
    picks = [evaluate(r)[0] for r in rows]
    picks = [p for p in picks if p]
    account.update(NOW, day, picks, rows, {key(p): rounds for p in picks}, starts or {})


class FakeKalshi:
    def __init__(self, **paid):
        self.paid = paid

    def get_json(self, path, params):
        return {"markets": [dict(ticker=t, status="finalized" if t[2:] in self.paid else "active",
                                 settlement_value_dollars=self.paid.get(t[2:])) for t in params["tickers"].split(",")]}


def test_contracts_fit_the_budget_with_the_fee():
    count = contracts_for(2.40, 0.50, 100)
    assert count * 0.5 + trading_fee(0.5, count) <= 2.40 < (count + 1) * 0.5 + trading_fee(0.5, count + 1)
    assert contracts_for(2.40, 0.50, 2) == 2 and contracts_for(0.30, 0.50, 100) == 0


def test_buys_late_and_small():
    account = make()
    play(account, [row()], rounds=ROUNDS_BEFORE_ALERT)
    assert not account.trades()  # the alert has only just come
    play(account, [row()])
    [trade] = account.trades()
    assert (trade["side"], trade["price"], trade["contracts"]) == ("YES", 0.50, 4)
    assert account.cash() == pytest.approx(24 - 2.0 - trading_fee(0.5, 4))
    play(account, [row()])
    assert len(account.trades()) == 1  # never the same player twice in a game


def test_limits():
    rich = make(cash=500)
    play(rich, [row(size=1000)])
    assert rich.trades()[0]["contracts"] * 0.5 + rich.trades()[0]["fee"] <= MOST_PER_BET
    account = make()
    play(account, [row("a"), row("b"), row("c")])
    assert len(account.trades()) == 2  # at most two in one game
    for i in range(40):
        play(account, [row(f"p{i}", game=f"X{i}")])
    assert account.cash() >= 0


def test_only_during_its_week_and_close_to_tip_off():
    account = make()
    play(account, [row()], day="2026-12-29")
    play(account, [row()], day="2027-01-06")
    play(account, [row(live=False)], starts={"G1": NOW + timedelta(hours=3)})
    assert not account.trades()
    play(account, [row(live=False)], starts={"G1": NOW + timedelta(minutes=30)})
    assert len(account.trades()) == 1 and account.last_day == "2027-01-05"


def test_settles_like_kalshi():
    account = make()
    play(account, [row("a"), row("b", p=0.38), row("c", game="G2"), row("d", game="G2")])
    account.settle(NOW, FakeKalshi(a="1.0000", b="1.0000", c="0.6600"))
    got = {t["player_id"]: t["received"] for t in account.trades()}
    assert account.trades()[1]["side"] == "NO"
    assert got == {"a": 4, "b": 0, "c": pytest.approx(4 * 0.66), "d": None}  # c never played, d is not over
    s = account.summary()
    assert (len(s["closed"]), len(s["open"]), s["won"]) == (3, 1, 2)
    cost = sum(t["contracts"] * t["price"] + t["fee"] for t in s["closed"])
    assert s["profit"] == pytest.approx(4 + 4 * 0.66 - cost)
    assert "is now" in account.page(DAY)["title"]


def test_sells_when_the_offer_beats_our_number():
    account = make()
    play(account, [row()])
    play(account, [row(p=0.60, bid=0.62, ask=0.64)])
    assert account.trades()[0]["closed_at"] is None  # the offer is fair, so hold
    play(account, [row(p=0.50, bid=0.70, ask=0.71)], day="2027-01-06")  # still sells after the week is over
    trade = account.trades()[0]
    assert trade["how"] == "sold" and trade["received"] == pytest.approx(4 * 0.70 - trading_fee(0.70, 4))
