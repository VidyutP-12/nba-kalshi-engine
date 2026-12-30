"""Tests for the recommender's rules and its explanations."""

import pytest

from nba_kalshi.recommend import MAX_PER_GAME, choose, evaluate, explain


def market(p_yes, bid=0.44, ask=0.46, **changes) -> dict:
    row = dict(ticker="T", game_id="G1", player_id=1, player_name="A", stat="pts", threshold=20, mean=20.0,
               p_yes=p_yes, yes_bid=bid, yes_ask=ask, no_ask=round(1 - bid, 2), yes_bid_size=500, yes_ask_size=500)
    return {**row, **changes}


def test_value_is_worked_out_halfway_to_the_market():
    pick, _ = evaluate(market(0.59))
    assert pick.side.side == "YES"
    assert pick.side.p_win == pytest.approx((0.59 + 0.45) / 2)
    assert pick.side.expected_value == pytest.approx(0.52 - 0.46 - 0.02)  # chance minus price minus fee


def test_picks_no_when_we_are_below_the_market():
    pick, _ = evaluate(market(0.31))
    assert pick.side.side == "NO"
    assert pick.ours == pytest.approx(0.69) and pick.market == pytest.approx(0.55)


@pytest.mark.parametrize("row, reason", [
    (market(0.46), "not enough value"),
    (market(0.75), "disagree too much"),
    (market(0.59, bid=0.38, ask=0.52), "spread"),
    (market(0.59, no_ask=None), "no price"),
    (market(0.15, bid=0.05, ask=0.06), "too close to 0 or 1"),
])
def test_left_out(row, reason):
    pick, why = evaluate(row)
    assert pick is None and reason in why


def test_choose_limits_picks_per_player_and_game():
    rows = [market(0.55 + i / 100, ticker=f"T{i}", player_id=i // 2) for i in range(5)]  # 5 markets, 3 players, 1 game
    picks, left_out = choose(rows)
    assert [p.row["ticker"] for p in picks] == ["T4", "T3"]  # best value first
    assert len(picks) == MAX_PER_GAME
    assert sum(left_out.values()) == 3


def test_no_opportunities_is_an_answer():
    assert choose([market(0.45)])[0] == []


def test_facts_become_reasons_or_risks_depending_on_the_side():
    facts = dict(pts_season=18.0, pts_last5=22.0, minutes_last3=34.0, minutes_season=28.0, extra_missing_pts=0.0,
                 opp_def=1.05, team_pace=1.0, opp_pace=1.0, games_before=30)
    yes, _ = evaluate(market(0.59))
    no, _ = evaluate(market(0.31))
    reasons, against = explain(yes, facts, "questionable")
    assert any("Minutes are up" in r for r in reasons) and any("5% more" in r for r in reasons)
    assert any("questionable" in a for a in against)
    reasons, against = explain(no, facts)
    assert not any("Minutes" in r for r in reasons)
    assert any("Minutes are up" in a for a in against)
