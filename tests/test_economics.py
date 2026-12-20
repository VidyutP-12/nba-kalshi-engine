"""Tests for nba_kalshi.markets.economics.

Run from the project root with:  pytest
"""

import pytest

from nba_kalshi.markets.economics import (
    best_side,
    break_even_probability,
    evaluate_side,
    expected_value,
    gross_multiplier,
    trading_fee,
)


class TestTradingFee:
    def test_fee_at_fifty_cents_is_two_cents(self):
        # 0.07 * 0.5 * 0.5 = 0.0175 -> rounds up to $0.02
        assert trading_fee(0.50) == pytest.approx(0.02)

    def test_fee_is_symmetric_in_price(self):
        # P * (1 - P) is the same for P and 1 - P.
        assert trading_fee(0.30) == trading_fee(0.70)

    def test_fee_for_many_contracts_is_rounded_once(self):
        # 100 * 0.0175 = 1.75 exactly, no extra rounding per contract.
        assert trading_fee(0.50, contracts=100) == pytest.approx(1.75)

    def test_fee_never_zero_for_valid_price(self):
        assert trading_fee(0.01) == pytest.approx(0.01)

    @pytest.mark.parametrize("bad_price", [0.0, 1.0, -0.2, 1.5])
    def test_invalid_price_raises(self, bad_price):
        with pytest.raises(ValueError):
            trading_fee(bad_price)

    def test_invalid_contracts_raises(self):
        with pytest.raises(ValueError):
            trading_fee(0.5, contracts=0)


class TestExpectedValue:
    def test_fair_price_without_edge_loses_the_fee(self):
        # If the model agrees with the price, the fee makes EV negative.
        assert expected_value(0.50, 0.50) == pytest.approx(-0.02)

    def test_positive_edge(self):
        # 60% to win, pay 0.50 + 0.02 fee -> EV = 0.60 - 0.52 = 0.08
        assert expected_value(0.60, 0.50) == pytest.approx(0.08)

    def test_high_probability_can_still_be_negative_ev(self):
        # Wins 90% of the time but costs 0.95 + 0.01 fee.
        assert expected_value(0.90, 0.95) < 0

    def test_break_even_matches_zero_ev(self):
        price = 0.37
        be = break_even_probability(price)
        assert expected_value(be, price) == pytest.approx(0.0)

    def test_gross_multiplier_near_two_for_fifty_cents(self):
        assert gross_multiplier(0.48) == pytest.approx(1 / 0.50)


class TestEvaluateSide:
    def test_no_side_uses_complement_probability(self):
        result = evaluate_side("NO", p_yes=0.35, ask_price=0.60)
        assert result.p_win == pytest.approx(0.65)

    def test_cheaper_side_is_not_automatically_better(self):
        # Model says P(YES)=0.35. YES costs 0.30, NO costs 0.72.
        yes = evaluate_side("YES", p_yes=0.35, ask_price=0.30)
        no = evaluate_side("NO", p_yes=0.35, ask_price=0.72)
        # Here the cheap YES has positive EV and the expensive NO is negative.
        assert yes.expected_value > 0
        assert no.expected_value < 0

    def test_invalid_side_raises(self):
        with pytest.raises(ValueError):
            evaluate_side("MAYBE", p_yes=0.5, ask_price=0.5)  # type: ignore[arg-type]

class TestBestSide:
    def test_picks_yes_when_only_yes_is_positive(self):
        # 60% to win, YES costs 0.50 + 0.02 fee -> EV = +0.08
        result = best_side(0.60, 0.50, 0.52)
        assert result is not None
        assert result.side == "YES"

    def test_both_sides_negative(self):
        result = best_side(0.40, 0.45, 0.70)
        assert result is None