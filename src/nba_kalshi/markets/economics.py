"""Contract economics for Kalshi binary markets.

A Kalshi binary contract pays $1.00 if it settles in your favor and $0.00
otherwise. Everything in this module is pure math on prices and
probabilities: no network calls, no pandas. That makes it easy to test and
easy to reuse from the recommendation engine later.

Vocabulary used throughout the project
--------------------------------------
price (P)            What you pay per contract, in dollars, 0 < P < 1.
fee                  Kalshi's trading fee for the order (see ``trading_fee``).
cost                 price + fee per contract: the total you put at risk.
p_win                Model's probability that YOUR side (YES or NO) wins.
implied probability  The probability at which the price is "fair" (= price).
break-even prob      The p_win at which expected value is exactly zero.
gross multiplier     Payout / cost if you win (a $0.50 contract ~ 2x).
net profit (win)     1.00 - cost.
expected value (EV)  p_win * 1.00 - cost, per contract.

Note the difference between p_win and EV: a 90% favorite priced at $0.95
wins 90% of the time but loses money on average.
"""



from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

Side = Literal["YES", "NO"]

PAYOUT = 1.00  # A winning Kalshi contract pays exactly $1.00.

# Kalshi's published taker fee coefficient: fee = ceil(0.07 * C * P * (1 - P)).
# Some series have a multiplier in the fee schedule; check it per series.
TAKER_FEE_RATE = 0.07


def _validate_price(price: float) -> None:
    """Raise ValueError unless 0 < price < 1."""
    if not (0.0 < price < 1.0):
        raise ValueError(f"price must be strictly between 0 and 1, got {price!r}")


def _validate_probability(p: float) -> None:
    """Raise ValueError unless 0 <= p <= 1."""
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"probability must be between 0 and 1, got {p!r}")


def trading_fee(
    price: float,
    contracts: int = 1,
    rate: float = TAKER_FEE_RATE,
    multiplier: float = 1.0,
) -> float:
    """Return Kalshi's trading fee in dollars for an order.

    Formula from Kalshi's fee schedule:
        fee = round_up_to_cent(multiplier * rate * C * P * (1 - P))

    P * (1 - P) is largest at P = 0.50, so fees are highest for
    coin-flip contracts and smallest near $0.01 or $0.99.

    We round UP to the next cent, which is conservative (it can only
    overstate the fee, never understate it).

    Args:
        price: Contract price in dollars (0 < price < 1).
        contracts: Number of contracts in the order (>= 1).
        rate: Fee coefficient (0.07 for taker orders).
        multiplier: Series-specific multiplier from the fee schedule.
    """
    _validate_price(price)
    if contracts < 1:
        raise ValueError(f"contracts must be >= 1, got {contracts!r}")
    raw = multiplier * rate * contracts * price * (1.0 - price)
    # Round to 10 decimals first so floating-point noise like 0.0700000001
    # does not get bumped up an extra cent by ceil().
    return math.ceil(round(raw * 100, 10)) / 100


def cost_per_contract(price: float, contracts: int = 1, **fee_kwargs: float) -> float:
    """Return the all-in cost of one contract (price + its share of the fee)."""
    fee = trading_fee(price, contracts, **fee_kwargs)
    return price + fee / contracts


def expected_value(p_win: float, price: float, contracts: int = 1, **fee_kwargs: float) -> float:
    """Expected profit per contract, in dollars, after fees.

    EV = p_win * PAYOUT - cost

    This is the expectation of a two-outcome random variable:
    with probability p_win you gain (1 - cost); otherwise you lose cost.
    """
    _validate_probability(p_win)
    return p_win * PAYOUT - cost_per_contract(price, contracts, **fee_kwargs)


def break_even_probability(price: float, contracts: int = 1, **fee_kwargs: float) -> float:
    """The p_win that makes EV exactly zero (= cost, since payout is $1)."""
    return cost_per_contract(price, contracts, **fee_kwargs) / PAYOUT


def gross_multiplier(price: float, contracts: int = 1, **fee_kwargs: float) -> float:
    """Payout divided by cost if the contract wins (e.g. 2.0 means 'about 2x')."""
    return PAYOUT / cost_per_contract(price, contracts, **fee_kwargs)


@dataclass(frozen=True)
class SideEvaluation:
    """Everything we know about buying one side of one market."""

    side: Side
    ask_price: float          # Price we would actually pay right now.
    p_win: float              # Model probability that this side wins.
    implied_probability: float
    break_even_probability: float
    edge: float               # p_win - break_even_probability
    expected_value: float     # Dollars per contract, after fees.
    expected_return: float    # EV / cost (e.g. 0.05 = +5% per dollar risked).
    gross_multiplier: float
    net_profit_if_win: float


def evaluate_side(side: Side, p_yes: float, ask_price: float, contracts: int = 1) -> SideEvaluation:
    """Evaluate buying ``side`` at ``ask_price`` given the model's P(YES).

    Both sides must be evaluated independently. P(NO) = 1 - P(YES), but the
    NO ask is NOT simply 1 - YES ask: the bid/ask spread makes buying both
    sides cost more than $1 in total.
    """
    _validate_probability(p_yes)
    if side not in ("YES", "NO"):
        raise ValueError(f"side must be 'YES' or 'NO', got {side!r}")
    p_win = p_yes if side == "YES" else 1.0 - p_yes
    cost = cost_per_contract(ask_price, contracts)
    ev = p_win * PAYOUT - cost
    be = cost / PAYOUT
    return SideEvaluation(
        side=side,
        ask_price=ask_price,
        p_win=p_win,
        implied_probability=ask_price,
        break_even_probability=be,
        edge=p_win - be,
        expected_value=ev,
        expected_return=ev / cost,
        gross_multiplier=PAYOUT / cost,
        net_profit_if_win=PAYOUT - cost,
    )

def best_side(p_yes: float, yes_ask: float, no_ask: float) -> SideEvaluation | None:
    """Return the side (YES or NO) with the higher positive expected value.

    Return None if neither side has positive EV (that means: no bet).
    """
    yes_result = evaluate_side("YES", p_yes, yes_ask)
    no_result = evaluate_side("NO", p_yes, no_ask)
    if yes_result.expected_value > 0 and yes_result.expected_value >= no_result.expected_value:
        return yes_result
    elif no_result.expected_value > 0:
        return no_result
    else:
        return None