"""Combine picks from different games into one combo (a parlay). It never places a trade.

Why only different games: players in one game help and hurt each other, so multiplying their
chances would be wrong. Results in two different games are close to independent.

Why games at about the same time: a combo can only be sold as a whole, and only while
someone is quoting it. If the games overlap, all legs are live together.

Kalshi has no public price for a combo. You ask, and a trader quotes one. So we work out the most
that is worth paying, and the rule is simple: over that, say no.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from math import floor, prod

from nba_kalshi.markets.economics import cost_per_contract
from nba_kalshi.recommend import Pick

MAX_LEGS = 3
START_WINDOW = 45  # minutes between the first and last tip-off
MARGIN = 0.05  # we want at least 5% expected return, because every leg adds its own error
LEG_PRICE = (0.30, 0.88)
MIN_PRICE = 0.15  # longer shots than this are hard to sell again, and small errors ruin them
MAX_STAKE = 5.00


@dataclass(frozen=True)
class Combo:
    legs: tuple[Pick, ...]
    chance: float  # all legs win, using our probability averaged with Kalshi's
    leg_prices: float  # what the legs cost multiplied together: roughly the quote to expect
    most_to_pay: float  # in dollars per contract, before the fee

    @property
    def expected_return(self) -> float:
        """Per dollar, if the quote equals the legs multiplied together."""
        return self.chance / cost_per_contract(self.leg_prices, 100) - 1

    @property
    def pays(self) -> float:
        return 1 / cost_per_contract(self.leg_prices, 100)

    def contracts(self, stake: float = MAX_STAKE) -> int:
        return floor(stake / cost_per_contract(self.leg_prices, 100))


def highest_price(chance: float) -> float:
    """The highest whole-cent price that still leaves MARGIN after the fee. 0 if there is none."""
    cents = floor(chance * 100)
    while cents > 0 and chance / cost_per_contract(cents / 100, 100) - 1 < MARGIN:
        cents -= 1
    return cents / 100


def build_combos(picks: list[Pick], starts: dict[str, datetime], limit: int = 4) -> list[Combo]:
    """The best combos of 2 to MAX_LEGS picks, no two sharing more than one leg.

    ``starts`` maps game_id to tip-off time.
    """
    usable = [p for p in picks if LEG_PRICE[0] <= p.side.ask_price <= LEG_PRICE[1] and p.row["game_id"] in starts][:14]
    found = []
    for size in range(2, MAX_LEGS + 1):
        for legs in combinations(usable, size):
            times = [starts[p.row["game_id"]] for p in legs]
            if len({p.row["game_id"] for p in legs}) < size or (max(times) - min(times)).total_seconds() > START_WINDOW * 60:
                continue
            chance, price = prod(p.side.p_win for p in legs), prod(p.side.ask_price for p in legs)
            combo = Combo(legs, chance, price, highest_price(chance))
            if price >= MIN_PRICE and combo.most_to_pay >= price:
                found.append(combo)
    found.sort(key=lambda c: -c.expected_return)
    chosen: list[Combo] = []
    for combo in found:
        tickers = {p.row["ticker"] for p in combo.legs}
        if all(len(tickers & {p.row["ticker"] for p in other.legs}) <= 1 for other in chosen):
            chosen.append(combo)
        if len(chosen) == limit:
            break
    return chosen
