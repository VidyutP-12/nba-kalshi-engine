"""Turn raw Kalshi market JSON into a clean ``PropMarket`` object.

Example raw market (abridged, real shape):
    ticker        'KXNBAPTS-26DEC19CHIDAL-DALCFLAGG32-45'
    event_ticker  'KXNBAPTS-26DEC19CHIDAL'
    title         'Cooper Flagg: 45+ points'
    strike_type   'greater'      floor_strike 44.5
    yes_ask_dollars '0.4100'     no_ask_dollars '0.8900'  (strings!)

Threshold logic
    strike_type 'greater' with floor_strike 44.5 means YES iff points > 44.5,
    i.e. points >= 45. We always store the threshold as an integer k with
    the meaning "stat >= k", which is what our probability model outputs.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

from nba_kalshi.markets.kalshi_client import NBA_PROP_SERIES

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PropMarket:
    """One Kalshi player-prop market: 'Will <player> record <stat> >= <threshold>?'"""

    ticker: str
    event_ticker: str
    series_ticker: str
    stat: str                 # 'pts', 'reb' or 'ast'
    player_name: str
    threshold: int            # YES iff stat >= threshold
    status: str
    yes_bid: float | None     # dollars; None if nobody is bidding
    yes_ask: float | None
    no_bid: float | None
    no_ask: float | None
    yes_bid_size: float | None
    yes_ask_size: float | None
    volume: float | None
    open_interest: float | None
    close_time: str
    rules_primary: str
    player_uuid: str = ""     # Kalshi's id for the player, also used in its live box scores

    @property
    def spread(self) -> float | None:
        """YES ask minus YES bid: what you lose instantly by buying and selling back."""
        if self.yes_ask is None or self.yes_bid is None:
            return None
        return round(self.yes_ask - self.yes_bid, 4)


def _price(value: Any) -> float | None:
    """'0.4100' -> 0.41. Treat missing or 0 as 'no quote' (None)."""
    if value in (None, ""):
        return None
    price = float(value)
    return price if 0.0 < price < 1.0 else None


def _number(value: Any) -> float | None:
    return None if value in (None, "") else float(value)


def threshold_from_strike(strike_type: str, floor_strike: float) -> int:
    """Convert Kalshi's strike to an integer k meaning 'stat >= k'.

    Counting stats are integers, so:
        'greater' 44.5          -> stat > 44.5  -> stat >= 45
        'greater' 44            -> stat > 44    -> stat >= 45
        'greater_or_equal' 45   -> stat >= 45
    """
    if strike_type == "greater":
        return math.floor(floor_strike) + 1
    if strike_type == "greater_or_equal":
        return math.ceil(floor_strike)
    raise ValueError(f"Unsupported strike_type {strike_type!r}")


def player_from_title(title: str) -> str:
    """'Cooper Flagg: 45+ points' -> 'Cooper Flagg'."""
    name, sep, _ = title.rpartition(":")
    if not sep or not name.strip():
        raise ValueError(f"Cannot find a player name in title {title!r}")
    return name.strip()


def parse_market(raw: dict[str, Any]) -> PropMarket | None:
    """Parse one raw market. Returns None (and logs why) if it is not a supported prop."""
    series = raw.get("event_ticker", "").split("-")[0]
    stat = NBA_PROP_SERIES.get(series)
    if stat is None:
        logger.debug("Skipping %s: series %s not modeled", raw.get("ticker"), series)
        return None
    try:
        threshold = threshold_from_strike(raw["strike_type"], float(raw["floor_strike"]))
        player = player_from_title(raw.get("yes_sub_title") or raw["title"])
    except (KeyError, TypeError, ValueError) as exc:
        logger.warning("Skipping %s: %s", raw.get("ticker"), exc)
        return None

    return PropMarket(
        ticker=raw["ticker"],
        event_ticker=raw["event_ticker"],
        series_ticker=series,
        stat=stat,
        player_name=player,
        threshold=threshold,
        status=raw.get("status", ""),
        yes_bid=_price(raw.get("yes_bid_dollars")),
        yes_ask=_price(raw.get("yes_ask_dollars")),
        no_bid=_price(raw.get("no_bid_dollars")),
        no_ask=_price(raw.get("no_ask_dollars")),
        yes_bid_size=_number(raw.get("yes_bid_size_fp")),
        yes_ask_size=_number(raw.get("yes_ask_size_fp")),
        volume=_number(raw.get("volume_fp")),
        open_interest=_number(raw.get("open_interest_fp")),
        close_time=raw.get("close_time", ""),
        rules_primary=raw.get("rules_primary", ""),
        player_uuid=(raw.get("custom_strike") or {}).get("basketball_player", ""),
    )

def parse_event_ticker(event_ticker: str) -> tuple[date, str, str]:
    """'KXNBAPTS-26DEC19CHIDAL' -> (date(2026, 12, 19), 'CHI', 'DAL')"""
    try:
        _, rest = event_ticker.split("-")
        date_str = rest[0:7]
        away_team = rest[7:10]
        home_team = rest[10:13]
        game_date = datetime.strptime(date_str, "%y%b%d").date()
        return game_date, away_team, home_team
    except ValueError as exc:
        raise ValueError(f"Cannot parse event_ticker {event_ticker!r}") from exc

    """'KXNBAPTS-26DEC19CHIDAL' -> (date(2026, 12, 19), 'CHI', 'DAL')

    Kalshi lists the away team first: CHIDAL means CHI at DAL.
    """