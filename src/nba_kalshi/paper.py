"""A pretend account that follows the live desk's picks, to see what real money would have done.

No order is ever sent. To stay honest, the account:
- buys only a pick that has lasted over a minute, at the asking price shown at that later moment
- never buys more contracts than were on offer, and pays Kalshi's fee on every buy and sell
- settles on Kalshi's own payouts, so a player who sits out is treated as Kalshi treats him
Combos are left out: their prices are private quotes, so any price here would be made up.
"""

from __future__ import annotations

import sqlite3
from datetime import date, datetime, timedelta, timezone

from nba_kalshi.evaluation.metrics import bootstrap_by_group
from nba_kalshi.live import ROUNDS_BEFORE_ALERT, SELL_MARGIN, blended, cents, key
from nba_kalshi.markets.economics import trading_fee
from nba_kalshi.recommend import MAX_PER_GAME, Pick

STAKE_SHARE = 0.10  # of the account per bet, so that one bad night cannot empty it
MOST_PER_BET = 4.99  # dollars, fee included
PREGAME_MINUTES = 60  # buy pregame picks only this close to tip-off, when most injury news is out

SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_accounts (
    id INTEGER PRIMARY KEY, start_date TEXT NOT NULL, days INTEGER NOT NULL, cash REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS paper_nights (account INTEGER NOT NULL, day TEXT NOT NULL, PRIMARY KEY (account, day));
CREATE TABLE IF NOT EXISTS paper_trades (
    id INTEGER PRIMARY KEY, account INTEGER NOT NULL, day TEXT NOT NULL, opened_at TEXT NOT NULL,
    game_id TEXT NOT NULL, player_id TEXT NOT NULL, ticker TEXT NOT NULL, side TEXT NOT NULL, title TEXT NOT NULL,
    live INTEGER NOT NULL,           -- 1 if bought during the game, 0 if before it
    contracts INTEGER NOT NULL, price REAL NOT NULL, fee REAL NOT NULL,
    expected REAL NOT NULL,          -- profit in dollars the bot expected when it bought
    closed_at TEXT, how TEXT,        -- 'sold' or 'settled'
    received REAL                    -- dollars back, after any selling fee
);
"""


def open_account(conn: sqlite3.Connection, start: date, days: int, cash: float) -> None:
    conn.executescript(SCHEMA)
    with conn:
        conn.execute("INSERT INTO paper_accounts (start_date, days, cash) VALUES (?, ?, ?)", (start.isoformat(), days, cash))


def contracts_for(budget: float, price: float, on_offer: float) -> int:
    """The most contracts that fit in the budget, fee included."""
    count = int(min(budget / price, on_offer))
    while count > 0 and count * price + trading_fee(price, count) > budget + 1e-9:
        count -= 1
    return count


class PaperAccount:
    """The newest account in the database."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        conn.executescript(SCHEMA)
        self.conn = conn
        self.info = conn.execute("SELECT * FROM paper_accounts ORDER BY id DESC LIMIT 1").fetchone()

    @property
    def last_day(self) -> str:
        return (date.fromisoformat(self.info["start_date"]) + timedelta(days=self.info["days"] - 1)).isoformat()

    def running(self, day: str) -> bool:
        return self.info is not None and self.info["start_date"] <= day <= self.last_day

    def trades(self, where: str = "1") -> list[sqlite3.Row]:
        return self.conn.execute(f"SELECT * FROM paper_trades WHERE account = ? AND {where} ORDER BY id", (self.info["id"],)).fetchall()

    def cash(self) -> float:
        spent = sum(t["contracts"] * t["price"] + t["fee"] - (t["received"] or 0) for t in self.trades())
        return round(self.info["cash"] - spent, 2)

    # ---------- one round ----------

    def update(self, now: datetime, day: str, picks: list[Pick], rows: list[dict], rounds: dict[str, int],
               starts: dict[str, datetime]) -> None:
        if self.info is None:
            return
        self._sell(now, {r["ticker"]: r for r in rows})
        if not self.running(day):
            return
        with self.conn:
            self.conn.execute("INSERT OR IGNORE INTO paper_nights VALUES (?, ?)", (self.info["id"], day))
        for pick in picks:  # best first
            row = pick.row
            soon = row["live"] or (row["game_id"] in starts and starts[row["game_id"]] - now <= timedelta(minutes=PREGAME_MINUTES))
            if soon and rounds.get(key(pick), 0) > ROUNDS_BEFORE_ALERT:  # one round after the alert: nobody buys instantly
                self._buy(now, day, pick)

    def _buy(self, now: datetime, day: str, pick: Pick) -> None:
        row, side = pick.row, pick.side
        in_game = [t for t in self.trades() if t["game_id"] == row["game_id"]]
        if len(in_game) >= MAX_PER_GAME or str(row["player_id"]) in {t["player_id"] for t in in_game}:
            return
        cash = self.cash()
        tied_up = sum(t["contracts"] * t["price"] + t["fee"] for t in self.trades("closed_at IS NULL"))
        budget = min(STAKE_SHARE * (cash + tied_up), MOST_PER_BET, cash)
        on_offer = row["yes_ask_size"] if side.side == "YES" else row["yes_bid_size"]  # buying NO matches a YES bid
        count = contracts_for(budget, side.ask_price, on_offer or 0)
        if not count:
            return
        fee = trading_fee(side.ask_price, count)
        expected = count * (side.p_win - side.ask_price) - fee
        with self.conn:
            self.conn.execute(
                "INSERT INTO paper_trades (account, day, opened_at, game_id, player_id, ticker, side, title, live, contracts, price, fee, "
                "expected) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (self.info["id"], day, _stamp(now), row["game_id"], str(row["player_id"]), row["ticker"], side.side,
                 f"{side.side} on {row['title']}", int(row["live"]), count, side.ask_price, fee, expected))

    def _sell(self, now: datetime, rows: dict[str, dict]) -> None:
        """Sell when the desk would say so: someone offers more than we think it is worth."""
        for trade in self.trades("closed_at IS NULL"):
            row = rows.get(trade["ticker"])
            if row is None:
                continue
            yes = trade["side"] == "YES"
            offer = row["yes_bid"] if yes else round(1 - row["yes_ask"], 4)
            size = (row["yes_bid_size"] if yes else row["yes_ask_size"]) or 0
            if not 0 < offer < 1 or size < trade["contracts"]:
                continue
            received = trade["contracts"] * offer - trading_fee(offer, trade["contracts"])
            if received / trade["contracts"] >= blended(row, trade["side"]) + SELL_MARGIN:
                self._close(now, trade["id"], "sold", received)

    def settle(self, now: datetime, client) -> None:
        """Close trades whose market has paid out. Works days later too, if the program was closed."""
        waiting = self.trades("closed_at IS NULL") if self.info is not None else []
        tickers = sorted({t["ticker"] for t in waiting})
        paid = {}
        for i in range(0, len(tickers), 50):
            for m in client.get_json("/markets", {"tickers": ",".join(tickers[i:i + 50]), "limit": 50})["markets"]:
                if m["status"] == "finalized" and m.get("settlement_value_dollars") not in (None, ""):
                    paid[m["ticker"]] = float(m["settlement_value_dollars"])
        for trade in waiting:
            if trade["ticker"] in paid:
                value = paid[trade["ticker"]]
                self._close(now, trade["id"], "settled", trade["contracts"] * (value if trade["side"] == "YES" else 1 - value))

    def _close(self, now: datetime, number: int, how: str, received: float) -> None:
        with self.conn:
            self.conn.execute("UPDATE paper_trades SET closed_at = ?, how = ?, received = ? WHERE id = ?",
                              (_stamp(now), how, round(received, 4), number))

    # ---------- results ----------

    def summary(self) -> dict:
        closed, still_open = self.trades("closed_at IS NOT NULL"), self.trades("closed_at IS NULL")
        profits = [profit(t) for t in closed]
        out = dict(start=self.info["cash"], cash=self.cash(), open=still_open, closed=closed, profit=sum(profits),
                   won=sum(p > 0 for p in profits), expected=sum(t["expected"] for t in closed),
                   nights=self.conn.execute("SELECT COUNT(*) FROM paper_nights WHERE account = ?", (self.info["id"],)).fetchone()[0])
        games = [t["game_id"] for t in closed]
        if len(set(games)) >= 5:  # with fewer games the range means nothing
            _, low, high = bootstrap_by_group(profits, games)
            out["low"], out["high"] = low * len(profits), high * len(profits)
        return out

    def page(self, day: str) -> dict:
        """What the live page shows."""
        if self.info is None:
            return dict(title="No paper account yet", lines=[], bets=[])
        s = self.summary()
        tied_up = sum(t["contracts"] * t["price"] + t["fee"] for t in s["open"])
        state = (f"Starts {self.info['start_date']}." if day < self.info["start_date"] else
                 f"The {self.info['days']} days are over." if day > self.last_day else f"Runs until {self.last_day}.")
        lines = [f"${s['cash']:.2f} cash and ${tied_up:.2f} in open bets. {state}",
                 f"{len(s['closed'])} bets finished, {s['won']} made money, {s['profit']:+.2f} dollars after fees."]
        bets = [f"{t['contracts']} × {t['title']} at {cents(t['price'])}: " +
                ("open" if t["closed_at"] is None else f"{t['how']}, {profit(t):+.2f} dollars") for t in self.trades()[-6:][::-1]]
        return dict(title=f"${s['start']:.2f} is now ${s['start'] + s['profit']:.2f}", lines=lines, bets=bets)


def profit(trade: sqlite3.Row) -> float:
    return trade["received"] - trade["contracts"] * trade["price"] - trade["fee"]


def _stamp(now: datetime) -> str:
    return now.astimezone(timezone.utc).isoformat(timespec="seconds")
