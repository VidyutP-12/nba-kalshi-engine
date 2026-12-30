"""How the paper account is doing. No real money is involved.

Usage (from the project root, venv active):
    python scripts/paper_report.py                                      # results so far
    python scripts/paper_report.py --new --start 2026-12-30 --days 7 --cash 24   # open a new account
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, datetime, timezone

import requests

from nba_kalshi.config import load_settings
from nba_kalshi.live import cents
from nba_kalshi.markets.kalshi_client import KalshiClient
from nba_kalshi.paper import PaperAccount, open_account, profit
from nba_kalshi.storage.db import connect


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--new", action="store_true", help="open a new account (old ones stay in the database)")
    parser.add_argument("--start", type=date.fromisoformat, default=date.today())
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--cash", type=float, default=24.0)
    args = parser.parse_args(argv)
    conn = connect(load_settings().db_path)
    if args.new:
        open_account(conn, args.start, args.days, args.cash)
    account = PaperAccount(conn)
    if account.info is None:
        print("There is no paper account yet. Open one with --new.")
        return 1
    try:
        account.settle(datetime.now(timezone.utc), KalshiClient())
    except requests.RequestException:
        print("Kalshi did not answer, so the newest results may be missing. Try again in a minute.\n")
    s = account.summary()
    print(f"Paper account, {account.info['start_date']} to {account.last_day}. The program ran on {s['nights']} night(s).\n")
    for t in account.trades():
        result = "open" if t["closed_at"] is None else f"{t['how']:7} {profit(t):+6.2f}"
        print(f"{t['day']}  {'live' if t['live'] else 'before'}  {t['contracts']:3} x {t['title'][:44]:44} {cents(t['price']):>4}  {result}")
    print(f"\nStarted with ${s['start']:.2f}, now ${s['start'] + s['profit']:.2f}, plus {len(s['open'])} open bet(s).")
    print(f"{len(s['closed'])} finished, {s['won']} made money. The bot expected {s['expected']:+.2f} dollars and got {s['profit']:+.2f}.")
    if "low" in s:
        print(f"Allowing for luck, the true result could be anywhere from {s['low']:+.2f} to {s['high']:+.2f} dollars.")
        print("That range is all profit." if s["low"] > 0 else "That range is all loss." if s["high"] < 0 else
              "That includes both profit and loss, so this does not show yet whether the bot makes money.")
    else:
        print("Too few games so far to say how much of this is luck.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
