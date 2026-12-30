"""Would buying underdogs before tip-off and selling early have made money?

Usage (from the project root, venv active):
    python scripts/test_underdogs.py

Downloads the minute-by-minute price of every finished game Kalshi still lists (slow the first
time, because we ask politely) and keeps it in data/price_history.json, so later runs only add new games.
Buys at the price really on offer, sells at the price really bid, and pays both fees.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime

import numpy as np

from nba_kalshi.config import load_settings
from nba_kalshi.markets.kalshi_client import KalshiClient
from nba_kalshi.markets.parsing import parse_event_ticker
from nba_kalshi.storage.db import connect

FEE = 0.07
GROUPS = ((0.02, 0.15), (0.15, 0.25), (0.25, 0.35), (0.35, 0.50))
PLANS = {"hold to the end": lambda ask: 9.0, "sell at double": lambda ask: 2 * ask, "sell at 50c": lambda ask: max(0.50, ask + 0.02)}


def fee(price: float) -> float:
    return FEE * price * (1 - price)


def download(client: KalshiClient, conn, history: dict, path) -> None:
    starts = {(g["game_date"], g["away_abbr"], g["home_abbr"]): g["tipoff_utc"] for g in conn.execute("SELECT * FROM schedule")}
    for market in client.get_markets("KXNBAGAME", status="settled"):
        ticker = market["ticker"]
        day, away, home = parse_event_ticker(market["event_ticker"])
        tipoff = starts.get((day.isoformat(), away, home))
        if ticker in history or not ticker.endswith(f"-{home}") or not tipoff or market["result"] not in ("yes", "no"):
            continue
        start = int(datetime.fromisoformat(tipoff).timestamp())
        page = client._get("/markets/candlesticks", dict(
            market_tickers=ticker, start_ts=start - 600, end_ts=start + 11400, period_interval=1, include_latest_before_start="true"))
        quotes = [(c["end_period_ts"] - start, float(c["yes_bid"].get("close_dollars") or 0), float(c["yes_ask"].get("close_dollars") or 1))
                  for m in page["markets"] for c in m["candlesticks"]]
        history[ticker] = dict(won=market["result"] == "yes", quotes=quotes)
        path.write_text(json.dumps(history), encoding="utf-8")
        time.sleep(0.5)


def both_sides(game: dict) -> list[dict]:
    """The home team's prices, and the away team's (which mirror them)."""
    quotes = [(t, bid, ask) for t, bid, ask in game["quotes"] if 0 <= bid < ask <= 1]
    sides = [(quotes, game["won"]), ([(t, 1 - ask, 1 - bid) for t, bid, ask in quotes], not game["won"])]
    found = []
    for path, won in sides:
        before = [ask for t, _, ask in path if t <= 300]
        if before:
            found.append(dict(ask=before[-1], later=[bid for t, bid, _ in path if t > 300], won=won))
    return found


def profit(side: dict, target: float) -> float:
    sold = next((bid for bid in side["later"] if bid >= target), None)
    return (float(side["won"]) if sold is None else sold - fee(sold)) - side["ask"] - fee(side["ask"])


def main() -> int:
    settings = load_settings()
    path = settings.data_dir / "price_history.json"
    history = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    try:
        download(KalshiClient(max_attempts=6), connect(settings.db_path), history, path)
    except Exception as exc:
        print(f"Stopped downloading early ({exc}). Using what we have. Run it again to continue.")
    sides = [side for game in history.values() for side in both_sides(game)]
    rng = np.random.default_rng(0)
    print(f"{len(history)} games. Average profit per contract after fees, with the 95% range.\n")
    for low, high in GROUPS:
        group = [s for s in sides if low <= s["ask"] < high]
        if not group:
            continue
        reached = np.mean([max(s["later"], default=0) >= 0.5 for s in group])
        print(f"Underdogs at {low * 100:.0f} to {high * 100:.0f} cents: {len(group)} teams, {np.mean([s['won'] for s in group]):.0%} won, "
              f"{reached:.0%} reached 50 cents")
        for name, target in PLANS.items():
            results = np.array([profit(s, target(s["ask"])) for s in group])
            averages = rng.choice(results, (2000, len(results))).mean(axis=1)
            print(f"  {name:<16} {results.mean() * 100:+5.1f}c   ({np.percentile(averages, 2.5) * 100:+.1f} to {np.percentile(averages, 97.5) * 100:+.1f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
