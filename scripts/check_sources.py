"""Check that our data sources actually respond from YOUR network.

Why this exists: stats.nba.com is known to block or hang requests from
cloud servers, and its behavior changes without notice. Before we build
the data pipeline on top of it, we verify it works from your own
computer. Run this once after setup, and again whenever data collection
starts failing.

Usage (from the project root, with the virtual environment active):
    python scripts/check_sources.py
"""

from __future__ import annotations

import sys
import time

import requests

KALSHI_BASE = "https://external-api.kalshi.com/trade-api/v2"
TIMEOUT_SECONDS = 30


def check_kalshi() -> bool:
    """Fetch a few open NBA player-points markets from Kalshi's public API."""
    url = f"{KALSHI_BASE}/markets"
    params = {"series_ticker": "KXNBAPTS", "status": "open", "limit": 5}
    try:
        response = requests.get(url, params=params, timeout=TIMEOUT_SECONDS)
        response.raise_for_status()
    except requests.RequestException as exc:
        print(f"[FAIL] Kalshi: {exc}")
        return False
    markets = response.json().get("markets", [])
    print(f"[ OK ] Kalshi: {len(markets)} open KXNBAPTS markets returned")
    for market in markets[:3]:
        print(
            f"       {market['title']:<35} "
            f"YES ask ${market['yes_ask_dollars']}  NO ask ${market['no_ask_dollars']}"
        )
    return True


def check_nba_stats() -> bool:
    """Fetch this season's player game logs from stats.nba.com via nba_api."""
    try:
        from nba_api.stats.endpoints import leaguegamelog
    except ImportError:
        print("[FAIL] nba_api is not installed. Run: pip install -r requirements.txt")
        return False
    start = time.perf_counter()
    try:
        log = leaguegamelog.LeagueGameLog(
            season="2026-27",
            player_or_team_abbreviation="P",
            timeout=TIMEOUT_SECONDS,
        )
        frame = log.get_data_frames()[0]
    except Exception as exc:  # nba_api raises many different error types
        print(f"[FAIL] stats.nba.com: {type(exc).__name__}: {exc}")
        return False
    elapsed = time.perf_counter() - start
    print(f"[ OK ] stats.nba.com: {len(frame):,} player-game rows in {elapsed:.1f}s")
    print(f"       columns: {', '.join(frame.columns[:12])}, ...")
    return True


def check_nba_live() -> bool:
    """Fetch today's scoreboard from the NBA live-data CDN via nba_api."""
    try:
        from nba_api.live.nba.endpoints import scoreboard
    except ImportError:
        return False
    try:
        games = scoreboard.ScoreBoard().games.get_dict()
    except Exception as exc:
        print(f"[FAIL] cdn.nba.com live scoreboard: {type(exc).__name__}: {exc}")
        return False
    print(f"[ OK ] cdn.nba.com live scoreboard: {len(games)} games today")
    return True


def main() -> int:
    results = [check_kalshi(), check_nba_stats(), check_nba_live()]
    print()
    if all(results):
        print("All sources reachable.")
        return 0
    print("Some sources failed. Copy this output into the project thread.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
