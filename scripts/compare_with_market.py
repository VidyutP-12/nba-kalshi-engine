"""Compare our probabilities with Kalshi's prices, on games that have finished.

Usage (from the project root, venv active):
    python scripts/compare_with_market.py

For each finished game it uses the last snapshot saved before tip-off. For every
two-sided market it reads Kalshi's probability as the middle of the YES bid
and ask, computes ours from the games and injury report available at that
moment, and scores both on what really happened.

It also adds up what would have happened if we had bought one contract each time
our expected value after fees was at least MIN_EV. This is a paper exercise for
judging the model, not advice. Players who did not play are left out,
because those contracts settle at a "fair price", not at 0 or 1.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from datetime import datetime

from nba_kalshi.config import load_settings
from nba_kalshi.data.injury_report import EASTERN
from nba_kalshi.evaluation.metrics import brier_score
from nba_kalshi.features.builder import STATS, build_features, load_tables
from nba_kalshi.markets.economics import best_side
from nba_kalshi.markets.names import name_key
from nba_kalshi.markets.parsing import parse_event_ticker
from nba_kalshi.models.stat_model import StatModel, feature_columns
from nba_kalshi.storage.db import connect, players_ruled_out

TRAIN_SEASON = "2025-26"
MIN_GAMES = 10
MIN_EV = 0.03  # dollars per contract, after fees


def main() -> int:
    conn = connect(load_settings().db_path)
    games = {(g["game_date"], g["away_abbr"], g["home_abbr"]): g for g in conn.execute("SELECT * FROM schedule")}
    last_snapshot, event_game = {}, {}
    for event, taken in conn.execute("SELECT DISTINCT event_ticker, snapshot_ts FROM kalshi_market_snapshots"):
        date, away, home = parse_event_ticker(event)
        game = games.get((date.isoformat(), away, home))
        if game is None or not game["tipoff_utc"]:
            continue
        if datetime.fromisoformat(taken) < datetime.fromisoformat(game["tipoff_utc"]):
            last_snapshot[game["game_id"]] = max(taken, last_snapshot.get(game["game_id"], ""))
            event_game[event] = game

    ruled_out = {}  # game_id -> who the injury report had out when we took the snapshot
    for game in event_game.values():
        taken = datetime.fromisoformat(last_snapshot[game["game_id"]]).astimezone(EASTERN)
        players = players_ruled_out(conn, game["game_date"], taken.strftime("%Y-%m-%dT%H:%M"))
        if players is not None:
            ruled_out[game["game_id"]] = players
    without_report = set(last_snapshot) - set(ruled_out)

    table = build_features(*load_tables(conn), ruled_out)
    table = table[~table["game_id"].isin(without_report)]  # else we would be using hindsight
    snapshots = [
        row for row in conn.execute(
            "SELECT * FROM kalshi_market_snapshots WHERE yes_bid IS NOT NULL AND yes_ask IS NOT NULL "
            "AND no_ask IS NOT NULL ORDER BY snapshot_ts, ticker")
        if row["event_ticker"] in event_game
        and row["snapshot_ts"] == last_snapshot[event_game[row["event_ticker"]]["game_id"]]
    ]
    conn.close()
    if without_report:
        print(f"Skipping {len(without_report)} games with no injury report. "
              "Run: python scripts/ingest_injuries.py --since 2026-12-19")

    enough = table["games_before"] >= MIN_GAMES
    train = table[enough & (table["season"] == TRAIN_SEASON) & (table["minutes_season"] >= 15)]
    forecasts = {}  # (stat, date, player) -> (model, mean, actual)
    for stat in STATS:
        model = StatModel.fit(stat, train)
        rows = table[enough & (table["season"] > TRAIN_SEASON)].dropna(subset=feature_columns(stat))
        for mean, date, name, actual in zip(
            model.predict_mean(rows), rows["game_date"], rows["player_name"], rows[stat]
        ):
            forecasts[stat, date, name_key(name)] = (model, mean, actual)

    results = defaultdict(list)
    for snap in snapshots:
        date = parse_event_ticker(snap["event_ticker"])[0].isoformat()
        found = forecasts.get((snap["stat"], date, name_key(snap["player_name"])))
        if found is None:
            continue  # not played yet, did not play, or too little history
        model, mean, actual = found
        ours = model.prob_at_least(snap["threshold"], mean)
        market = (snap["yes_bid"] + snap["yes_ask"]) / 2
        won = int(actual >= snap["threshold"])
        side = best_side(ours, snap["yes_ask"], snap["no_ask"])
        profit = None
        if side is not None and side.expected_value >= MIN_EV:
            pays = won if side.side == "YES" else 1 - won
            profit = pays - (side.p_win - side.expected_value)  # payout minus cost with fee
        results[date, snap["stat"]].append((ours, market, won, profit))

    if not results:
        print("No finished games in your snapshots yet. Run ingest_nba.py the day after a snapshot.")
        return 1
    for (date, stat), rows in results.items():
        ours, market, won, profits = (list(column) for column in zip(*rows))
        bets = [p for p in profits if p is not None]
        print(f"\n{date}  {stat}: {len(rows)} markets")
        print(f"  Brier score   ours {brier_score(ours, won):.4f}   Kalshi {brier_score(market, won):.4f}")
        print(f"  Average YES   ours {sum(ours) / len(ours):.0%}   Kalshi {sum(market) / len(market):.0%}"
              f"   happened {sum(won) / len(won):.0%}")
        print(f"  Paper bets    {len(bets)} contracts, total {sum(bets):+.2f} dollars")
    return 0


if __name__ == "__main__":
    sys.exit(main())
