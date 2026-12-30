"""Our probabilities next to Kalshi's prices, for today's games that have not started.

Usage (from the project root, venv active):
    python scripts/ingest_nba.py          # latest results first
    python scripts/snapshot_kalshi.py     # fresh prices and injury report
    python scripts/predict_tonight.py

It lists the markets where we disagree with Kalshi most. A big gap usually
means the market knows something we do not, so treat this as a list
of things to investigate. It places no bets and is not advice.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone

from nba_kalshi.config import load_settings
from nba_kalshi.data.injury_report import EASTERN
from nba_kalshi.features.builder import STATS, add_upcoming_games, build_features, load_tables
from nba_kalshi.markets.names import name_key
from nba_kalshi.markets.parsing import parse_event_ticker
from nba_kalshi.models.stat_model import StatModel, feature_columns
from nba_kalshi.storage.db import connect, players_ruled_out

TRAIN_SEASON = "2025-26"
MIN_GAMES = 10
MAX_SPREAD = 0.10  # wider than this and the price tells us little


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--top", type=int, default=15, help="how many markets to list")
    parser.add_argument("--now", type=datetime.fromisoformat, help="pretend it is this Eastern time (for testing)")
    args = parser.parse_args(argv)
    now = (args.now or datetime.now(EASTERN)).replace(tzinfo=EASTERN)
    today, as_of = now.date().isoformat(), now.strftime("%Y-%m-%dT%H:%M")

    conn = connect(load_settings().db_path)
    games = [
        dict(g) for g in conn.execute("SELECT * FROM schedule WHERE game_date = ?", (today,))
        if g["tipoff_utc"] and datetime.fromisoformat(g["tipoff_utc"]) > now
    ]
    if not games:
        print("No more games today.")
        return 0
    players, teams = load_tables(conn)
    players, teams = (t[t["game_date"] < today] for t in (players, teams))
    unplayed = conn.execute(
        "SELECT COUNT(*) FROM schedule WHERE game_type = 'Regular Season' AND game_date > ? AND game_date < ?",
        (players["game_date"].max(), today)).fetchone()[0]
    if unplayed:
        print(f"Warning: results are missing for up to {unplayed} recent games. Run scripts/ingest_nba.py first.")

    ruled_out = players_ruled_out(conn, today, as_of)
    listed = {}
    if ruled_out is None:
        print("Warning: no injury report saved for today. Run scripts/ingest_injuries.py first.")
    else:
        listed = {row["player_id"]: row["status"] for row in conn.execute(
            "SELECT player_id, status, MAX(report_time) FROM injury_reports "
            "WHERE game_date = ? AND report_time <= ? GROUP BY player_id", (today, as_of))}
    reports = {g["game_id"]: ruled_out or set() for g in games}
    table = build_features(*add_upcoming_games(players, teams, games), reports)

    enough = table["games_before"] >= MIN_GAMES
    train = table[enough & (table["season"] == TRAIN_SEASON) & (table["minutes_season"] >= 15)]
    upcoming = table[enough & table["game_id"].isin(reports) & ~table["player_id"].isin(ruled_out or set())]
    forecasts = {}  # (stat, player) -> (model, mean, status)
    for stat in STATS:
        model = StatModel.fit(stat, train)
        rows = upcoming.dropna(subset=feature_columns(stat))
        for mean, player_id, name in zip(model.predict_mean(rows), rows["player_id"], rows["player_name"]):
            forecasts[stat, name_key(name)] = (model, mean, listed.get(player_id, ""))

    matchups = {(g["away_abbr"], g["home_abbr"]) for g in games}
    markets = conn.execute(
        "SELECT * FROM kalshi_market_snapshots WHERE snapshot_ts = "
        "(SELECT MAX(snapshot_ts) FROM kalshi_market_snapshots WHERE snapshot_ts <= ?) "
        "AND yes_bid IS NOT NULL AND yes_ask IS NOT NULL",
        (now.astimezone(timezone.utc).isoformat(timespec="seconds"),)).fetchall()
    conn.close()

    compared = []
    for m in markets:
        day, away, home = parse_event_ticker(m["event_ticker"])
        found = forecasts.get((m["stat"], name_key(m["player_name"])))
        if day.isoformat() != today or (away, home) not in matchups or found is None:
            continue
        if m["yes_ask"] - m["yes_bid"] > MAX_SPREAD:
            continue
        model, mean, status = found
        ours, theirs = model.prob_at_least(m["threshold"], mean), (m["yes_bid"] + m["yes_ask"]) / 2
        compared.append((ours - theirs, ours, theirs, m, mean, status, f"{away}@{home}"))
    if not compared:
        print("No prices saved for these games. Run scripts/snapshot_kalshi.py first.")
        return 1

    compared.sort(key=lambda row: -abs(row[0]))
    print(f"{len(games)} games to come, {len(compared)} markets compared. Prices from {markets[0]['snapshot_ts']} (UTC).")
    print(f"Average gap between us and Kalshi: {sum(abs(c[0]) for c in compared) / len(compared):.1%}\n")
    print(f"{'game':<8} {'player':<25} {'market':<9} {'we expect':>9} {'ours':>5} {'Kalshi':>6} {'gap':>5}  injury report")
    for gap, ours, theirs, m, mean, status, matchup in compared[: args.top]:
        market = f"{m['threshold']}+ {m['stat']}"
        print(f"{matchup:<8} {m['player_name']:<25} {market:<9} {mean:>9.1f} {ours:>5.0%} {theirs:>6.0%} {gap:>+5.0%}  {status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
