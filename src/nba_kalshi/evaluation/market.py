"""Score forecasts against Kalshi's prices, once the games have finished."""

from __future__ import annotations

import sqlite3

from nba_kalshi.evaluation.metrics import bootstrap_by_group, brier_score
from nba_kalshi.markets.economics import best_side
from nba_kalshi.recommend import PROVEN_GAMES, Pick, choose

MIN_EV = 0.03  # dollars per contract, after fees


def score(conn: sqlite3.Connection, forecasts: list[dict]) -> list[dict]:
    """Add what happened to each forecast. Leaves out games not finished and players who sat out.

    When a player does not play, Kalshi settles at a "fair price" and not at
    0 or 1, so there is nothing to score.
    """
    scored = []
    for f in forecasts:
        result = conn.execute(
            "SELECT pts, reb, ast FROM player_game_logs WHERE game_id = ? AND player_id = ?",
            (f["game_id"], f["player_id"]),
        ).fetchone()
        if result is None:
            continue
        won = int(result[f["stat"]] >= f["threshold"])
        market = (f["yes_bid"] + f["yes_ask"]) / 2
        profit = None
        if f["no_ask"] is not None:
            side = best_side(f["p_yes"], f["yes_ask"], f["no_ask"])
            if side is not None and side.expected_value >= MIN_EV:
                pays = won if side.side == "YES" else 1 - won
                profit = pays - (side.p_win - side.expected_value)  # payout minus cost with fee
        scored.append(dict(f, won=won, market=market, profit=profit))
    return scored


def summarize(scored: list[dict]) -> list[dict]:
    """Our Brier score and Kalshi's for each stat, with the 95% range of the difference."""
    lines = []
    for stat in ("pts", "reb", "ast", "all"):
        rows = [r for r in scored if stat in (r["stat"], "all")]
        if not rows:
            continue
        won = [r["won"] for r in rows]
        gaps = [(r["p_yes"] - r["won"]) ** 2 - (r["market"] - r["won"]) ** 2 for r in rows]
        difference, low, high = bootstrap_by_group(gaps, [r["game_id"] for r in rows])
        lines.append(dict(
            stat=stat, markets=len(rows), ours=brier_score([r["p_yes"] for r in rows], won),
            kalshi=brier_score([r["market"] for r in rows], won), difference=difference, low=low, high=high))
    return lines


def score_picks(scored: list[dict]) -> list[tuple[Pick, float]]:
    """What the recommender would have picked, each with its profit for one contract.

    Markets for players who sat out are not in ``scored``, so a pick that was refunded
    may be replaced here by the next best one in that game.
    """
    picks, _ = choose(scored)
    return [
        (p, (p.row["won"] if p.side.side == "YES" else 1 - p.row["won"]) - (p.side.p_win - p.side.expected_value))
        for p in picks
    ]


def print_report(scored: list[dict]) -> None:
    """Print how we did against Kalshi."""
    games = {row["game_id"] for row in scored}
    print(f"{len(scored):,} markets from {len(games)} games\n")
    print("Brier score (lower is better). 'Difference' is ours minus Kalshi's: below zero means we were better.")
    print(f"{'stat':<5} {'markets':>7} {'ours':>7} {'Kalshi':>7} {'difference':>11}   95% range")
    for s in summarize(scored):
        print(f"{s['stat']:<5} {s['markets']:>7,} {s['ours']:>7.4f} {s['kalshi']:>7.4f} {s['difference']:>+11.4f}   "
              f"{s['low']:+.4f} to {s['high']:+.4f}")

    bets = [r for r in scored if r["profit"] is not None]
    if bets:
        average, low, high = bootstrap_by_group([r["profit"] for r in bets], [r["game_id"] for r in bets])
        print(f"\nPaper bets with at least {MIN_EV * 100:.0f} cents expected value: {len(bets):,} contracts, "
              f"{sum(r['profit'] for r in bets):+.2f} dollars in total")
        print(f"  Average {average * 100:+.1f} cents each, 95% range {low * 100:+.1f} to {high * 100:+.1f}")

    picks = score_picks(scored)
    if picks:
        profits = [profit for _, profit in picks]
        average, low, high = bootstrap_by_group(profits, [p.row["game_id"] for p, _ in picks])
        claimed = sum(p.side.expected_value for p, _ in picks) / len(picks)
        print(f"\nRecommender picks: {len(picks)}, {sum(p > 0 for p in profits)} won, "
              f"{sum(profits):+.2f} dollars at one contract each")
        print(f"  Expected {claimed * 100:+.1f} cents each, got {average * 100:+.1f} "
              f"(95% range {low * 100:+.1f} to {high * 100:+.1f})")
    else:
        print("\nThe recommender would have picked nothing.")
    if len(games) < PROVEN_GAMES:
        print(f"\nOnly {len(games)} games so far. Wait for {PROVEN_GAMES} or more before believing any of this.")
