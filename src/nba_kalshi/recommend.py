"""Turn forecasts into a short, ranked list of paper picks. It never places a trade.

The trap this module is built around is the WINNER'S CURSE. We compare hundreds of markets
and list the ones where our number beats the price by the most. Those are exactly
the markets where our own mistakes are largest, so the value we think we see
is too good on average. Two defences:
    1. Meet the market halfway. We average our probability with Kalshi's before
       working out the value, because Kalshi has been at least as accurate as us.
    2. Distrust huge gaps. A very large disagreement usually means there is
       news we have not seen, so those markets are left out.
"""

from __future__ import annotations

from dataclasses import dataclass

from nba_kalshi.markets.economics import SideEvaluation, best_side

OUR_WEIGHT = 0.5  # 1 = trust only ourselves, 0 = trust only Kalshi. Not fitted yet: too few games.
MIN_EV = 0.01  # dollars per contract after fees, with the averaged probability
MAX_GAP = 0.15  # leave out bigger disagreements with Kalshi than this
MAX_SPREAD = 0.05
MIN_PRICE, MAX_PRICE = 0.10, 0.90  # near 0 or 1 a small error in our probability wipes out the value
MAX_PER_GAME = 2  # picks in one game win and lose together
PROVEN_GAMES = 100

# How much a winning contract pays back, per dollar of cost.
BUCKETS = ((1.5, "Likely (pays under 1.5x)"), (2.5, "About 2x"), (4.0, "About 3x"), (float("inf"), "5x and longer"))


@dataclass(frozen=True)
class Pick:
    row: dict  # the forecast it came from
    side: SideEvaluation  # uses the averaged probability
    ours: float  # our own probability that this side wins
    market: float  # Kalshi's

    @property
    def bucket(self) -> str:
        return next(name for limit, name in BUCKETS if self.side.gross_multiplier < limit)


def evaluate(row: dict) -> tuple[Pick | None, str]:
    """Judge one market. Returns (pick, "") or (None, the reason it was left out)."""
    if row["no_ask"] is None:
        return None, "no price on one side"
    if row["yes_ask"] - row["yes_bid"] > MAX_SPREAD + 1e-9:
        return None, "spread too wide"
    market = (row["yes_bid"] + row["yes_ask"]) / 2
    if abs(row["p_yes"] - market) > MAX_GAP:
        return None, "we disagree too much, so we are probably missing something"
    averaged = OUR_WEIGHT * row["p_yes"] + (1 - OUR_WEIGHT) * market
    side = best_side(averaged, row["yes_ask"], row["no_ask"])
    if side is None or side.expected_value < MIN_EV:
        return None, "not enough value after fees"
    if not MIN_PRICE <= side.ask_price <= MAX_PRICE:
        return None, "price too close to 0 or 1"
    yes = side.side == "YES"
    return Pick(row, side, row["p_yes"] if yes else 1 - row["p_yes"], market if yes else 1 - market), ""


def choose(rows: list[dict]) -> tuple[list[Pick], dict[str, int]]:
    """The best picks, best value first, and how many markets were left out for each reason.

    At most one pick per player and MAX_PER_GAME per game.
    """
    left_out: dict[str, int] = {}
    candidates = []
    for row in rows:
        pick, reason = evaluate(row)
        if pick is None:
            left_out[reason] = left_out.get(reason, 0) + 1
        else:
            candidates.append(pick)
    candidates.sort(key=lambda p: (-p.side.expected_value, p.row["ticker"]))

    picks, players, games = [], set(), {}
    for pick in candidates:
        player, game = pick.row["player_id"], pick.row["game_id"]
        if player in players or games.get(game, 0) >= MAX_PER_GAME:
            reason = "a better pick exists for that player or game"
            left_out[reason] = left_out.get(reason, 0) + 1
            continue
        picks.append(pick)
        players.add(player)
        games[game] = games.get(game, 0) + 1
    return picks, left_out


STAT_WORDS = {"pts": "points", "reb": "rebounds", "ast": "assists"}


def explain(pick: Pick, facts: dict, status: str = "") -> tuple[list[str], list[str]]:
    """Reasons for the pick, and what could prove it wrong, in plain English.

    ``facts`` is the player's row of the feature table.
    """
    row, stat = pick.row, pick.row["stat"]
    word, yes = STAT_WORDS[stat], pick.side.side == "YES"
    season, recent = facts[f"{stat}_season"], facts[f"{stat}_last5"]
    reasons = [
        f"We expect {row['mean']:.1f} {word}. Season average {season:.1f}, last 5 games {recent:.1f}."
    ]
    against = []

    def add(supports_more: bool, text: str) -> None:
        """A fact that points to more of the stat is a reason for YES and a risk for NO."""
        (reasons if supports_more == yes else against).append(text)

    minutes = facts["minutes_last3"] - facts["minutes_season"]
    if abs(minutes) >= 3:
        add(minutes > 0, f"Minutes are {'up' if minutes > 0 else 'down'}: "
                         f"{facts['minutes_last3']:.0f} in the last 3 games, {facts['minutes_season']:.0f} this season.")
    missing = facts[f"extra_missing_{stat}"]
    if abs(missing) >= {"pts": 8, "reb": 3, "ast": 3}[stat]:
        add(missing > 0, f"Teammates worth {abs(missing):.0f} {word} a game are "
                         f"{'out who usually play' if missing > 0 else 'back from recent absences'}.")
    defense = facts["opp_def"] if stat == "pts" else facts[f"opp_allows_{stat}"]
    if abs(defense - 1) >= 0.03:
        add(defense > 1, f"The opponent allows {abs(defense - 1):.0%} {'more' if defense > 1 else 'fewer'} {word} "
                         f"{'per possession ' if stat == 'pts' else ''}than average.")
    pace = facts["team_pace"] * facts["opp_pace"]
    if abs(pace - 1) >= 0.03:
        add(pace > 1, f"This should be a {'fast' if pace > 1 else 'slow'} game.")

    if status and status != "available":
        against.append(f"Listed as {status} on the injury report.")
    if facts["games_before"] < 20:
        against.append(f"Only {facts['games_before']:.0f} games this season to learn from.")
    if abs(pick.ours - pick.market) >= 0.10:
        against.append("A big gap to Kalshi. Check for news before believing it.")
    size = row.get("yes_ask_size") if yes else row.get("yes_bid_size")  # buying NO matches a YES bid
    if size is not None and size < 50:
        against.append(f"Only about {size:.0f} contracts are on offer at this price.")
    if yes:
        against.append("Foul trouble, an early injury or a blowout would cut minutes.")
    else:
        against.append("A hot shooting night or overtime." if stat == "pts" else "Extra minutes or overtime.")
    return reasons, against
