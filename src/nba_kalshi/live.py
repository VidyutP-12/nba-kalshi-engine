"""The live desk: turns scores and prices into picks, combos and alerts during games.

``Desk.update`` is one round: it takes the latest scores, box scores and prices, and
returns everything the live page shows. It does no downloading itself, so a test can replay any game.
It only informs. Nothing here can place a trade.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from math import prod

from nba_kalshi.combos import build_combos
from nba_kalshi.data.live_feed import LiveGame, minutes_left
from nba_kalshi.forecasting import Pregame
from nba_kalshi.markets.economics import trading_fee
from nba_kalshi.markets.names import name_key
from nba_kalshi.markets.parsing import PropMarket, parse_event_ticker
from nba_kalshi.models.live_model import LiveModel, features
from nba_kalshi.models.win_model import expected_margin, home_win_probability, margin_from_price, rate_teams
from nba_kalshi.recommend import OUR_WEIGHT, STAT_WORDS, Pick, choose, evaluate

LAST_MINUTES = 2  # stop here: the model was not trained on the very end, and prices move faster than the feed
ROUNDS_BEFORE_ALERT = 4  # over a minute: the value must last this many rounds in a row, because much of it vanishes sooner
ALERT_EV = 0.03  # dollars per contract after fees: higher than the list needs, so alerts stay rare
QUIET_MINUTES = 15  # do not repeat an alert for the same player or team sooner than this
MOST_ALERTS = 3  # pick alerts in any QUIET_MINUTES, best first. More than that is too many to act on
SELL_MARGIN = 0.02  # suggest selling when the price is this much better than what we think it is worth
BLOWOUT = 20


@dataclass
class Tracked:
    """A paper position you asked the desk to watch."""

    id: int
    title: str
    legs: list[tuple[str, str]]  # (ticker, "YES" or "NO")
    paid: float  # per contract, before the fee
    game_ids: list[str]


@dataclass
class Player:
    """One player with a live forecast."""

    name: str
    player_id: int
    game_id: str
    now: dict[str, int]
    rest: dict[str, float]
    minutes: float
    fouls: int
    gained: int
    lead: float


@dataclass
class Desk:
    pregame: Pregame
    models: dict[str, LiveModel]
    games: list[dict]  # today's schedule rows
    tracked: list[Tracked] = field(default_factory=list)
    alerts: list[dict] = field(default_factory=list)
    _seen: dict[str, int] = field(default_factory=dict)
    _quiet: dict[str, datetime] = field(default_factory=dict)
    _tip_price: dict[str, float] = field(default_factory=dict)
    _known: dict[str, dict] = field(default_factory=dict)  # every market seen today, to settle it later

    def __post_init__(self) -> None:
        ratings, _ = rate_teams(self.pregame.teams)
        self._ids = {(g["away_abbr"], g["home_abbr"]): g["game_id"] for g in self.games}
        self._ours = {g["game_id"]: expected_margin(ratings, g["home_abbr"], g["away_abbr"]) for g in self.games}
        self.starts = {g["game_id"]: datetime.fromisoformat(g["tipoff_utc"]) for g in self.games if g["tipoff_utc"]}
        self._names = {r["player_id"]: r["player_name"] for r in self.pregame.table.to_dict("records")}
        self._minutes = {(r["game_id"], r["player_id"]): (r["expected_minutes"], r["is_home"])
                         for r in self.pregame.table.to_dict("records")}

    def keep(self, old: Desk) -> None:
        """Carry on from an earlier desk after the pregame forecasts were refreshed."""
        for name in ("tracked", "alerts", "_seen", "_quiet", "_tip_price", "_known"):
            setattr(self, name, getattr(old, name))

    def watch(self, title: str, legs: list[tuple[str, str]], paid: float, game_ids: list[str]) -> None:
        if legs not in [t.legs for t in self.tracked]:
            self.tracked.append(Tracked(max((t.id for t in self.tracked), default=0) + 1, title, legs, paid, game_ids))

    # ---------- forecasts ----------

    def margin(self, game_id: str) -> float:
        """The home team's expected margin: our ratings averaged with Kalshi's price before tip-off."""
        ours, price = self._ours[game_id], self._tip_price.get(game_id)
        return ours if price is None else (ours + margin_from_price(price)) / 2

    def players(self, game: dict, state: LiveGame) -> dict[str, Player]:
        """Live forecasts for everyone in one game we have a pregame forecast for."""
        left, found = minutes_left(state), {}
        for (stat, game_id, key), (_, mean, player_id) in self.pregame.means.items():
            if game_id != game["game_id"]:
                continue
            expected, is_home = self._minutes[game_id, player_id]
            line = state.players.get(key)
            if expected != expected or expected < 10 or line is None or line.gained is None:
                continue  # too little history, he has not appeared yet, or we have not watched for long enough
            side = 1 if is_home else -1
            lead = side * (game["home_score"] - game["away_score"])
            if key not in found:
                found[key] = Player(self._names[player_id], player_id, game_id, {}, {}, line.minutes, line.fouls, line.gained, lead)
            row = features(getattr(line, stat), mean, expected, line.minutes, line.gained, line.fouls, line.fga, line.ftm,
                           lead, side * self.margin(game_id), left)
            if stat in line.disputed:
                continue  # the number may be wrong, so wait until it settles
            found[key].now[stat] = getattr(line, stat)
            found[key].rest[stat] = float(self.models[stat].expected_rest(row)[0])
        return found

    def prop_rows(self, props: list[PropMarket], board: dict[str, dict], live: dict[str, dict[str, Player]],
                  left: dict[str, float], today: str) -> list[dict]:
        rows = []
        for m in props:
            if m.yes_bid is None or m.yes_ask is None:
                continue
            day, away, home = parse_event_ticker(m.event_ticker)
            game_id = self._ids.get((away, home)) if day.isoformat() == today else None
            if game_id not in board or board[game_id]["status"] == 3:
                continue
            key, player = name_key(m.player_name), None
            if board[game_id]["status"] == 1:
                found = self.pregame.means.get((m.stat, game_id, key))
                if found is None:
                    continue
                model, mean, player_id = found
                chance = model.prob_at_least(m.threshold, mean)
            else:
                player = live.get(game_id, {}).get(key)
                if player is None or m.stat not in player.rest or left[game_id] < LAST_MINUTES:
                    continue
                if player.now[m.stat] >= m.threshold:
                    continue  # already decided
                player_id, mean = player.player_id, player.now[m.stat] + player.rest[m.stat]
                chance = self.models[m.stat].prob_at_least(
                    m.threshold, player.now[m.stat], player.rest[m.stat], left[game_id])
            rows.append(dict(
                ticker=m.ticker, game_id=game_id, player_id=player_id, player_name=m.player_name, stat=m.stat,
                threshold=m.threshold, mean=mean, p_yes=chance, yes_bid=m.yes_bid, yes_ask=m.yes_ask, no_ask=m.no_ask,
                yes_bid_size=m.yes_bid_size, yes_ask_size=m.yes_ask_size, player=player, live=player is not None,
                title=f"{m.player_name} {m.threshold}+ {STAT_WORDS[m.stat]}"))
        return rows

    def team_rows(self, winners: list[dict], board: dict[str, dict], left: dict[str, float], today: str) -> list[dict]:
        """Win markets. Each game has one market per team."""
        rows = []
        for m in winners:
            day, away, home = parse_event_ticker(m["event_ticker"])
            game_id, team = self._ids.get((away, home)), m["ticker"].rsplit("-", 1)[1]
            if day.isoformat() != today or game_id not in board or board[game_id]["status"] == 3 or m["yes_bid"] is None or m["yes_ask"] is None:
                continue
            game, middle = board[game_id], (m["yes_bid"] + m["yes_ask"]) / 2
            if game["status"] == 1 and team == home:
                self._tip_price[game_id] = middle
            if game["status"] == 2 and left[game_id] < LAST_MINUTES:
                continue
            lead = game["home_score"] - game["away_score"]
            seconds = left[game_id] * 60 if game["status"] == 2 else 2880
            at_home = home_win_probability(lead, seconds, self.margin(game_id))
            rows.append(dict(
                m, game_id=game_id, player_id=f"{game_id}-win", player_name=team, stat="win", threshold=1, mean=0.0,
                p_yes=at_home if team == home else 1 - at_home, player=None, live=game["status"] == 2,
                lead=lead if team == home else -lead, title=f"{team} to win"))
        return rows

    # ---------- one round ----------

    def update(self, now: datetime, scores: list[dict], states: dict[str, LiveGame], props: list[PropMarket],
               winners: list[dict]) -> dict:
        today = self.games[0]["game_date"] if self.games else ""
        board = {g["game_id"]: g for g in scores if g["game_id"] in self._ours}
        left = {game_id: minutes_left(state) for game_id, state in states.items()}
        for game_id in [g for g, game in board.items() if game["status"] == 2 and g not in left]:
            del board[game_id]  # no box score this round: better no forecast than a wrong one
        rows = self.team_rows(winners, board, left, today)  # first, because it also reads the pregame prices
        live = {game_id: self.players(board[game_id], state) for game_id, state in states.items()
                if game_id in board and board[game_id]["status"] == 2}
        rows += self.prop_rows(props, board, live, left, today)
        self._known.update({r["ticker"]: {k: r[k] for k in ("game_id", "player_id", "player_name", "stat", "threshold")} for r in rows})
        picks, _ = choose(rows)
        combos = build_combos(picks, {g: self.starts[g] for g in board if g in self.starts})
        # Count every market that is good enough, not only the listed picks: those swap places all the time.
        good = [p for p, _ in map(evaluate, rows) if p and p.side.expected_value >= ALERT_EV]
        self._seen = {key(p): self._seen.get(key(p), 0) + 1 for p in good}
        self._pick_alerts(now, picks)
        tracked = self._watch(now, rows, board, states)
        games = sorted(board.values(), key=lambda g: (self.starts.get(g["game_id"], now), g["game_id"]))
        return dict(games=games, rounds=dict(self._seen), rows=rows, picks=picks, combos=combos, tracked=tracked,
                    alerts=self.alerts[-30:][::-1], notes=self._notes(board, states, live))

    def _alert(self, now: datetime, key: str, kind: str, title: str, text: str, row: dict | None = None) -> None:
        last = self._quiet.get(key)
        if last is not None and (now - last).total_seconds() < QUIET_MINUTES * 60:
            return
        self._quiet[key] = now
        self.alerts.append(dict(id=len(self.alerts) + 1, time=now, kind=kind, title=title, text=text, row=row))

    def _pick_alerts(self, now: datetime, picks: list[Pick]) -> None:
        for pick in picks:  # best first
            recent = sum(a["kind"] == "pick" and (now - a["time"]).total_seconds() < QUIET_MINUTES * 60 for a in self.alerts)
            if pick.row["live"] and self._seen.get(key(pick), 0) >= ROUNDS_BEFORE_ALERT and recent < MOST_ALERTS:
                self._alert(now, f"pick {pick.row['player_id']}", "pick", f"{pick.side.side} on {pick.row['title']} at {cents(pick.side.ask_price)}",
                            " ".join(explain_live(pick)), dict(pick.row, side=pick.side.side, price=pick.side.ask_price))

    def _notes(self, board: dict, states: dict[str, LiveGame], live: dict[str, dict[str, Player]]) -> list[str]:
        """What is happening in the games that changes how to read a stat line."""
        notes = []
        for game_id, state in states.items():
            if game_id not in board or board[game_id]["status"] != 2:
                continue
            game, lead = board[game_id], state.home - state.away
            name = f"{game['away']} at {game['home']}"
            if abs(lead) >= BLOWOUT and state.now >= 2160:
                notes.append(f"{name}: a {abs(lead)}-point game in the fourth. Starters often sit from here.")
            run = state.run
            if abs(run) >= 12:
                notes.append(f"{name}: {game['home'] if run > 0 else game['away']} won the last 6 minutes of play by {abs(run)}.")
            for player in live.get(game_id, {}).values():
                if player.fouls >= 4 and state.now < 2160 or player.fouls == 5:
                    notes.append(f"{name}: {player.name} has {player.fouls} fouls.")
        return notes

    # ---------- positions you track ----------

    def _settled(self, ticker: str, board: dict[str, dict], states: dict[str, LiveGame]) -> bool | None:
        """Did YES win? None while it is still open, or if we cannot tell."""
        market = self._known.get(ticker)
        if market is None or market["game_id"] not in board or market["game_id"] not in states:
            return None
        game, over = board[market["game_id"]], board[market["game_id"]]["status"] == 3
        if market["stat"] == "win":
            home_won = game["home_score"] > game["away_score"]
            return (home_won == (market["player_name"] == game["home"])) if over else None
        line = states[market["game_id"]].players.get(name_key(market["player_name"]))
        if line is None or market["stat"] in line.disputed:
            return None  # if he never plays, Kalshi settles at a fair price
        if getattr(line, market["stat"]) >= market["threshold"]:
            return True
        return False if over else None

    def _watch(self, now: datetime, rows: list[dict], board: dict[str, dict], states: dict[str, LiveGame]) -> list[dict]:
        """What each tracked position is worth now, and whether to think about selling it."""
        by_ticker = {r["ticker"]: r for r in rows}
        shown = []
        for position in self.tracked:
            worth = sell = 1.0
            open_legs = won = 0
            missing = lost = False
            for ticker, side in position.legs:
                settled = self._settled(ticker, board, states)
                if settled is not None:
                    won += settled == (side == "YES")
                    lost = lost or settled != (side == "YES")
                elif ticker in by_ticker:
                    row = by_ticker[ticker]
                    open_legs += 1
                    worth *= blended(row, side)
                    sell *= row["yes_bid"] if side == "YES" else 1 - row["yes_ask"]
                else:
                    missing = True
            single = len(position.legs) == 1
            after_fee = sell - trading_fee(sell, 100) / 100 if 0 < sell < 1 else sell
            if lost:
                advice = "Lost." if single else "Lost: one leg missed."
            elif missing:
                advice = "No live price for every part right now. Check Kalshi."
            elif not open_legs:
                advice = "Won."
            elif single and after_fee >= worth + SELL_MARGIN:
                advice = f"Sell: {cents(sell)} on offer, and we think it is worth {cents(worth)}."
            elif after_fee >= 2 * position.paid:
                advice = (f"It has doubled: {cents(sell)} on offer. We think it is worth {cents(worth)}." if single else
                          f"It has about doubled. Take a cash out above {cents(worth)} per contract.")
            elif single:
                advice = f"Hold: {cents(sell)} on offer, and we think it is worth {cents(worth)}."
            else:
                advice = f"{won} of {len(position.legs)} legs done. Take a cash out above {cents(worth)} per contract, otherwise hold."
            if advice.startswith(("Sell", "It has")):
                self._alert(now, f"tracked {position.id} {advice[:4]}", "sell", position.title, advice)
            shown.append(dict(id=position.id, title=position.title, paid=position.paid, advice=advice))
        return shown


def key(pick: Pick) -> str:
    return f"{pick.row['ticker']} {pick.side.side}"


def cents(price: float) -> str:
    return f"{price * 100:.0f}¢"


def blended(row: dict, side: str) -> float:
    """Our chance averaged with Kalshi's, for one side."""
    yes = OUR_WEIGHT * row["p_yes"] + (1 - OUR_WEIGHT) * (row["yes_bid"] + row["yes_ask"]) / 2
    return yes if side == "YES" else 1 - yes


def explain_live(pick: Pick) -> list[str]:
    """Two or three short facts behind a pick."""
    row, player = pick.row, pick.row["player"]
    texts = [f"We say {pick.ours:.0%}, Kalshi says {pick.market:.0%}."]
    if row["stat"] == "win":
        lead = row.get("lead", 0)
        if row["live"]:
            texts.append(f"{row['player_name']} {'lead by' if lead > 0 else 'trail by' if lead < 0 else 'are level'}{f' {abs(lead)}' if lead else ''}.")
        return texts
    word = STAT_WORDS[row["stat"]]
    if player is None:
        return [*texts, f"We expect {row['mean']:.1f} {word}."]
    texts.append(f"Has {player.now[row['stat']]} so far, and we expect {player.rest[row['stat']]:.1f} more.")
    if abs(player.lead) >= 15:
        texts.append(f"The team is {'up' if player.lead > 0 else 'down'} {abs(player.lead):.0f}, so starters may sit late.")
    if player.fouls >= 4:
        texts.append(f"{player.fouls} fouls.")
    if player.gained == 0:
        texts.append("Has been on the bench lately.")
    return texts
