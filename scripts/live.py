"""The live desk: picks, combos and alerts during games, on one page in your browser.

Usage (from the project root, venv active):
    python scripts/live.py            # stop it with Ctrl+C

Start it whenever you like, ideally 30 minutes before the first game. It fetches scores and
prices about every 20 seconds while it runs, and stops when you close it.
It only informs you. It cannot place trades, and it has no access to your Kalshi account.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
import webbrowser
from datetime import datetime, timedelta
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import nba_kalshi
import snapshot_kalshi
from nba_kalshi.combos import MAX_STAKE, Combo
from nba_kalshi.config import load_settings
from nba_kalshi.data.injury_report import EASTERN
from nba_kalshi.data.live_feed import KalshiFeed, minutes_left
from nba_kalshi.forecasting import pregame_forecasts
from nba_kalshi.live import Desk, cents, explain_live
from nba_kalshi.logging_setup import configure_logging
from nba_kalshi.markets.kalshi_client import NBA_PROP_SERIES, KalshiClient
from nba_kalshi.markets.parsing import parse_market
from nba_kalshi.models.live_model import LiveModel
from nba_kalshi.paper import PaperAccount
from nba_kalshi.recommend import PROVEN_GAMES, Pick
from nba_kalshi.storage import live_log
from nba_kalshi.storage.db import connect, players_ruled_out

logger = logging.getLogger("live")
PORT = 8765
ROUND_SECONDS = 20
SAVE_SECONDS = 300
INJURY_SECONDS = 900
WIN_SERIES = "KXNBAGAME"
PAGE = Path(nba_kalshi.__file__).with_name("live_page.html")


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # on Windows, True would let two copies run at once


def set_up_log(settings) -> None:
    configure_logging(settings.log_level, settings.data_dir / "logs" / "live.log")
    logging.getLogger("nba_kalshi.markets.kalshi_client").setLevel(logging.WARNING)


def price(value) -> float | None:
    return None if value in (None, "") or not 0 < float(value) < 1 else float(value)


def read_winners(client: KalshiClient) -> list[dict]:
    return [dict(ticker=m["ticker"], event_ticker=m["event_ticker"], yes_bid=price(m.get("yes_bid_dollars")),
                 yes_ask=price(m.get("yes_ask_dollars")), no_ask=price(m.get("no_ask_dollars")),
                 yes_bid_size=float(m.get("yes_bid_size_fp") or 0), yes_ask_size=float(m.get("yes_ask_size_fp") or 0))
            for m in client.get_markets(WIN_SERIES)]


def show_pick(pick: Pick, names: dict[str, str]) -> dict:
    row, side = pick.row, pick.side
    return dict(title=f"{side.side} on {row['title']}", price=cents(side.ask_price), lines=explain_live(pick),
                sub=f"{names[row['game_id']]} · {'live' if row['live'] else 'before the game'} · pays {side.gross_multiplier:.1f}x",
                foot=f"Worth {side.expected_value * 100:+.1f}¢ a contract after fees, if we are right",
                track=dict(title=f"{side.side} on {row['title']}", legs=[[row["ticker"], side.side]], paid=side.ask_price,
                           game_ids=[row["game_id"]]))


def show_combo(combo: Combo, names: dict[str, str]) -> dict:
    count = combo.contracts()
    return dict(title=f"{len(combo.legs)} legs, pays about {combo.pays:.1f}x", price=f"up to {cents(combo.most_to_pay)}",
                sub=f"We think it wins {combo.chance:.0%} of the time",
                lines=[f"{p.side.side} on {p.row['title']} ({names[p.row['game_id']]}), {cents(p.side.ask_price)}" for p in combo.legs],
                foot=f"${MAX_STAKE:.0f} buys about {count}. Say no if Kalshi's quote is above {cents(combo.most_to_pay)}.",
                track=dict(title="Combo: " + " + ".join(f"{p.side.side} {p.row['title']}" for p in combo.legs),
                           legs=[[p.row["ticker"], p.side.side] for p in combo.legs], paid=round(combo.leg_prices, 4),
                           game_ids=[p.row["game_id"] for p in combo.legs]))


class Runner:
    """Fetches, updates the desk, and keeps the latest page data for the browser."""

    def __init__(self, conn, settings) -> None:
        self.conn, self.settings, self.client = conn, settings, KalshiClient()
        self.feed = KalshiFeed(self.client)
        self.lock = threading.Lock()  # the browser and the loop both touch the desk
        self.saved = self.injuries = 0.0
        self.settled = -SAVE_SECONDS
        self.saved_alerts = 0
        self.state = dict(when="Getting ready", warning="Loading scores and prices. This takes about a minute.", games=[],
                          picks=[], combos=[], tracked=[], alerts=[], notes=[], record="", paper=dict(title="Loading", lines=[], bets=[]))
        self.desk: Desk | None = None
        self.record = live_log.record(conn)
        self.paper = PaperAccount(conn)
        self.no_report = False
        self.tracked_file = settings.data_dir / "tracked.json"

    def day(self) -> str:
        return self.desk.games[0]["game_date"]

    def prepare(self) -> None:
        """Pregame forecasts for everyone. Repeated when a new injury report could be out."""
        now = datetime.now(EASTERN)
        today = (now - timedelta(hours=4)).date().isoformat()  # late games run past midnight
        steps = (snapshot_kalshi.update_injuries,) if self.desk else (snapshot_kalshi.update_results, snapshot_kalshi.update_injuries)
        for step in steps:
            try:
                step(self.conn, self.settings)
            except Exception:
                logger.exception("%s failed", step.__name__)
        set_up_log(self.settings)  # the steps above write to their own log files
        games = [dict(g) for g in self.conn.execute("SELECT * FROM schedule WHERE game_date = ?", (today,))]
        out = players_ruled_out(self.conn, today, now.strftime("%Y-%m-%dT%H:%M"))
        if games:
            pregame = pregame_forecasts(self.conn, games, today, out or set())
            fresh = Desk(pregame, LiveModel.load_all(), games)
            if self.desk is not None and self.desk.games[0]["game_date"] == today:
                fresh.keep(self.desk)
            else:
                self.load_tracked(fresh, today)
                self.record = live_log.record(self.conn)
            self.feed.follow(games)
            with self.lock:
                self.desk = fresh
        self.no_report = out is None
        self.injuries = time.monotonic()

    def round(self) -> None:
        if self.desk is None or time.monotonic() - self.injuries > INJURY_SECONDS:
            self.prepare()
        now = datetime.now(EASTERN)
        if self.desk is None:
            self.state = dict(self.state, when=f"{now:%I:%M %p}", warning="No NBA games today.")
            return
        winners = read_winners(self.client)
        props = [m for series in NBA_PROP_SERIES for m in map(parse_market, self.client.get_markets(series)) if m]
        self.feed.learn_names(props)
        scores, states = self.feed.read()  # after the prices, so an old score never meets a new price
        waiting = [f"{g['away']} at {g['home']}" for g in scores if g["game_id"] in states and g["status"] == 2
                   and all(p.gained is None for p in states[g["game_id"]].players.values())]
        problems = [f"{g['away']} at {g['home']}" for g in scores if g["status"] == 2 and g["game_id"] not in states]
        with self.lock:
            result = self.desk.update(now, scores, states, props, winners)
        self.paper.update(now, self.day(), result["picks"], result["rows"], result["rounds"], self.desk.starts)
        if time.monotonic() - self.settled > SAVE_SECONDS:
            self.settled = time.monotonic()  # before trying, so a failure is not repeated every round
            try:
                self.paper.settle(now, self.client)
            except Exception as exc:
                logger.warning("Could not check paper results: %s", exc)
        if time.monotonic() - self.saved > SAVE_SECONDS:
            live_log.save_forecasts(self.conn, now, result["rows"], {g: minutes_left(s) for g, s in states.items()})
            self.saved = time.monotonic()
        live_log.save_alerts(self.conn, self.desk.alerts[self.saved_alerts:])
        self.saved_alerts = len(self.desk.alerts)
        self.state = self.page_data(now, result, problems, waiting)

    def page_data(self, now: datetime, result: dict, problems: list[str], waiting: list[str]) -> dict:
        names = {g["game_id"]: f"{g['away']} at {g['home']}" for g in result["games"]}
        r, warnings = self.record, []
        if r["games"] < PROVEN_GAMES:
            warnings.append(f"Unproven: {r['games']} of {PROVEN_GAMES} live games scored so far. Treat every pick as paper.")
        if self.no_report:
            warnings.append("Today's injury report is missing, so some players may be out.")
        if problems:
            warnings.append("No live data right now for " + ", ".join(problems) + ".")
        if waiting:
            warnings.append("Player picks start after two minutes of play for " + ", ".join(waiting) + ".")
        line = "No live results scored yet."
        if r["forecasts"]:
            line = f"So far: {r['alerts']} alerts, {r['won']} won, {r['profit']:+.2f} dollars at one contract each."
            if "low" in r:
                line += (" Our live forecasts are better than Kalshi's prices." if r["high"] < 0 else
                         " Our live forecasts are worse than Kalshi's prices." if r["low"] > 0 else
                         " We can't tell yet whether we or Kalshi are more accurate.")
        return dict(
            when=f"Updated {now:%I:%M:%S %p}", warning=" ".join(warnings), notes=result["notes"], record=line,
            paper=self.paper.page(self.day()),
            games=[dict(g, live=g["status"] == 2) for g in result["games"]],
            picks=[show_pick(p, names) for p in sorted(result["picks"], key=lambda p: not p.row["live"])[:8]], combos=[show_combo(c, names) for c in result["combos"]],
            tracked=[dict(id=t["id"], title=t["title"], advice=t["advice"], paid=f"Paid {cents(t['paid'])}") for t in result["tracked"]],
            alerts=[dict(id=a["id"], kind=a["kind"], title=a["title"], text=a["text"], time=f"{a['time']:%I:%M %p}") for a in result["alerts"]])

    def track(self, item: dict) -> None:
        legs = [(str(t), "YES" if s == "YES" else "NO") for t, s in item["legs"]]
        with self.lock:
            if self.desk is not None:
                self.desk.watch(str(item["title"])[:300], legs, float(item["paid"]), [str(g) for g in item["game_ids"]])
                self.save_tracked()

    def untrack(self, number: int) -> None:
        with self.lock:
            if self.desk is not None:
                self.desk.tracked = [t for t in self.desk.tracked if t.id != number]
                self.save_tracked()

    def save_tracked(self) -> None:
        """So that closing the program does not forget what you are watching."""
        self.tracked_file.write_text(json.dumps(dict(
            day=self.desk.games[0]["game_date"], items=[asdict(t) for t in self.desk.tracked])), encoding="utf-8")

    def load_tracked(self, desk: Desk, today: str) -> None:
        if self.tracked_file.exists():
            saved = json.loads(self.tracked_file.read_text(encoding="utf-8"))
            if saved["day"] == today:
                for t in saved["items"]:
                    desk.watch(t["title"], [tuple(leg) for leg in t["legs"]], t["paid"], t["game_ids"])

    def loop(self) -> None:
        while True:
            started = time.monotonic()
            try:
                self.round()
            except Exception:
                logger.exception("This round failed. Trying again.")
                self.state = dict(self.state, warning="The last update failed, so these numbers are old. Trying again.", picks=[], combos=[])
            time.sleep(max(5.0, ROUND_SECONDS - (time.monotonic() - started)))


def handler(runner: Runner) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def send(self, status: int, body: bytes = b"", kind: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def ours(self) -> bool:
            """Only this computer's own page may talk to us, not another website open in the browser."""
            return self.headers.get("Host") in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")

        def do_GET(self) -> None:
            if not self.ours():
                self.send(403)
            elif self.path == "/":
                self.send(200, PAGE.read_bytes(), "text/html")
            elif self.path == "/state":
                self.send(200, json.dumps(runner.state).encode())
            else:
                self.send(404)

        def do_POST(self) -> None:
            if not self.ours() or self.headers.get("Content-Type") != "application/json":
                return self.send(403)
            try:
                item = json.loads(self.rfile.read(min(int(self.headers["Content-Length"]), 20_000)))
                if self.path == "/track":
                    runner.track(item)
                elif self.path == "/untrack":
                    runner.untrack(int(item["id"]))
                else:
                    return self.send(404)
            except (KeyError, TypeError, ValueError):
                return self.send(400)
            self.send(200, b"{}")

        def log_message(self, *args) -> None:
            pass  # one line per page refresh would bury the useful messages

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-open", action="store_true", help="do not open the browser")
    parser.add_argument("--once", action="store_true", help="do one round, print it, and stop (for testing)")
    args = parser.parse_args(argv)
    settings = load_settings()
    set_up_log(settings)
    conn = connect(settings.db_path, check_same_thread=False)  # made here, used by the loop's thread
    live_log.prepare(conn)
    runner = Runner(conn, settings)
    if args.once:
        runner.round()
        print(json.dumps(runner.state, indent=1, ensure_ascii=False))
        return 0
    try:
        server = Server(("127.0.0.1", PORT), handler(runner))
    except OSError:
        print(f"The live desk is already running. Open http://localhost:{PORT}")
        return 1
    threading.Thread(target=runner.loop, daemon=True).start()
    print(f"\nLive desk: http://localhost:{PORT}   (press Ctrl+C here to stop)\n")
    if not args.no_open:
        webbrowser.open(f"http://localhost:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
