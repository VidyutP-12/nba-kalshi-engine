"""Build the dashboard: one HTML file that opens in any browser, with no server.

``render`` only turns data into HTML. It reads nothing and decides nothing, so
the numbers are the same as in the scripts. Every piece of text goes through
``escape``, because names and titles come from other websites.
"""

from __future__ import annotations

from datetime import datetime
from html import escape

from nba_kalshi.evaluation.market import score_picks, summarize
from nba_kalshi.forecasting import MODEL_VERSION, Forecasts
from nba_kalshi.recommend import PROVEN_GAMES, STAT_WORDS, Pick, choose, explain

RECENT_PICKS = 20

STYLE = """
:root { color-scheme: light dark; --bg:#fafafa; --card:#fff; --ink:#191919; --muted:#666; --line:#e4e4e4;
        --accent:#1f6fd0; --good:#1a7f37; --bad:#b42318; --warn-bg:#fff4d6; --warn-ink:#6b4a00; }
@media (prefers-color-scheme: dark) { :root { --bg:#141414; --card:#1e1e1e; --ink:#ededed; --muted:#a3a3a3;
        --line:#333; --accent:#6aaaf5; --good:#5cc27a; --bad:#f28b82; --warn-bg:#3a2f12; --warn-ink:#f3d78a; } }
* { box-sizing:border-box } body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.5 system-ui,sans-serif }
main { max-width:1060px; margin:0 auto; padding:28px 18px 60px } h1 { font-size:24px; margin:0 }
h2 { font-size:18px; margin:36px 0 10px } .muted { color:var(--muted) } p { margin:6px 0 }
.warn { background:var(--warn-bg); color:var(--warn-ink); padding:10px 14px; border-radius:8px; margin:16px 0 }
.grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(310px,1fr)); gap:14px }
.card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px }
.card h3 { font-size:16px; margin:0 0 2px } .card ul { margin:8px 0 0; padding-left:18px; font-size:14px }
.numbers { display:flex; gap:18px; margin-top:8px } .numbers b { display:block; font-size:18px }
.numbers span { font-size:12px; color:var(--muted) } .label { font-size:13px; font-weight:600; margin-top:10px }
.scroll { overflow-x:auto; background:var(--card); border:1px solid var(--line); border-radius:10px }
table { border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums }
th,td { padding:8px 12px; text-align:right; border-bottom:1px solid var(--line); white-space:nowrap }
th { font-size:13px; color:var(--muted); font-weight:600 } tr:last-child td { border-bottom:0 }
th.t,td.t { text-align:left } .good { color:var(--good) } .bad { color:var(--bad) }
.controls { display:flex; gap:10px; flex-wrap:wrap; margin-bottom:10px } input,select { font:inherit; color:inherit;
  background:var(--card); border:1px solid var(--line); border-radius:8px; padding:7px 10px }
"""

SCRIPT = """
const search = document.getElementById('search'), stat = document.getElementById('stat');
function filter() {
  const words = search.value.toLowerCase();
  for (const row of document.querySelectorAll('#forecasts tbody tr'))
    row.hidden = !(row.dataset.text.includes(words) && (!stat.value || row.dataset.stat === stat.value));
}
if (search) { search.addEventListener('input', filter); stat.addEventListener('change', filter); }
"""


def _table(headers: list[str], rows: list[str], text_columns: int = 1, table_id: str = "") -> str:
    cells = "".join(f'<th class="t">{h}</th>' if i < text_columns else f"<th>{h}</th>" for i, h in enumerate(headers))
    return f'<div class="scroll"><table id="{table_id}"><thead><tr>{cells}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def _title(pick: Pick) -> str:
    row = pick.row
    return escape(f"{pick.side.side} on {row['player_name']} {row['threshold']}+ {STAT_WORDS[row['stat']]}")


def _card(pick: Pick, matchup: str, facts: dict, status: str) -> str:
    side = pick.side
    reasons, against = explain(pick, facts, status)
    items = lambda texts: "".join(f"<li>{escape(t)}</li>" for t in texts)
    return f"""<div class="card"><h3>{_title(pick)}</h3>
<div class="muted">{escape(matchup)} · {escape(pick.bucket)}</div>
<div class="numbers"><div><b>${side.ask_price:.2f}</b><span>price</span></div>
<div><b>{pick.ours:.0%}</b><span>ours</span></div><div><b>{pick.market:.0%}</b><span>Kalshi's</span></div>
<div><b>{side.expected_value * 100:+.1f}¢</b><span>value</span></div></div>
<div class="label">Why</div><ul>{items(reasons)}</ul><div class="label">What could go wrong</div><ul>{items(against)}</ul></div>"""


def _picks_section(forecasts: Forecasts, matchups: dict[str, str], statuses: dict[int, str]) -> str:
    if not forecasts.games:
        return "<p>No more games today.</p>"
    if not forecasts.has_injury_report or not forecasts.rows:
        return "<p>No picks, because today's prices or injury report are missing.</p>"
    picks, _ = choose(forecasts.rows)
    if not picks:
        return "<p><b>No opportunities.</b> Nothing is worth its price after fees.</p>"
    cards = (_card(p, matchups[p.row["game_id"]], forecasts.facts[p.row["game_id"], p.row["player_id"]],
                   statuses.get(p.row["player_id"], "")) for p in picks)
    return f'<div class="grid">{"".join(cards)}</div>'


def _record_section(scored: list[dict]) -> str:
    if not scored:
        return "<p>No scored games yet. Results appear the day after the first saved forecasts.</p>"
    rows = [
        f'<tr><td class="t">{STAT_WORDS.get(s["stat"], "all").capitalize()}</td><td>{s["markets"]:,}</td>'
        f'<td>{s["ours"]:.4f}</td><td>{s["kalshi"]:.4f}</td><td>{s["difference"]:+.4f}</td>'
        f'<td>{s["low"]:+.4f} to {s["high"]:+.4f}</td></tr>' for s in summarize(scored)
    ]
    html = ("<p class='muted'>Brier score: lower is better. A difference below zero means we beat Kalshi. If the 95% "
            "range includes zero, we can't tell who is better.</p>"
            + _table(["Stat", "Markets", "Ours", "Kalshi", "Difference", "95% range"], rows))
    results = sorted(score_picks(scored), key=lambda item: item[0].row["game_date"], reverse=True)
    if results:
        total, won = sum(profit for _, profit in results), sum(profit > 0 for _, profit in results)
        rows = [
            f'<tr><td class="t">{escape(p.row["game_date"])}</td><td class="t">{_title(p)}</td><td>${p.side.ask_price:.2f}</td>'
            f'<td class="{"good" if profit > 0 else "bad"}">{"won" if profit > 0 else "lost"} {profit:+.2f}</td></tr>'
            for p, profit in results[:RECENT_PICKS]
        ]
        html += (f"<h2>Past picks</h2><p>{won} of {len(results)} won, {total:+.2f} dollars at one paper contract each."
                 f"</p>" + _table(["Date", "Pick", "Price", "Result"], rows, 2))
    return html


def _forecast_section(forecasts: Forecasts, matchups: dict[str, str]) -> str:
    if not forecasts.rows:
        return "<p>No forecasts right now.</p>"
    rows = []
    for r in sorted(forecasts.rows, key=lambda r: (r["player_name"], r["stat"], r["threshold"])):
        market, matchup = (r["yes_bid"] + r["yes_ask"]) / 2, matchups[r["game_id"]]
        text = escape(f"{r['player_name']} {matchup}".lower(), quote=True)
        rows.append(
            f'<tr data-text="{text}" data-stat="{r["stat"]}"><td class="t">{escape(r["player_name"])}</td>'
            f'<td class="t">{escape(matchup)}</td><td class="t">{r["threshold"]}+ {STAT_WORDS[r["stat"]]}</td>'
            f'<td>{r["mean"]:.1f}</td><td>{r["p_yes"]:.0%}</td><td>{market:.0%}</td><td>{r["p_yes"] - market:+.0%}</td></tr>')
    options = "".join(f'<option value="{stat}">{word.capitalize()}</option>' for stat, word in STAT_WORDS.items())
    return ('<div class="controls"><input id="search" placeholder="Player or team" aria-label="Player or team">'
            f'<select id="stat" aria-label="Stat"><option value="">All stats</option>{options}</select></div>'
            + _table(["Player", "Game", "Market", "We expect", "Ours", "Kalshi", "Gap"], rows, 3, "forecasts"))


def render(forecasts: Forecasts, statuses: dict[int, str], scored: list[dict], now: datetime) -> str:
    """The whole page as one HTML string."""
    games = len({row["game_id"] for row in scored})
    matchups = {g["game_id"]: f"{g['away_abbr']} at {g['home_abbr']}" for g in forecasts.games}
    prices = ""
    if forecasts.rows:
        taken = datetime.fromisoformat(forecasts.rows[0]["snapshot_ts"]).astimezone(now.tzinfo)
        prices = f" Prices from {taken:%I:%M %p}. They move, so check Kalshi for the current ones."
    banner = "" if games >= PROVEN_GAMES else (
        f'<div class="warn"><b>Unproven.</b> This model has {games} scored games and needs {PROVEN_GAMES} before its '
        "picks mean anything. Paper only.</div>")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>NBA props vs Kalshi</title><style>{STYLE}</style></head><body><main>
<h1>NBA props vs Kalshi</h1>
<p class="muted">Updated {now:%B %d, %Y, %I:%M %p} Eastern. Model {escape(MODEL_VERSION)}.{prices}</p>{banner}
<h2>Today's paper picks</h2>{_picks_section(forecasts, matchups, statuses)}
<h2>Track record against Kalshi</h2>{_record_section(scored)}
<h2>All forecasts for games still to come</h2>{_forecast_section(forecasts, matchups)}
<p class="muted">A student project for learning. It places no trades and is not financial advice.</p>
</main><script>{SCRIPT}</script></body></html>"""
