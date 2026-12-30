# Data sources

Status as of 2026-12-20. "Verified" means we made a real request and got real
data back, not that documentation says it should work.

| Source | What it gives us | Access | Verified | Decision |
|---|---|---|---|---|
| **Kalshi public REST API** (`external-api.kalshi.com/trade-api/v2`) | Series, events, markets, bid/ask, volume, rules, settlement results | Free, no key for market data | **Yes**, live NBA prop markets returned | **Use** (primary market data) |
| **stats.nba.com** via `nba_api` 1.12 | Player and team game logs, advanced stats (usage, pace, defensive rating), rosters, schedule | Free, unofficial and undocumented | **Yes** (2026-12-19, from a home network): 9,105 player-game rows for 2026-27 in 23 s | **Use** (primary NBA data), heavily cached |
| **cdn.nba.com live data** via `nba_api.live` | Today's scoreboard, live box scores | Free, unofficial | Refused our program on 2026-12-29 (403) | **Not used** |
| **Kalshi live data** (`/live_data/batch`, `/milestones`) | Live scores and box scores with minutes, shots and fouls | Free, no key | **Yes** (2026-12-29): matched official box scores for 38 players in 3 games | **Use** for the live desk |
| **NBA official injury report** (PDFs on `ak-static.cms.nba.com`, linked from official.nba.com) | Out / Doubtful / Questionable / Probable, updated several times a day | Free, official | **Yes** (2026-12-29): parsed two real reports, Dec 21 and Dec 29. New PDF every 15 minutes, old ones stay online | **Use** (`data/injury_report.py`) |
| **Kaggle NBA datasets** / `shufinskiy/nba_data` (Apache-2.0) | Historical box scores / play-by-play back to 1996-97 | Free download | Repo readable | **Backup** if stats.nba.com blocks us |
| **Basketball Reference** | Excellent historical stats | Free to browse | n/a | **Do not use.** Its data-use policy prohibits using site data to support machine learning that predicts outcomes, and it rate-limits/blocks bots. |

## Kalshi details (verified)

- No authentication needed for `GET /series`, `/events`, `/markets`,
  `/markets/{ticker}/orderbook`.
- Prices are **dollar strings** (`"0.4100"`), in fields such as
  `yes_bid_dollars`, `yes_ask_dollars`, `no_bid_dollars`, `no_ask_dollars`.
- Relevant NBA series tickers: `KXNBAPTS` (points), `KXNBAREB` (rebounds),
  `KXNBAAST` (assists), later `KXNBA3PT`, `KXNBASTL`, `KXNBABLK`,
  `KXNBAPRA`, `KXNBA2D` (double-double), `KXNBA3D` (triple-double).
  There are also "...PROT" (protected) variants with different settlement
  rules; we ignore those until we read their rules.
- Snapshot (Dec 19, 2026, evening): `KXNBAREB` had 151 open markets across 3
  games; median YES bid/ask spread about 3 cents, but some markets had spreads
  of 20-30 cents. **Spread is a real cost** and the recommender must account
  for it.
- Rate limits are token-based (Basic tier: 200 read tokens/s, most requests cost
  10). We will stay far below that.
- Fees: taker fee = `ceil(0.07 x contracts x P x (1 - P))`, with
  series-specific multipliers in the fee schedule. Verify the NBA series'
  multiplier before trusting EV numbers.

## stats.nba.com details

- Undocumented API used by nba.com itself. It is known to **hang or block
  requests from cloud/datacenter IPs** and to be sensitive to headers.
  `nba_api` sends browser-like headers for us.
- Cloud servers cannot reach it, but `scripts/check_sources.py` succeeded from a
  home network on 2026-12-19 (one season of player game logs in 23 s). The
  slow response is why we cache aggressively. If it starts failing, fall back
  to the Kaggle/GitHub datasets for history.
- Policy for us: cache every response to disk, never re-download a finished
  game, wait about 1 second between requests.
- Licensing: NBA data is for personal, non-commercial use. We do not
  redistribute the raw data in the public repo (data/ is git-ignored); users
  regenerate it locally.
