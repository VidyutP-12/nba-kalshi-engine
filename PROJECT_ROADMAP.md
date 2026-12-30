# Project roadmap

Legend: ✅ done · 🔄 in progress · ⬜ not started

## Approved decisions (2026-12-19)
- nba_api (stats.nba.com) is the primary NBA source, with Kaggle/GitHub datasets as fallback; Basketball Reference is not used.
- Core model: expected minutes x per-minute rate -> count distribution -> P(stat >= k).
- The Kalshi price snapshot logger starts in Phase 1, before the models exist.

## Phase 0: Foundation ✅
- ✅ Research and verify data sources ([docs/DATA_SOURCES.md](docs/DATA_SOURCES.md))
- ✅ Architecture ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md))
- ✅ Contract economics module (fees, EV, break-even, YES/NO evaluation) + 17 tests
- ✅ Data source health check script
- ✅ Windows environment set up ([docs/SETUP_WINDOWS.md](docs/SETUP_WINDOWS.md))
- ✅ GitHub repository created, first commit pushed
- ✅ Exercise 1: `best_side()` (written by vid)
- ✅ `check_sources.py` run from your laptop: Kalshi, stats.nba.com and cdn.nba.com all reachable

## Phase 1: Data ingestion ✅
- ✅ Config loading (`.env`), logging setup
- ✅ SQLite schema: player game logs (upsert, indexes)
- ✅ nba_api downloader with caching, retry, and polite rate limiting (`scripts/ingest_nba.py`)
- ✅ Ingested 2025-26 and 2026-27 player game logs (35,983 rows)
- ✅ `player_recent_games` query helper with leakage test (exercise 2, written by vid)
- ✅ Team game logs (3,422 rows) and schedule, both seasons, ingested 2026-12-29
- ✅ `estimate_possessions` and `defensive_rating` with tests (exercise 4, written by vid)
- ✅ Kalshi client: list NBA prop markets, parse ticker -> (player, stat, threshold)
- ✅ **Kalshi price snapshot logger**: first snapshot 2026-12-21, 1,160 markets
- ✅ `parse_event_ticker` with 2 tests (exercise 3, written by vid)
- ✅ Automatic snapshots, six a day, via Windows Task Scheduler (`scripts/schedule_snapshots.ps1`), running since 2026-12-29

## Phase 2: Exploration and features 🔄
- ✅ Distribution charts (`scripts/plot_player.py`): points are overdispersed (variance about 3x the mean), so plain Poisson does not fit
- ✅ `dispersion_index`, `recent_average`, `mean_absolute_error` with tests (exercises 5-7, written by vid)
- ✅ First walk-forward comparison of averages (`scripts/compare_windows.py`)
- ✅ `blended_average` (exercise 8, written by vid) and best-weight search (`scripts/tune_weight.py`)
- ✅ Point-in-time feature table with a leakage test (`features/builder.py`)
- ✅ Feature test on two train/test splits (`scripts/evaluate_features.py`): missing teammates help points the most

Still to come:
- Exploratory analysis notebook: distributions of points / rebounds / assists
- Position matchups (`docs/FEATURES.md`)

## Phase 3: Statistical baselines 🔄
- ✅ Mean from a linear regression, spread from a negative binomial (`models/stat_model.py`)
- ✅ Poisson vs negative binomial on unseen 2026-27 games (`scripts/evaluate_probabilities.py`): negative binomial clearly better for points, about equal for rebounds and assists
- ✅ Brier score and calibration table
- ✅ First comparison with Kalshi prices (`scripts/compare_with_market.py`): 10 games from Dec 21, too few to judge
- ✅ Injury report: who is out, as known at any past moment (`data/injury_report.py`, `scripts/ingest_injuries.py`); saved with every price snapshot
- ✅ Forecasts for tonight next to Kalshi prices (`scripts/predict_tonight.py`)
- ✅ Spread fitted as variance = a + b x mean, instead of one r for everyone (stars had far too much spread)
- ✅ Absences measured against what is usual for the player (`extra_missing_*`)
- ❌ Tried a separate minutes model: predicted minutes a little better, but did not improve the probabilities, so not used
- ⬜ Minutes x per-minute-rate model

## Phase 4: Backtesting 🔄
- ✅ Every snapshot saves our forecasts before tip-off (`predictions` table); they are never changed
- ✅ Track record against Kalshi with a margin of error by game (`scripts/track_record.py`)
- ✅ Walk-forward backtest, one week at a time (`scripts/backtest.py`): beats the player's own history for points, rebounds and assists
- ✅ Replay of past snapshots (`scripts/compare_with_market.py`)
- ⬜ Collect 100+ games of saved forecasts before judging the model against Kalshi

## Phase 5: Machine learning 🔄
- ✅ LightGBM tuned on 2025-26 and raced on 2026-27 (`scripts/compare_models.py`): slightly worse alone, about 0.1% better on points and rebounds on top of the linear model
- ✅ Decision: keep the simple model, because that gain is too small to be worth the complexity
- ✅ Repeated with five seasons: still under 0.4% better, so the simple model stays
- Rule: a new model must beat the simple one out of sample, or we keep the simple one

## Phase 6: Game context 🔄
- ✅ Injury report and missing teammates
- ✅ Shot attempts, latest minutes, last season's level, rebounds and assists the opponent allows (model `nb-2`). Chosen on 2024-25 and 2025-26, confirmed on 2026-27
- ❌ Player vs this opponent, newly traded, home, back-to-back: no useful gain
- ⬜ Blowout risk from Kalshi's spread and total markets

## Phase 7: Recommendation engine 🔄
- ✅ Paper picks for YES and NO at the real ask, after fees (`scripts/recommend.py`); never places trades
- ✅ Defences against the winner's curse: probability averaged with Kalshi's, very large gaps left out
- ✅ Payout groups (2x / 3x / 5x), reasons, risks, and "no opportunities"
- ✅ Picks scored in `scripts/track_record.py`, next to the value they claimed
- ⬜ Fit how much to trust ourselves vs Kalshi (`OUR_WEIGHT`), once there are 100+ scored games

## Phase 8: Presentation 🔄
- ✅ README with results, limitations and charts (`scripts/make_charts.py`)
- ✅ Dashboard: one HTML page, rebuilt by every snapshot (`scripts/build_dashboard.py`). No Streamlit, so there is no server to keep running
- ⬜ Update the README once there are 100+ scored games against Kalshi

## Live desk 🔄
- ✅ In-game model trained on four seasons of play-by-play (`scripts/train_live_model.py`)
- ✅ Win chances for teams, and a test of buying underdogs early (`scripts/test_underdogs.py`)
- ✅ Combos across games at similar times, up to $5
- ✅ One live page with alerts and positions to watch (`scripts/live.py`)
- ✅ Kalshi's fee checked: the standard fee applies to NBA props and to combos
- ✅ First live test during real games (2026-12-29)
- 🔄 One-week paper account: $24 from 2026-12-30 to 2027-01-05 (`scripts/paper_report.py`)
- ⬜ Score 100 live games against Kalshi's prices
- ⬜ Test leaning on Kalshi's pregame price for player picks, as we already do for game winners
- ⬜ Phone alerts, if a free way works well

## Phase 9: Extensions ⬜
- More stats (3PM, steals, blocks, PRA, double/triple-doubles), daily automation,
  notifications, C++ inference, CPU/GPU/FPGA benchmarking
