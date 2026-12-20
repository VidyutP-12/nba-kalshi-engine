# Architecture

This document explains how the system is organized and why. It is a living
document: update it whenever a component is added or a design decision changes.

## 1. The one-sentence version

Collect NBA box scores and Kalshi market prices, turn each player's history
into a **probability distribution** for tonight's points / rebounds / assists,
read off P(stat ≥ threshold) for every Kalshi market, and rank the YES and NO
sides by fee-adjusted expected value and risk. **Recommendation only; the
system never places trades.**

## 2. Data flow

```mermaid
flowchart LR
    subgraph Ingestion
        A1[nba_api<br/>stats.nba.com] --> R[(Raw cache<br/>JSON files)]
        A2[NBA injury report PDFs] --> R
        A3[Kalshi public REST API] --> R
    end
    R --> DB[(SQLite<br/>games, players,<br/>box scores, markets,<br/>price snapshots)]
    DB --> F[Feature builder<br/>point-in-time, as-of date]
    F --> M[Models<br/>minutes x per-minute rate<br/>-> distribution]
    M --> P[Probability engine<br/>P(X >= k)]
    P --> BT[Backtester<br/>walk-forward, prediction log]
    DB --> MK[Market mapper<br/>ticker -> player, stat, threshold]
    P --> E[Economics<br/>fees, EV, break-even]
    MK --> E
    E --> REC[Recommender<br/>rank, bucket 2x/3x/5x,<br/>reasons + risks]
    REC --> UI[CLI report -> later Streamlit]
```

## 3. Packages (inside `src/nba_kalshi/`)

| Package | Responsibility | Depends on | Status |
|---|---|---|---|
| `config.py` | Load settings from `.env` / environment variables | python-dotenv | Phase 1 |
| `data/` | Talk to external sources, cache raw responses, write to SQLite | requests, nba_api | Phase 1 |
| `storage/` | SQLite schema and read/write helpers | sqlite3 (built in) | Phase 1 |
| `features/` | Turn box scores into model inputs **as of** a date | pandas | Phase 2 |
| `models/` | Baselines, distributions, ML models, calibration | numpy, scipy, scikit-learn | Phase 3-5 |
| `evaluation/` | Backtests, Brier score, log loss, calibration curves | scikit-learn, matplotlib | Phase 4 |
| `markets/` | Kalshi client, market parsing, **contract economics** | requests | **economics done** |
| `recommend/` | Combine probabilities + prices into ranked opportunities | (internal) | Phase 7 |

Rule: arrows only point one way. `markets/` never imports `models/`, and
`models/` never knows Kalshi exists. The recommender is the only place they
meet. That keeps each piece testable alone, and lets us later swap a
component (say, a C++ inference kernel) without touching the rest.

## 4. Key design decisions

### 4.1 Predict a distribution, not a number
A Kalshi market asks "Will Cooper Flagg score 25+?" To answer that we need
P(points ≥ 25), which needs the **whole distribution** of points, not just the
mean. Plan:

1. Predict **expected minutes** (the biggest single driver and the one
   injuries/blowouts change).
2. Predict **per-minute rates** (points/min, rebounds/min, assists/min).
3. Combine into a count distribution. Candidates we will compare:
   Poisson (variance = mean), Negative Binomial (variance > mean, usually
   more realistic for points), and a Normal with continuity correction.
4. Later, compare against ML models that output distributions directly
   (e.g. quantile gradient boosting) and calibrate the results.

### 4.2 Everything is "as of" a timestamp (no data leakage)
Every feature is computed from games **strictly before** the game being
predicted. The feature builder takes `as_of_date` as an argument, and tests
check that shuffling future games does not change past features.

### 4.3 Kalshi thresholds are "≥"
Verified live (Dec 19, 2026): a market titled "Cooper Flagg: 45+ points"
has `floor_strike = 44.5` and `strike_type = "greater"`, i.e. YES iff
points ≥ 45. The market mapper converts every market into
`(player, stat, k)` meaning "stat ≥ k".

### 4.4 Inactive players settle at a "fair price"
Per the market rules, if a player is inactive or never takes the court, the
contract settles to a fair price instead of NO. So our model should estimate
P(stat ≥ k | player plays), and the risk section of each recommendation must
flag minutes uncertainty (minutes restrictions, early blowout exits) rather
than DNP risk alone.

### 4.5 Use executable prices, not mid-prices
To buy YES you pay the **YES ask**; to buy NO you pay the **NO ask**. The
economics module always evaluates the ask you would actually pay, plus fees.

### 4.6 Log Kalshi prices from day one
Kalshi NBA player props only started in fall 2026, so there is little price
history to backtest against. We will start a small price-snapshot logger
early (Phase 1) so that by the time the models are ready we have weeks of
real market data to evaluate against.

## 5. Storage

SQLite is a single file on disk, ships with Python, needs no server, and
handles millions of box-score rows easily. If we outgrow it, the `storage/`
layer is the only thing that changes. Data files are git-ignored.
