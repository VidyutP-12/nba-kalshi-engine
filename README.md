# NBA Player Prediction & Kalshi Market Analysis Engine

> **Status: early development (Phase 0).** No model results yet. Nothing in
> this repository claims, or should be read as claiming, profitability.

A Python system that estimates probabilities for NBA player stat outcomes
(points, rebounds, assists to start) and compares them to prices on
[Kalshi](https://kalshi.com) prediction markets, evaluating both YES and NO
sides after fees and spreads. **It is recommendation-only and never places
trades.**

## Why this is interesting

- Predicts full **probability distributions**, not just point estimates
- Strict **point-in-time** features and walk-forward backtesting to avoid leakage
- Measures **calibration** (Brier score, log loss, reliability diagrams), not just accuracy
- Models real **contract economics**: executable asks, fees, spreads, liquidity

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Data sources

See [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md). Raw data is not redistributed;
it is downloaded locally and git-ignored.

## Getting started

Windows step-by-step: [docs/SETUP_WINDOWS.md](docs/SETUP_WINDOWS.md). Short version:

```bash
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest
python scripts/check_sources.py
```

## Methodology, results, limitations

To be written as each phase is completed. See [PROJECT_ROADMAP.md](PROJECT_ROADMAP.md).

## Disclaimer

Educational project. Not financial advice. Prediction markets carry risk of
total loss of the amount paid for a contract. Check Kalshi's eligibility rules
for your age and state.
