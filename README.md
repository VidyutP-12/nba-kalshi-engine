# NBA player props vs Kalshi

How likely is it that a player scores 25 or more tonight, and does the market agree?

This project predicts full probability distributions for NBA points, rebounds and assists,
and compares them with live prices on the [Kalshi](https://kalshi.com) prediction market.
It saves every forecast before tip-off and scores it after the game.

**It only makes paper picks and never places trades. I have not shown that it beats the
market.** See [Results](#results).

![Dashboard with tonight's paper picks, reasons and risks](docs/images/dashboard.png)

## Results

Walk-forward backtest on the 2026-27 season through December 28, 2026. Each week, the model trains
only on earlier games and then forecasts the week: 3,802 player games in 337 NBA games.

The Brier score is the average squared gap between the probability and what happened, so
lower is better. The rival is the player's own hit rate so far this season.

| Stat | This model | Player's own history | Difference (95% range) |
|---|---|---|---|
| Points | **0.1024** | 0.1076 | -0.0053 (-0.0063 to -0.0043) |
| Rebounds | **0.1097** | 0.1161 | -0.0064 (-0.0076 to -0.0053) |
| Assists | **0.0991** | 0.1046 | -0.0055 (-0.0066 to -0.0044) |

The probabilities can be taken at face value: things the model calls 70% likely happen
about 70% of the time.

![Calibration for points, rebounds and assists](docs/images/calibration.png)

**Against Kalshi, it is too early to say.** On the first 10 games with saved prices (1,092
markets), the model scored 0.1542 and Kalshi 0.1548. The 95% range of the difference is
-0.0060 to +0.0054, so that is a tie. It is also a replay of games I had already seen while building the
model. The fair test is the log of forecasts saved before tip-off, which started on
December 29, 2026. I will not draw conclusions before 100 games.

## How it works

1. **Collect.** Box scores and schedules from stats.nba.com, the NBA's official injury
   report (a PDF every 15 minutes) and Kalshi prices go into SQLite. A scheduled task takes
   price snapshots six times a day.
2. **Build features** from earlier games only: recent form, minutes, shot attempts, last
   season's level, pace, what the opponent allows, and which teammates are out.
3. **Predict the mean** with a linear regression.
4. **Predict the spread** with a negative binomial distribution, which gives P(25+ points)
   or any other threshold.
5. **Compare** with the price of YES and NO after fees, and list picks with reasons and risks.
6. **Score** the saved forecasts after the games.

The spread matters as much as the mean. A Poisson model assumes the variance equals the
mean, but real scoring varies two to three times as much, so Poisson badly
underestimates big games.

![Variance of points compared with Poisson and with this model](docs/images/spread.png)

## Live desk

`python scripts/live.py` follows tonight's games and opens one page with picks, combos and alerts.
It refreshes about every 20 seconds while it runs. It only informs: it cannot place trades and has
no access to a Kalshi account.

- **In-game model.** Gradient-boosted trees predict the rest of each player's game from the clock,
  score, minutes, fouls and what he has done so far. They learned from 4,920 games of play-by-play.
  On a season they had not seen, their error (Poisson deviance) was 7% lower than "pregame average
  times time left" for points, 6% for rebounds and 5% for assists.
- **Combos** use picks from different games that start within 45 minutes of each other, with the
  highest price worth paying for a $5 stake.
- **Paper account.** `scripts/paper_report.py` follows the picks with pretend money: real asking prices,
  fees, only what is on offer, and Kalshi's own payouts. Combos are left out, because their prices are private quotes.
- **Watch it** follows a position and says when selling beats holding.

What the play-by-play says about common beliefs:

| Belief | What the data shows |
|---|---|
| A hot first half means a hot second half | Barely. Players 8 to 12 points above their usual pace scored 0.4 points more than normal after half-time |
| Starters sit in blowouts | Strongly. Starters up or down 25+ after three quarters scored about 1.4 points in the fourth instead of 4.4 |
| Underdogs often get close enough to sell | Often, but not yet proven profitable. See `scripts/test_underdogs.py` |

## What I learned from testing

| Idea | Result |
|---|---|
| Missing teammates, shot attempts, last season's average | Helped, so they are in the model |
| One spread setting for every player | Wrong for stars, so variance is now a line in the mean |
| A separate model for minutes | Better minutes, same probabilities, so left out |
| LightGBM instead of the linear model | Slightly worse alone, under 0.4% better combined, so left out |
| A player's history against tonight's opponent | No clear gain |
| Home court and back-to-backs | No clear gain |

## Avoiding fooling myself

- **No leakage.** A test rewrites future games and checks that no earlier feature changes.
- **Only what was known.** Past injury reports and prices are read as of a moment in time.
- **Choose, then confirm.** The latest features were chosen on 2024-25 and 2025-26, then confirmed on 2026-27.
- **Honest ranges.** Markets on one game win and lose together, so ranges come from
  resampling whole games.
- **The winner's curse.** The biggest gaps to the market are often the model's biggest
  mistakes. Picks use the average of both probabilities, and very large gaps are skipped.

## Limitations

- Only a few games have saved market prices so far.
- Player props on Kalshi are new, and often few contracts are on offer at the listed price.
- Live scores come from Kalshi's public API and run a little behind the game, so some live gaps to
  its prices are just old data. The box score has no lineups, so we judge who is on the court by
  whose minutes went up in the last two minutes of play.
- The in-game model has not been scored against live Kalshi prices yet.
- The model does not know about minutes limits or news outside the injury report.
- Earlier model choices looked at 2026-27 results, so the backtest is slightly optimistic.

## Run it yourself

Needs Python 3.12 or newer. Step by step for Windows: [docs/SETUP_WINDOWS.md](docs/SETUP_WINDOWS.md).

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest

python scripts/ingest_nba.py --seasons 2024-25 2025-26 2026-27
python scripts/ingest_injuries.py --since 2026-10-20
python scripts/backtest.py              # the results table above
python scripts/snapshot_kalshi.py       # prices, injuries and tonight's forecasts
python scripts/build_dashboard.py       # opens the dashboard
python scripts/live.py                  # the live desk, during games
```

`scripts/schedule_snapshots.ps1` makes Windows take the snapshots by itself. Raw data is
downloaded to your computer and is not part of this repository.

## More

[Architecture](docs/ARCHITECTURE.md) · [Data sources](docs/DATA_SOURCES.md) ·
[Every feature tested](docs/FEATURES.md) · [Roadmap](PROJECT_ROADMAP.md) ·
[Learning log](LEARNING_LOG.md)

## Disclaimer

A student project for learning. Not financial advice. You can lose everything you pay for a
contract. Check Kalshi's rules for your age and state.
