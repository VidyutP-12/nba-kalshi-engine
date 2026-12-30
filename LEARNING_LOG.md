# Learning log

One entry per development session. Newest at the top.

---

## Session 3 (2026-12-29): event tickers and automatic snapshots

### Concepts introduced
- **String slicing**: `s[start:stop]` counts from 0 and leaves out `stop`; `.split("-")` cuts at a separator
- **Date parsing**: `datetime.strptime(text, "%y%b%d")`; the format codes must match the order in the text
- **Catching specific errors**: `except ValueError`, not `except Exception`, so real bugs are not hidden
- Testing that code fails correctly: `with pytest.raises(ValueError):`
- **Task scheduling**: Windows runs `snapshot_kalshi.py` six times a day (`scripts/schedule_snapshots.ps1`)

### Exercises
- [x] Exercise 3: `parse_event_ticker()` + 2 tests (60 tests passing)
- [x] Which team in the ticker is home? The second one: CHIDAL means CHI at DAL (checked on 11 games)
- [x] Exercise 4: `estimate_possessions()` and `defensive_rating()` + 2 tests (70 tests passing)
- [ ] Concept question: why do game logs upsert, but snapshots never overwrite?

### Basketball statistics
- **Possessions** = FGA + 0.44 x FTA - OREB + TOV; **defensive rating** = points allowed per 100 opponent possessions
- Per-possession numbers let us compare fast and slow teams fairly

### Statistics and ML
- **Poisson** assumes variance = mean; **dispersion index** = variance / mean (points are about 3)
- **Mean absolute error**; **regression to the mean**: hot streaks are part real, part luck
- **Train/test split**: choose settings on one season, score them on another
- **Variance and mean**: one negative binomial r for everyone makes variance grow with the square of the mean; real points grow roughly in a straight line
- **Keep it only if it helps**: the minutes model made the code bigger but not the forecasts better, so it was left out
- **Walk-forward backtest**: retrain each week on the past only, as in real use
- **Bootstrap by game**: redraw whole games, not single bets, because bets on one game win and lose together
- **Decision trees and boosting**: many small trees, each fixing the mistakes of the ones before
- **Significant is not the same as useful**: a gain can be real and still too small to matter
- **Choose, then confirm**: pick features on some seasons, then check the final choice once on a season you did not use to choose
- **Shrinkage**: early in a season, mix in last season, because a few games are mostly luck
- **Winner's curse**: picking the biggest gaps out of hundreds also picks our biggest mistakes, so the value we see is too good on average
- **Hot hand**: after a hot half, players do only slightly better than usual; most of the streak was luck
- **Fair price**: at a fair price, buying at 13 cents reaches 50 cents at most about 1 time in 4 (13 / 50)
- **Calibration chart**: what we said against how often it happened; a perfect model sits on the diagonal
- **Margin of error**: a change smaller than its margin could be noise
- **As-of data**: when testing on the past, use only what was published by that moment (`players_ruled_out(..., as_of)`)

### More exercises
- [x] Exercises 5-8: `dispersion_index`, `recent_average`, `mean_absolute_error`, `blended_average`, each with a test

### Mistakes encountered
- Unpacked 3 names from a split that gives 2 pieces. Lesson: print the intermediate value first.
- `"%d%b%y"` read 26DEC19 as 26 December 2019 with no error. Lesson: code that runs can still be wrong, so test the value.
- Missing `datetime` import was hidden by `except Exception`.
- `data/` in `.gitignore` also matched `src/nba_kalshi/data/`, so that code was never pushed. Lesson: `/data/` matches only the project root. Check GitHub, not just `git push`.
- pytest said 58, not 60: the new tests were not in the test file yet. Lesson: check the "collected" count.

---

## Session 2 (2026-12-21): Phase 1, data ingestion

### Concepts introduced
- **Configuration management**: settings from environment variables / `.env`, with defaults (`config.py`)
- **Logging** vs print: levels, timestamps, log files (`logging_setup.py`)
- **Relational databases / SQLite**: tables, primary keys, indexes, transactions
- **SQL**: `SELECT ... FROM ... WHERE ... ORDER BY ... LIMIT`; `?` placeholders and SQL injection
- **Upsert and idempotency**: re-running a pipeline must not duplicate data
- **Caching** and **exponential backoff** for an unreliable API
- **Dependency injection**: passing `fetcher` / `sleep` in so tests can use fakes
- pytest **fixtures** (`conn`, `rows`, `tmp_path`, `monkeypatch`)

### Mathematical / ML concepts
- **Data leakage**: features must use only games strictly before the prediction date; with `<=` a backtest peeks at the answer
- Why ISO dates (`YYYY-MM-DD`) sort correctly as text: biggest unit first, fixed width

### Exercises
- [x] Exercise 2: `player_recent_games()` (SQL query) + leakage test + ordering test (45 tests passing)
- [x] Concept questions: leakage (half: missed the backtesting angle), ISO date sorting (correct)

### Mistakes encountered
- Expected the game "the day before" (10-22) instead of the most recent existing game (10-21). Lesson: compute expected values from the actual fixture data; read pytest's `assert` diff.

### Review
- The difference between live prediction and backtesting, and why leakage only shows up in backtests
- Names are not unique IDs: switch to `player_id` when building features

### What I can now implement independently
- Simple parameterized SQL queries from Python
- Tests that use existing fixtures

---

## Session 1 (2026-12-20): Project kickoff

### Concepts introduced
- **Project layout**: `src/` package, `tests/`, `scripts/`, `docs/`; why code is split by responsibility
- **Virtual environments**: an isolated Python per project
- **Dependencies**: `requirements.txt` (what to install) vs `pyproject.toml` (what our package is)
- **Secrets handling**: `.env` (real values, git-ignored) vs `.env.example` (placeholders, committed)
- **Unit tests** with pytest: small, fast checks that a function does what we claim
- **REST APIs**: a URL + query parameters returns JSON (seen live with Kalshi)

### Libraries
- `math.ceil` (rounding fees up), `dataclasses.dataclass` (a class that mostly holds data)
- `typing.Literal` (a type that only allows `"YES"` or `"NO"`)
- `pytest`: `pytest.approx` for float comparison, `pytest.raises`, `@pytest.mark.parametrize`

### Important functions and classes
- `trading_fee`, `expected_value`, `break_even_probability`, `gross_multiplier`, `evaluate_side`, `SideEvaluation`

### Mathematical concepts
- A binary contract is a Bernoulli random variable: pays 1 with probability p, else 0
- EV per contract = p - cost; break-even probability = cost
- Fee is proportional to P(1 - P): the variance of a Bernoulli(P), maximal at P = 0.5
- P(win) and EV are different things: a 90% favorite can be negative EV

### Environment and tools learned
- Installing Python with `winget`; why a terminal must be reopened after an install (PATH is read once)
- PowerShell execution policy (`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`) to activate a venv
- Smart App Control blocks `pip.exe` / `pytest.exe`: always use `python -m pip` and `python -m pytest`
- Git loop: `git status` -> `git add .` -> `git commit -m "..."` -> `git push`; `-m` needs a quoted message
- VS Code: Explorer, Ctrl+P to open files, Restricted Mode / trusting a folder, Auto Save
- Objects and attributes: `evaluate_side` returns a `SideEvaluation`; read fields with `.expected_value`
- The REPL (`python` then type code) for exploring what a function returns

### Exercises
- [x] Exercise 1: `best_side()` written by me, plus 2 pytest tests (19 tests passing)
- [ ] Concept check questions (see thread)

### Mistakes encountered (and what they taught me)
- Typo `evaluateside` -> NameError. Read the error name; it says exactly what is missing.
- Passed `1 - p_yes` for NO although `evaluate_side` already flips it -> double flip. Read the function you call.
- `elif` with no condition -> SyntaxError. `elif` = "else if ___"; use `else:` when there is no condition.
- Compared YES to NO but never to 0, so a negative-EV side could be returned. "Which is better?" and "is it worth doing?" are separate questions.
- Special-cased the exact example (`p_yes == 0.5 and yes_ask == no_ask`) -> works for the test, fails in general. This is **overfitting**, the same failure mode as in ML.
- `ImportError: cannot import name 'best_side'` because the file was not saved. pytest reads the disk, not the editor.
- Test asserted `result is None` and then `result.side`: contradictory; also chose inputs that were not actually "both negative". Compute the expected answer by hand before writing a test.

### Review
- Floating-point comparisons: why `0.1 + 0.2 != 0.3` and why we use `pytest.approx`
- Run `python -m pytest` after every change instead of guessing whether code is right

### What I can now implement independently
- Small pure functions that call existing helpers and branch with `if / elif / else`
- Simple pytest tests: call a function, `assert` on the result, `is None` vs `==`
- The basic Git commit/push loop
