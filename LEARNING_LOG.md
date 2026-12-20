# Learning log

One entry per development session. Newest at the top.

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

### Exercises
- [ ] Exercise 1 (see thread): `best_side()`
- [ ] Concept check questions (see thread)

### Mistakes encountered
- (none yet)

### Review
- Floating-point comparisons: why `0.1 + 0.2 != 0.3` and why we use `pytest.approx`

### What I can now implement independently
- (fill in after the exercise)
