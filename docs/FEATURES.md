# Feature catalog

Every feature is computed **as of** the morning of the game, from games
strictly before it. Each feature must earn its place: we add it, measure
whether out-of-sample Brier score / log loss improves, and drop it if not.
"Sounds predictive" is a hypothesis, not evidence.

Status: ⬜ planned · 🔄 building · ✅ validated · ❌ tested, no value

## A. Player form (Phase 2)
| Feature | Why it might help | Status |
|---|---|---|
| Rolling mean of stat and minutes: last 5 / 10 / 20 games | Recent role and form | ✅ |
| Exponentially weighted mean (half-life ~10 games) | Smooth recency weighting instead of hard windows | ✅ (half-life 8) |
| Season-to-date and previous-season per-minute rates | Stable baseline; previous season weighted by roster continuity (D) | ✅ last season counts like 10 extra games (`*_last_season_pull`); roster continuity not built |
| Rolling standard deviation | Feeds the width of the predicted distribution | ⬜ |
| Usage rate, shot attempts, free-throw attempts per minute | Opportunity drives points more than past points do | ✅ shot and free-throw attempts help points and assists; usage added about the same |
| Starter vs bench, minutes trend | Role changes | ✅ minutes in the last game and last 3 games (no free starter data yet) |

## B. Head-to-head vs this opponent (requested by vid)
| Feature | Why it might help | Status |
|---|---|---|
| Player's per-minute stat vs this opponent, current + last season only | Matchup-specific effects | ❌ replaced by the shrunk version below |
| Same, shrunk toward the player's overall rate (empirical Bayes) | Only 2-4 games per season vs one team: raw averages are mostly noise; shrinkage weights them by sample size | ❌ no clear gain on 2024-25 or 2025-26 for any stat |
| Overlap of the opponent's rotation then vs now | A matchup from when the opponent had a different roster is less relevant | ⬜ |

## C. Teammate context (requested by vid)
| Feature | Why it might help | Status |
|---|---|---|
| Player's rates **with vs without** each key teammate (on/off splits) | e.g. Dylan Harper's rebounds with vs without Wembanyama | 🔄 tested: about 0.2% better on assists in both test seasons, little for points and rebounds. Not built in yet |
| Usage / rebound / assist share **vacated** by tonight's absent teammates | When a high-usage teammate sits, that opportunity goes somewhere | ✅ points (helps in both test splits); rebounds and assists unclear. `missing_*` columns |
| Rebound competition: summed rebound rate of expected teammates in the rotation | Rebounds are a shared, limited resource | ⬜ |
| Primary ball-handler present? (for assists) | Assist opportunities depend on who runs the offense | ⬜ |

## D. Recency and roster continuity (requested by vid)
| Rule | Reason |
|---|---|
| Player features use current season + previous season only, with decay weights | 1980s Mavericks data says nothing about tonight |
| Previous season's weight scales with **roster continuity** (share of minutes returning, same team, same coach) | Last year is useful only if the context is similar |
| Player traded mid-season -> post-trade games weighted up | New team, new role |
| Models may still *learn general relationships* from ~5-8 seasons | "How much does usage rise when a star sits?" is a league-wide pattern; more data helps estimate it. That is different from using old games as a player's own features. |

## E. Opponent and game context
| Feature | Why it might help | Status |
|---|---|---|
| Opponent defensive rating, pace (rolling, as of date) | Fewer possessions = fewer counting stats | 🔄 small gain in one split, none in the other |
| Opponent rebounds / assists allowed (all positions) | Better than defensive rating for these two | ✅ rebounds and assists |
| Opponent stats allowed **by position** | Much larger sample than player-vs-team history | ⬜ |
| Projected game pace (both teams) | | ⬜ |
| Point spread and game total from Kalshi's own `KXNBASPREAD` / `KXNBATOTAL` markets | Free market estimate of blowout risk (starters sit in 4th quarter) and scoring environment | ⬜ |
| Rest days, back-to-back, games in last 7 days, travel | Fatigue, load management | ❌ rest days / back-to-back: no clear gain so far; travel and load not built |
| Home vs away | Small but measurable | ❌ no clear gain so far |
| Injury report status (questionable, returning from injury -> minutes cap) | Minutes uncertainty | ⬜ (Phase 6) |

## F. Opportunity / tracking stats (nba_api tracking endpoints)
| Feature | Why it might help | Status |
|---|---|---|
| Rebound chances per minute | Rebounds = chances x conversion; chances are more stable | ⬜ |
| Potential assists per minute | Assists = potential assists x teammates' shooting luck | ⬜ |
| Personal fouls per minute | Foul trouble limits minutes | ⬜ |
