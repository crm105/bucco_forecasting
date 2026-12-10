# Do the team-assembly layers earn their place? Frontier ablations (2026-12-09)

**Status: none of the three layers measurably helps the forecast. Leaving each one out ties
the frontier on wins, players and team WAR. All three earlier gains were noise, and on the
current models the signs have flipped. Decision on what to remove is pending.**

Question: does the frontier (`ml_il_sim_depth`, 9.303 wins RMSE) gain anything from the
injured-list simulation, the lineup optimizer and the depth credit? Each was adopted on an older
model, on gains of 0.00–0.02 wins ([injury_sim.md](injury_sim.md), [il_model.md](il_model.md),
[lineup_optimizer.md](lineup_optimizer.md), [ml_playing_time.md](ml_playing_time.md)).

Same learned projections, fits and seeds as the frontier; one layer off at a time. No model was
refitted. Scripts: `docs/R&D/scripts/frontier_ablations.py` (variants) and
`frontier_ablations_score.py` (scores). Per-player projections are cached in
`data/cache/derived/player_projections/abl_*.pkl`, backtests and 2027 forecasts in
`data/cache/derived/ablations/`.

| Variant | What changes |
| --- | --- |
| `abl_frontier` | The frontier, rerun: 9.3035, the production backtest to four decimals |
| `abl_no_sim` | One average season: each player at his expected availability (capacity × E[A] = his projection), lineups and staffs optimized once. Leverage, DH credit, batter cap and depth credit unchanged |
| `abl_no_lineup` | Batters at their learned PA as given, each at his own projected WAR (own position, no switches, no DH credit). Batting PA are also not re-allocated in the injury draws. Pitching is exactly the frontier's |
| `abl_no_depth` | The frontier's own draws, with pitching WAR taken before the depth credit |

## Wins

**Wins backtest, 2012–2026 without 2020 (420 team-seasons). "Seasons better" and t compare each
season's mean squared error with the frontier's; negative t means the variant is better.**

| Variant | Wins RMSE | MAE | 80% cover | Seasons better | t |
| --- | --- | --- | --- | --- | --- |
| Frontier | 9.303 | 7.419 | 79.0% | | |
| No injury simulation | 9.295 | 7.404 | 78.3% | 7 of 14 | −0.37 |
| No lineup optimizer | **9.289** | **7.397** | 78.6% | 8 of 14 | −0.50 |
| No depth credit | 9.297 | 7.409 | 79.0% | 5 of 14 | −0.91 |

Every variant comes out 0.006–0.014 wins *better* than the frontier, all well inside the noise.
The depth credit changes nothing visible before 2022. In 2022–26 it is worse in three seasons
(2022 +0.07, 2024 +0.03, 2025 +0.03) and better in two (2023 and 2026, −0.02).

## Players and team WAR

**Player error, RMSE, 2012–2026 without 2020. Playing time is scored on everyone on an Opening
Day 40-man or in its organization's depth, or who played. "In WAR" counts each PA or inning
missed at the player's projected WAR rate.**

| Variant | Hitter PA | Hitter PA bias | Hitter PA error in WAR | Pitcher IP | Pitcher IP error in WAR |
| --- | --- | --- | --- | --- | --- |
| Frontier | 81.14 | −10.5 | **0.233** | **21.50** | **0.224** |
| No injury simulation | 80.88 | −10.0 | **0.232** | 21.54 | 0.226 |
| No lineup optimizer | **79.39** | **−5.8** | 0.235 | **21.50** | **0.224** |
| No depth credit | 81.14 | −10.5 | 0.233 | 21.50 | 0.224 |

Rates do not change (WAR per 600 within 0.003 and 1.80 for all). The injury simulation's earlier
case rested on value-weighted playing time ([il_model.md](il_model.md): 0.2413 → 0.2396). On the
current models, PA error in WAR moves by 0.001 for hitters and 0.002 for pitchers.

**Team WAR error, RMSE, centred by season.**

| Variant | Batting | Pitching | Total |
| --- | --- | --- | --- |
| Frontier | 6.169 | 4.670 | 8.648 |
| No injury simulation | 6.163 | **4.661** | 8.639 |
| No lineup optimizer | **6.133** | 4.670 | **8.593** |
| No depth credit | 6.169 | 4.668 | 8.646 |

The lineup optimizer costs 0.04 WAR of team batting error. Learned PA as given cut hitter PA
error by 1.8 and halve the bias. They lose 0.002 in value-weighted error, a tie. Caveat: listed
batters' learned PA can exceed the 6,240-PA team budget, and nothing trims them (16 of 450
team-seasons, at most 6,773). Team PA from listed batters average about 5,600, and replacement
level fills the rest.

## 2027 and compute

**How much the 2027 forecast moves without each layer (wins, against the frontier rerun).**

| Variant | Mean move per team | Largest move | Pirates |
| --- | --- | --- | --- |
| Frontier | | | 80.1 |
| No injury simulation | 0.23 | 0.63 | 80.3 |
| No lineup optimizer | 0.38 | 1.31 | 79.8 |
| No depth credit | 0.12 | 0.50 | 80.0 |

Compute, for a backtest that computes each season once: frontier 331 s (50 draws, 8 workers);
without the simulation 56 s on **one** worker, roughly 50 times less CPU. The production CLI
computes each season twice (the fit uses as-of None, the prediction Opening Day: two cache
keys, same result), so a real `bucco backtest` takes about twice this.

The simulation's per-team spread (`PlayerData.sim_sd`) feeds nothing: forecast ranges come from
the fitted line's residual sd, and only the mean lineups (`sim_allocations`) reach the outlook.

## Reading

* **Injury simulation.** A tie on every score, at roughly 50 times the compute. Its claimed
  benefits (a deep roster beats a top-heavy one, team-specific ranges) do not show in the misses,
  and the range is not used. Removing it is the simplification with the most to gain.
* **Lineup optimizer.** No accuracy case: learned PA as given tie on wins and are better on
  hitter PA and team batting. What it does buy is structural: positions, DH and the free-agent
  values on the outlook page (adding a player re-optimizes the lineup), plus enforcing the team
  PA budget. Keeping it for those reasons is a choice about the product, not about accuracy.
  The outlook could keep it while the forecast uses learned PA.
* **Depth credit.** Adopted as a channel for future improvements to depth projections, on a
  0.0004 gain. Today it is 0.006 worse with 5 of 14 seasons better. As a channel it costs nothing
  in compute and only reorders teams (centred by season). Whether to keep it depends on whether
  depth projections will actually improve.

Ceiling, as expected ([ml_playing_time.md](ml_playing_time.md)): with perfect rates, the
playing-time error left in team WAR is about 4.6, against 7.9 with perfect playing time. Team
error is mostly rate error, and none of these layers touches rates.
