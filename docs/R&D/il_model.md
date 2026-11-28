# Learned injured-list time and the per-player injury simulation (2026-11-27)

## What we tried

The learned PA and innings models (`marcel_ml_hitter_pa`) give expected playing time, with each
player's risk of missing time already inside. Here each player instead gets his own distribution
of injured-list time, his healthy capacity is his expected playing time over his expected
availability, and every simulated season draws his time on the list and re-runs the lineup and
staff optimizers (`marcel_ml_il_sim`). The earlier injury simulation drew from four group
distributions ([injury_sim.md](injury_sim.md)).

## The injured-list model

`bucco.models.ml.injuries` (`bucco fit-ml --targets injuries`, about 30 minutes): for every
Opening Day 40-man hitter and pitcher, a tree classifier gives the chance that next season's
injured-list days fall in each of six bins (none, 1-20, 21-45, 46-90, 91-140, 141+), fitted
walk-forward and tuned on log loss, on the learned playing-time models' inputs. Draws pick a bin,
then days uniformly within it. Holdout, 2012-2026 without 2020:

| | Log loss (model / earlier seasons' bin shares) | Expected days RMSE (model / base / last season's days) |
| --- | --- | --- |
| Hitters | 1.21 / 1.30 | 42.7 / 48.0 / 58.5 |
| Pitchers | 1.19 / 1.38 | 48.8 / 62.1 / 72.3 |

Calibrated in the middle and top of the range; the healthiest tenth lose slightly more time than
predicted.

**Hurdle alternative** (`fit_and_save(method="hurdle")`, not used): a yes/no tree model of any
time on the list, then a tree regressor of log days for players with some, with the spread
around it taken from the regressor's out-of-sample errors in earlier seasons, binned the same
way. Same holdout:

| | Log loss (hurdle / bins) | Expected days RMSE (hurdle / bins) |
| --- | --- | --- |
| Hitters | 1.198 / 1.206 | 43.1 / **42.7** |
| Pitchers | 1.214 / **1.193** | 49.7 / **48.8** |

The chance of any time ties the classifier (log loss 0.584 / 0.584 hitters, 0.548 / 0.550
pitchers); the days part is worse, most at the top (the most injury-prone tenth of pitchers:
108 expected days against 136). Spreads drawn from players with similar predicted days (3, 5 or
10 groups) helped a little (pitchers 1.204, 49.0) but not enough. Expected days set healthy
capacity in the simulation, so the bins stay.

## The simulation

Fifty draws per team-season. Time on the list is a hard limit (at most 700 PA, or the innings
cap, times the drawn availability); without it the fatigue curve let a player certain to miss most
of the season keep 350 PA. Each batter is also capped at his drawn anchor (`sim_cap=1.0`).
Players' playing time and WAR are their means over the draws, so `bucco evaluate` scores them,
and the outlook shows the forecast's mean lineups and staffs.

`bucco evaluate`, 2012-2026, same players (PA predictions with the prospect correction below):

| | Hitter PA RMSE | PA error in WAR | Pitcher IP RMSE | Team WAR | Wins RMSE |
| --- | --- | --- | --- | --- | --- |
| `marcel_ml_hitter_pa` | **79.45** | 0.2413 | 21.50 | **8.47** | 9.39 |
| Simulation, capped at the drawn anchor | 81.39 | **0.2396** | **21.42** | 8.52 | **9.38** |
| + DH credit for age (registered) | 81.13 | 0.2400 | 21.42 | 8.53 | 9.39 |
| + bench players fill replacement PA | 93.82 | 0.2497 | 21.42 | 8.62 | 9.44 |
| Simulation without the batter cap | 84.12 | 0.2396 | 21.43 | 8.51 | 9.38 |

"PA error in WAR" counts each PA missed at the player's projected WAR rate (new in
`bucco evaluate`), so a miss on a regular costs more than one on a replacement-level player: the
simulation's extra raw PA misses are mostly cheap ones. Wins: better than the frontier in 7 of 14
seasons (mean -0.02, t -0.5). It costs about 45 seconds per season against 1.

## Changes made along the way

* **PA for prospects new to the majors** (`hitters.correct_new_bats`): hitters with under 150 MLB
  PA last season and above-average projected bats were under-projected (-26 PA at +5 to +10 runs
  per 600, -104 above +10; 10 of 14 seasons). A walk-forward correction (about 5 PA per run above
  average) took that group's bias from -23 to -3 PA; hitter PA RMSE 144.65 to 144.30 (part of it
  refit drift: the base model's 2027 predictions moved by a mean +2 PA, sd 17, cause not traced).
  Hitters with 150-400 MLB PA, such as Valdez and Flores, were not under-projected.
* **DH credit for age** (`lineup_optimizer.DH_AGE_CREDIT`, 0.5 runs per 700 PA per year past 29):
  teams rest aging regulars at DH (2022-2026 share of games at DH: 7% at 28 and under, 17% at
  31-34, 43% at 37+). Without it the optimizer kept DH near 10% at every age; with it, within a
  few points at every age. Neutral on accuracy. It moves capped regulars little (Reynolds 7 PA,
  O'Hearn 12 at DH in 2027): they have no PA to spare.
* **Bench fill** (`roster_fill`, off): replacement-level PA given to part-time players within 5
  runs per 700 PA of replacement. Worse on every score, because it also gives the bench the PA
  that players off the Opening Day 40-man really get (636 per team, 2012-2026). Kept as an option.

## Why so much goes to replacement level

About 1,000 PA per team: about 640 are real (players off the Opening Day 40-man), about 200 come
from filling 6,240 PA when teams average about 6,100, and about 270 are bench capacity worth less
than replacement level at the open spot (a below-average hitter at DH rates just below
replacement). Learned PA are right on average, even for durable regulars and by age, but they are
means of skewed outcomes (durable regulars' median is 40-60 PA above their mean), and as hard caps
they keep a regular from his typical season. The PA budget is the cheap fix still to try.

## TODO

* Injured-list data: likely COVID-19 stints (2020-2022 10-day placements with no stated injury,
  back within 30 days: median 9 days and clustered by team) counted apart, and 2020's days and
  stints scaled to a full season. Built and saved as
  [patches/il_covid_and_2020_scaling.patch](patches/il_covid_and_2020_scaling.patch); not yet
  applied or refitted. The COVID part is small (2021 days -1.5%).
* Score playing time on the same population every season (2021 has no organization depth, so its
  RMSE is not comparable).
* The team PA budget (6,240 against about 6,100 actual).

## Status

Registered as `marcel_ml_il_sim` (simulation, batter cap, DH credit): 9.39 wins RMSE on
2012-2026, tied with `marcel_ml_hitter_pa`. 2027 Pirates 81.8 wins (10th). The outlook and forecast
pages use it.
