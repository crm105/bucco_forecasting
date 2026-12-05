# Frontier against Steamer, player by player (2026-12-05)

`scripts/compare_steamer.py`, from the cached projections (frontier ml_il_sim_depth, Steamer
through our optimizers), 2012–26 without 2020. Rates are scored on players both projected who
played 100+ PA / 30+ IP, centered by season and weighted by actual playing time. "Weight on
ours" is the slope of (actual − Steamer) on (ours − Steamer): 1 means ours carries all the
information, 0 Steamer, 0.5 an even split. Steamer's pitcher runs come from its projected FIP.

## Rates: a dead heat, with independent errors

| | Ours | Steamer | 50/50 blend | Weight on ours |
|---|---|---|---|---|
| Hitters, offense runs per 600 (5,719) | 15.83 | 15.89 | 15.62 (−1.3%) | 0.53 ± 0.04 |
| Pitchers, runs saved per 9 (5,562) | 0.744 | 0.745 | 0.729 (−2.0%) | 0.51 ± 0.03 |
| Hitters, WAR per 600 | 1.79 | 1.82 | 1.78 | 0.62 |
| Pitchers, WAR per 180 | 1.60 | 1.57 | 1.55 | 0.39 (0.51 in 2022–26) |

The two systems disagree by about a third of their error (sd 5.5 runs per 600 against 15.8),
and each disagreement is right about half the time, in almost every segment. An even blend beats
both by 1–2% with nothing fitted.

## Where each wins

| Segment | Ours | Steamer | Weight on ours | Biases (actual − projected) |
|---|---|---|---|---|
| Hitters, no MLB PA in 3 years (337) | **18.68** | 19.12 | 0.48 | ours −0.2, Steamer **+4.4** |
| Hitters, 1–599 MLB PA (1,791) | **16.92** | 17.10 | 0.58 | ours −0.2, Steamer +1.0 |
| Hitters, bottom consensus fifth | **16.86** | 17.19 | 0.60 | ours −0.3, Steamer +2.1 |
| Hitters, top consensus fifth | 15.11 | **15.00** | 0.42 | ours 0.0, Steamer −1.4 |
| Hitters 34+ (560) | 16.30 | **16.13** | 0.40 | ours **−1.7**, Steamer −1.2 |
| Hitters 25 and under (1,174) | 16.26 | 16.23 | 0.50 | ours **+1.1**, Steamer −0.3 |
| Pitchers, no MLB IP in 3 years (402) | **0.865** | 0.899 | 0.62 | ours 0.00, Steamer +0.11 |
| Pitchers, top consensus fifth | 0.711 | **0.701** | 0.38 | |

Playing time (everyone either model gave time to, or who played):

| | Ours RMSE / bias | Steamer RMSE / bias |
|---|---|---|
| Hitters, PA | **142.6** / −28 | 174.3 / +5 |
| Pitchers, IP | 20.5 / −2 | 21.0 / +2 |

**Ours wins on thin histories and playing time.** Steamer is too pessimistic about newcomers
who go on to play (+4.4 runs per 600): it projects talent for everyone in an organization, while
our models learn from (and are scored on) the players who actually reached the majors, so they
carry the selection that gets a newcomer 100 PA. The learned PA model knows roster context
(who is ahead of whom, injuries, organization depth); Steamer's PA are a depth-chart guess.

**Steamer wins at the top and with age.** It is better on the best fifth of hitters and
pitchers and on hitters 34 and older. Ours misses by age in both directions: too optimistic on
old hitters (−1.7) and too pessimistic on young ones (+1.1). Untested hypotheses: tree models
flatten extremes and age interactions that a parametric aging curve and long-history weighting
get right; Steamer may also carry information we lack (its own batted-ball and minor-league
modelling, roster news).

**Pitching WAR per 180** leans Steamer overall (0.39 weight) but not in 2022–26 (0.51); on the
runs scale it is a tie, so the gap is role and replacement bookkeeping (calibration.md).

## What it means

The frontier is not behind Steamer: same accuracy, different information. Two leads, each with
a ceiling stated:

* **Age.** Our age bias is a model fix, not a new input. Ceiling: removing both biases fully
  (−1.7 on 560 hitters, +1.1 on 1,174) is about 0.2% of hitter rate MSE, 0.1% RMSE: too
  small to chase.
* **Blending with Steamer.** 1.3% (hitters) and 2.0% (pitchers) rate RMSE with no fitting, the
  largest gain seen in any test this week. It goes against building our own model (Steamer is
  used today only to impute players we cannot project), so it is the user's call.

## The blend as a model: `ml_il_sim_depth_steamer` (2026-12-05), comparison only

`bucco.models.ml.steamer_blend`: each learned rate (offense runs per 600; runs saved per 9,
Steamer's from its FIP) an even average with Steamer's, level-matched per season; playing time,
injury draws and optimizers as the frontier. Not adopted: the user does not want the frontier to
depend on Steamer. It measures what Steamer knows that we do not.

| | Frontier | Blend | Steamer, optimized |
|---|---|---|---|
| Record RMSE (wins, 2012–26) | 9.36 | **9.22** | 9.58 |
| Team WAR total | 8.50 | **8.28** | 8.71 |
| Team WAR with perfect playing time | 7.99 | **7.65** | 7.75 |
| Hitter rate, off runs per 600 | 15.85 | **15.64** | 16.34 |
| Pitcher rate, runs per 9 | 0.74 | **0.73** | |
| Hitter PA RMSE | 80.7 | 80.5 | 97.1 |

2027: forecasts correlate 0.97 across teams, the blend slightly more spread (sd 6.9 against 6.6
wins). Pirates 80.7 wins, 17th (frontier 82.1, 10th): the lineup drops 1 WAR (28th either way)
and the bullpen rises (Montgomery 2.2 WAR); the rotation is unchanged.
