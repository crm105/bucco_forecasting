# Injured-list model inputs: pruned, kind of injury, pitch load (2026-12-06)

## What we tried

The injured-list model (`bucco.models.ml.injuries`, [il_model.md](il_model.md)) took the learned
PA and innings models' inputs whole: 315 for hitters, 386 for pitchers. In the saved 2027 models,
injured-list history and Opening Day status carried 29% of the hitter model's split gain and 57%
of the pitcher model's; about 220 hitter inputs of Statcast and box-score rates carried most of
the rest a sliver each. Three changes, each fitted walk-forward and scored against the saved
production fit (`scripts/eval_injury_inputs.py`; inputs chosen with
`injuries.fit_and_save(inputs=...)`):

1. **Pruned**: keep only inputs with a plausible tie to injury: injured-list history and Opening
   Day status, age and season (list rules changed in 2017, COVID lists in 2020-21), workload,
   roster context, one quality summary (the learned rate), and for hitters position, base
   stealing, sprint and bat speed, for pitchers fastball and slider velocity. 85 hitter and 113
   pitcher inputs (`injuries.select_features`).
2. **Kind of injury** (`bucco.models.ml.injury_history`, 30 inputs): what each past placement was
   for, from the transaction text (`intermediate.int__il_stints`).
3. **Pitch load** (`bucco.models.ml.pitch_load`, 21 pitcher and 4 hitter inputs): workload,
   velocity, mechanics and command from every MLB pitch since 2015.

## Kind of injury

94% of the 12,477 placements since 2009 name the injury ("Strained flexor muscle in his right
elbow"), from the placement or a transfer in the same episode; 2020-22 fewer (71-80%, COVID-list
placements carry none). An ordered keyword map gives each a body group (elbow 2,192, leg soft
tissue 2,060, core and back 1,961, shoulder 1,807, leg joints 1,395, hand 1,141, other arm 498,
head 375, other 1,048, mostly illness and no text; 3% of texted placements fall to other), a
severe flag (surgery, tear, Tommy John, fracture, stress reaction) and a traumatic flag
(contusion, laceration, concussion, a fracture other than a stress fracture). The text never
says how it happened, so a placement in the hand, arm, elbow, head or leg joints starting within
three days of the player being hit by a pitch is traumatic too (225 episodes, 128 of them hand).
Placements of a season ending at the same activation are one episode (2021 relists them).

Inputs: injured-list days by body group last season and over three; the most episodes in one
body group over four seasons; a severe episode in the last two; seasons since UCL surgery; the
traumatic share of four seasons' days; and the body group, severity and traumatic flag of the
episode he is in on Opening Day (the base inputs know only the list's length). Nothing after
Opening Day is used.

## Pitch load

Per player and season, given to the next: total pitches, pitches per start (mean, most, 105+
starts), relief outings the day after another or of 30+ pitches, the jump over his most in the
three seasons before; primary fastball velocity (95th percentile, his last 30 days minus his first
60, pitches 76 on minus 1-25 in long starts); release height and arm angle late minus early and
arm angle against the season before (2020 on); command: zone share, ball share (intentional and
automatic balls left out), fastball location spread around his mean for each batter side, batters
hit per 100 pitches, each late minus early, ball share against the season before. Hitters: times
hit per PA and over three seasons, bat speed late minus early (2023 on), games caught. Missing
before target 2016.

## Results

Holdout 2012-2026 without 2020, same players (hitters 7,801, pitchers 9,329); production is the
saved fit of the full inputs.

| | Hitters log loss | Hitters days RMSE | Pitchers log loss | Pitchers days RMSE |
| --- | --- | --- | --- | --- |
| Production (full inputs) | 1.2125 | 42.84 | 1.2015 | 49.14 |
| Pruned | 1.2060 | 42.80 | 1.1938 | 48.99 |
| Pruned + kind of injury | **1.1902** | **42.02** | **1.1792** | **48.06** |
| Pruned + pitch load | 1.2065 | 42.83 | 1.1993 | 49.01 |
| Pruned + both | 1.1903 | 42.06 | 1.1849 | 48.10 |

* **Pruned** against production: log loss better in 8 of 14 seasons for hitters (t -1.5), 11 of
  14 for pitchers (t -2.6). A tie for hitters, a gain for pitchers, with 70% fewer inputs.
* **Kind of injury** against production: log loss better in 12 of 14 seasons for hitters and 13
  of 14 for pitchers, days RMSE in 13 and 12; pitchers' days error falls 2.5-4 days in 2013-16.
  About 0.022 of log loss on top of the prune for both, against the model's 0.09-0.18 over plain
  base rates. The miss is 2021 (days RMSE worse for both): its last season, 2020, is the one with
  the least injury text.
* **Pitch load** adds nothing for hitters and costs pitchers: from 2017 (before it the inputs are
  missing and the fits are the same as pruned), log loss worse than pruned in 7 of 9 seasons, and
  worse with the kind-of-injury inputs than without (1.1849 against 1.1792). Univariate checks of
  each input against the kind-of-injury fit's errors in days (2016 on) find nothing large:
  workload goes the wrong way for a fatigue story (pitchers who threw more lost fewer days than
  predicted, rank correlation -0.13 in all 10 seasons: durable pitchers pitch); a late-season rise
  in ball share goes with more days (+0.02, 8 of 10 seasons), velocity fade with more days (-0.03
  on late minus early, 8 of 10); arm-angle change +0.05 in 5 of 5 seasons (8.6 more days, top
  fifth against bottom) on too short a history. Univariate: interactions (fade in older starters,
  command after heavy workloads) are not tested by them, only by the refit.

Slim pitch load (`inputs=("pruned", "types", "load_core")`: velocity fade, late-season ball and
zone share, arm-angle change; `pitch_load.CORE`) on top of pruned + kind of injury, pitchers 2017
on: log loss 1.2719 against 1.2757 without (better in 2 of 9 seasons), days RMSE 49.03 against
49.06 (5 of 9). A tie at best; hitters unchanged.

## Decision

Adopted 2026-12-06: production inputs are pruned + kind of injury (`injuries.PRODUCTION_INPUTS`).
Pitch load, full and slim, stays as an option, not used; arm angle may earn a retest with more
seasons.

Through the forecast (`ml_il_sim_depth`, same seasons), before and after:

| | Before | After |
| --- | --- | --- |
| Hitter playing time, PA RMSE (bias) | 81.50 (-10.59) | 81.43 (-10.67) |
| Hitter playing time, WAR | 0.23 | 0.23 |
| Pitcher playing time, IP RMSE (bias) | 21.61 (-2.97) | 21.53 (-3.00) |
| Pitcher playing time, WAR | 0.23 | 0.22 |
| Team WAR, total | 8.44 | 8.45 |
| Wins RMSE | 9.31 | 9.33 |

Playing time a little better for both; wins a tie (better in 6 of 14 seasons, every season within
0.12 wins; 2022-24 slightly worse). The injured-list model's own gain is clear; most of a player's
playing-time error is not injury.

The in-season question (timing, mid-season updating) is in
[injury_in_season.md](injury_in_season.md).
