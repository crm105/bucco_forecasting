# A play-level fielding model (2026-12-08, in progress)

Research toward a third fielding measure next to Statcast fielding run value and Defensive Runs
Saved (docs/R&D/fielding.md), built from the Statcast pitch data we already cache. Not in the
forecast. Scripts: `scripts/fielding_play_model/` (run with `uv run python <script>`; `plays.py`
first, about 30 minutes, writing `data/cache/derived/fielding_plays.parquet`).

## Objective

The measure that best projects next season's fielding **under the park conditions the player
will play in**, with nothing counted twice. Park-neutral is not the goal. Three parts:

| Part | Travels with the player | In the forecast |
| --- | --- | --- |
| Skill (range, hands) | Yes | Yes |
| Park main effect (a park turns some balls into hits for every team) | No | No: both teams play there, so it nets out in wins; crediting it to one side double counts |
| Player–park fit (skill worth more or less in his park; teams built for their park) | Partly | Yes, at next season's home park (`int__team_home_parks`) |

## Baseline model (v1)

Balls in play 2016–2026 (no home runs, no bunts; about 1.2M). One gradient-boosted 10-class
classifier, cross-fitted in three folds: the out started by position 1–9 (`hit_location`, the
first fielder) or no out (hit or error), from exit velocity, launch angle, spray angle (from
`hc_x`/`hc_y`), batter side, infield and outfield alignment and season. A fielder at position j is
credited `1[j started the out] − P(j)` on each ball; `P(j) / P(out)` is his share of the chance.
Runs: 0.8 per out. (Learning rate 0.15 diverged, held-out log loss 18; 0.05 with early stopping
is calibrated: log loss 0.536, mean P(out) 0.696 against 0.697.)

## Scoreboard (v1)

| Check | v1 | Reference |
| --- | --- | --- |
| Season runs vs Savant range runs (non-catchers, 1,500+ outs) | corr 0.50 | |
| Year-to-year reliability of the rate | 0.47 | Savant range 0.37 |
| Spread of season runs | sd 10.6 | Savant range 5.6 (0.8 runs per out is too much) |
| Park signature: team home-minus-road gap, repeat next season | infield 0.11, outfield 0.20 | |
| Player home-minus-road gap, repeat next season | stayed +0.13 / +0.12, moved −0.11 / −0.06 (IF / OF) | |

Team outcome: runs saved on balls in play (hits and errors against the league rate, 0.8 runs
each), correlated with each fielder's preseason projection (3:2:1, ballast 2,000 PA) times his PA
with the team; non-catchers; 2017–2026 without 2020 (270 team-seasons).

| Projection | All games | Road games | Road ground balls (IF) | Road air balls (OF) |
| --- | --- | --- | --- | --- |
| Production: Statcast + DRS, half each | 0.282 | 0.288 | 0.248 | 0.166 |
| Homebrew, all plays | **0.386** | 0.237 | 0.224 | 0.277 |
| Homebrew, road plays only | | | 0.155 | **0.299** |
| Thirds (homebrew from all plays) | 0.346 | 0.295 | **0.271** | 0.238 |

The by-type columns flatter the homebrew projection: its infield projection comes from infield
plays only, while production's is total fielding at every position.

Reading: the all-games lead is partly the home park, which v1 cannot separate. Home plays carry
real skill information for infielders (0.224 with them against 0.155 without) but not for
outfielders, whose parks differ. A player's own home edge barely repeats and does not travel.

Also tested with this data and closed: a recency half-life (within 1% of 3:2:1 either way;
`halflife_test.py`) and fielding per out in the field instead of per PA (tie;
`innings_ceiling.py`).

## Next (planned)

1. Batter sprint speed and base-out state (runners, outs) in the expected-out model: infield hits
   by fast runners and playing in are not the fielder's doing.
2. Park (venue) in the expected-out model, so skill is estimated apart from the park's main
   effect while every home play is kept; then a structured player–park fit (skill × park
   features, e.g. range × outfield size), evaluated at next season's park.
3. Run value instead of outs: split "no out" into single, double, triple and error.
4. A cleaner spray angle: `hc_x`/`hc_y` is where the ball was fielded, partly an outcome.
5. Projection: aging and position on top of 3:2:1.

Success: beat production on the all-games team outcome with the park main effect removed from
the projection (checked across parks), improve the home-games outcome only through the fit term,
then a wins backtest.

## v2: runner speed, base-out state and the ballpark (2026-12-09)

`plays_v2.py` adds the batter's sprint speed that season, runners on first/second/third and outs
to the expected-out model (`q_nopark`), and the same plus the ballpark from the schedule
(`q_park`). Skill credit is `made − q_park`; `q_park − q_nopark` is the park's main effect on
the ball. `scoreboard.py` scores every version the same way (its v1 figures differ slightly from
the tables above: the projection uses all plays and the park signature has no minimum chances).
Outcomes: road games (skill), and home vs visitors in the same park and season (park main effect
removed: skill plus fit).

| | v1 | + speed, base-out | + ballpark (skill) |
| --- | --- | --- | --- |
| Log loss | 0.536 | 0.531 | **0.528** |
| vs Savant range | 0.503 | 0.505 | **0.519** |
| Year-to-year | 0.469 | 0.462 | 0.392 |
| Park signature IF / OF | 0.11 / 0.32 | 0.13 / 0.32 | **−0.08 / −0.01** |
| Road, alone (production 0.288) | 0.274 | 0.287 | **0.289** |
| Road, thirds | 0.308 (6/9) | **0.313** (6/9) | 0.310 (5/9) |
| Home vs visitors, alone (production 0.180) | 0.147 | 0.165 | **0.167** |
| Home vs visitors, thirds | 0.184 (6/9) | **0.190** (7/9) | 0.189 (6/9) |

Speed and base-out state: small, consistent gains; alone the measure now ties production on road
games. The ballpark removes the park signature without losing outcome signal; part of the old
year-to-year reliability was the park repeating. Every fold hit the 500-iteration cap, so the
models are likely underfit.

### Iteration cap and the infield / outfield split (2026-12-09)

With the cap raised to 3,000, early stopping ends every fold at 501–658 rounds. Log loss moves
0.5310 → 0.5305 (no park) and 0.5277 → 0.5273 (park), and every scoreboard figure moves by
0.003 or less. The 500-round models were not meaningfully underfit.

`scoreboard.py` now also splits the team outcomes into infield (ground balls and popups) and
outfield (fly balls and line drives). Each player's projection is weighted by his share of
opportunities at infield or outfield positions, the same weighting for every measure.

Correlation of preseason projection with team runs saved, 2017–2026 without 2020, non-catchers
(n/9 = seasons better than production; the 3,000-round fits are within 0.003 of these):

| | Production | v1 | + speed, base-out | + ballpark (skill) |
| --- | --- | --- | --- | --- |
| Infield, road | **0.298** | 0.218 | 0.219 | 0.219 |
| Infield, home vs visitors | **0.240** | 0.169 | 0.176 | 0.173 |
| Outfield, road | 0.213 | 0.217 | 0.227 | **0.266** (6/9) |
| Outfield, home vs visitors | **0.115** | 0.091 | 0.096 | 0.092 |

Speed and base-out state do not help the infield, where the play model is well behind
production and adding it as a third component doesn't help (thirds 0.292). All of the play
model's edge is in the outfield, and it comes from separating the park: walls and dimensions
are real outfield park effects. Home vs visitors in the outfield doesn't improve, as expected
while the player–park fit is not modelled.

Next: use the play model for outfielders only, then add the player–park fit term so it can win
at home too.

## Teammates' outs cost nothing (2026-12-09)

Under `made − q`, a fielder is debited his expected share even when a teammate makes the out:
a third baseman called off a popup the shortstop catches loses that popup's share. New credit
(`load_v2(..., teammate_outs=True)` in `scoreboard.py`): on a hit each fielder gets `−q[j]`, as
before; on an out the fielder who started it gets `1 − P(out)` and his teammates get 0. Every
fielder still averages zero (`q[j]·(1 − P(out)) − (1 − P(out))·q[j]`). Taking over a ball a
teammate would have caught earns little, which is right in runs, and a fielder no longer pays
for his neighbours' range.

`plays_v2.py` now writes a ball id, the out flag and P(out) under each model, and keeps rows
for outs started by a fielder below the 2% opportunity cut (they were dropped). That fix alone
lifts the v2 rows below a little (infield road 0.219 → 0.233), so compare within this table.

`teammate_outs.py`: 8.0% of outs are started by someone other than the fielder the model
favoured, mostly short ↔ third, second ↔ first, short ↔ second and center ↔ the corners.
Players were debited a mean 11.6 runs a season (sd 12.4) for teammates' outs; shortstops 11.8
and second basemen 9.9, corner outfielders about 2.

Correlation of preseason projection with team runs saved, 2017–2026 without 2020, non-catchers
(n/9 = seasons better than production):

| | Production | v2 + park, made − q | v2 + park, teammates' outs free |
| --- | --- | --- | --- |
| vs Savant range | | 0.516 | **0.583** |
| Year-to-year | | **0.400** | 0.340 |
| sd runs | | 9.8 | 6.1 |
| All, road | 0.288 | 0.295 (4/9) | **0.309** (4/9) |
| All, home vs visitors | 0.180 | 0.179 (3/9) | **0.202** (6/9) |
| Infield, road | **0.298** | 0.233 | 0.239 |
| Infield, home vs visitors | **0.240** | 0.188 | 0.211 |
| Outfield, road | 0.213 | 0.254 | **0.271** (5/9) |
| Outfield, home vs visitors | **0.115** | 0.093 | 0.106 (5/9) |

The new credit is better on every team outcome and on agreement with Savant range, and alone
it now beats production on both all-ball outcomes. It still trails production in the infield.
Blending in thirds adds little over it alone (road 0.310, home vs visitors 0.197). Year-to-year
reliability and spread fall because the teammate debits were partly a stable team/position
artifact (a shortstop's neighbours repeat), not the player's skill.

## Run values instead of outs (2026-12-09): no gain

`plays_v3.py` splits "no out" into single, double, triple and error (13 classes, same inputs
and folds), each outcome worth its season mean Statcast `delta_run_exp` (out −0.25, single
+0.44, double +0.72, triple +1.00, error +0.45). Team runs saved on a ball = expected run value
− run value of what happened: all to the fielder who started an out, teammates 0; on a hit
shared by each fielder's share of the expected out. Every fielder still averages zero.

`scoreboard.py` now also scores team outcomes in run values (" runs"), so a measure that values
hit types right can show it; the older measures were dropped from its default list (their
figures are above).

Correlation of preseason projection with team runs saved, 2017–2026 without 2020, non-catchers;
outcome in run values (n/9 = seasons better than production):

| | Production | Outs credit (v2, teammates' outs free) | Run-value credit (v3) |
| --- | --- | --- | --- |
| All, road | 0.315 | **0.340** (4/9) | 0.325 (5/9) |
| All, home vs visitors | 0.204 | **0.216** (4/9) | 0.190 (5/9) |
| Infield, road | **0.294** | 0.244 | 0.230 |
| Infield, home vs visitors | **0.251** | 0.214 | 0.200 |
| Outfield, road | 0.262 | 0.312 (5/9) | **0.315** (7/9) |
| Outfield, home vs visitors | **0.167** | 0.150 | 0.152 |

Run values tie in the outfield and lose in the infield, on both the run-value and the outs
outcome (all balls, road 0.309 → 0.286 on outs). Whether a ball that falls is a single, double
or triple adds variance the fielder mostly doesn't control (runner, carom, park); the outs credit
keeps only the part he does. Keep the outs credit. The run-value outcome stays in the scoreboard:
every measure tracks it more closely than the outs outcome.

## Outfield from the play measure in the frontier (2026-12-09): no gain in wins

Candidate `ml_il_sim_depth_play` (registry, this branch only): the frontier with the outfield
part of each non-catcher's fielding from the play measure (v2 with the ballpark, teammates'
outs free): `(1 − s) × production + s × play_rate × PA`, s = his 3:2:1 share of chances in the
outfield (`player_inputs.play_fielding_rates`, `player_value.apply_play_outfield`). Ballast
1,000 PA, Statcast's, not the best of the grid below.

`calibrate.py`, correlation of the team projection with team runs saved in run values,
2017–2026 without 2020 (n/9 = seasons better than production; slope of outcome on projection,
where about 0.5 is calibrated because each outcome covers half a team's balls):

| Team projection | Road | Home vs visitors | Slope, road / home |
| --- | --- | --- | --- |
| Production | 0.315 | 0.204 | 0.61 / 0.56 |
| Outfield from play, ballast 500 | 0.355 (7/9) | 0.224 (5/9) | 0.65 / 0.59 |
| Outfield from play, ballast 1,000 | 0.350 (7/9) | 0.223 (6/9) | 0.71 / 0.64 |
| Outfield from play, ballast 2,000 | 0.337 (6/9) | 0.218 (6/9) | 0.75 / 0.69 |
| Outfield half play, ballast 1,000 | 0.338 (7/9) | 0.217 (6/9) | 0.68 / 0.62 |

Wins backtest, RMSE in wins, seasons the play measure touches (2017–2026 without 2020):

| | 2017 | 2018 | 2019 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 | All |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Frontier | 8.83 | 9.75 | 8.67 | 10.81 | 9.69 | 10.47 | 8.00 | 9.27 | 10.54 | 9.602 |
| Outfield from play | 8.96 | 9.92 | 8.74 | 10.85 | 9.66 | 10.41 | 7.96 | 9.19 | 10.61 | 9.631 |

All seasons 9.31 → 9.33; better in 4 of 9 touched seasons. It moves forecasts little (sd 0.44
wins). Pre-2017 seasons, which it cannot touch, differ by up to 0.02, a measure of run-to-run
noise. The early seasons, with one to three seasons of play history, lose; 2022–2025 gain; 2026
loses. The team fielding gain does not reach wins. Not adopted.

## Player–park fit (2026-12-09): no room

`park_fit.py`: outfield credit per chance on player-season-park cells against preseason skill
and skill × park difficulty (the park's main effect on outfield chances, leave one season out),
weighted by chances, standard errors clustered by player. b (skill × difficulty) −2.5 (2.9);
2017–2021 −0.7 (3.8), 2022–2026 −4.2 (3.5): no sign that range matters more in harder parks.
Applied at each team's home park the term moves team runs by sd 0.14 (max 1.4). With the
earlier finding that a player's home gap does not travel to his new park, the fit term is
closed.

## Why a better fielding projection does not lower wins error (2026-12-09)

`why_wins.py`, team-seasons 2017–2026 without 2020 (270). Actual team fielding: runs saved on
balls in play in run values, road plus home vs visitors (park-neutral; it includes the pitchers'
contact and luck). Wins error = forecast − actual.

1. Fielding surprise is large and matters: actual team fielding sd 39.8 runs, projected 10.5.
   Wins error on surprise −0.107 (0.014) wins a run; knowing team fielding exactly would take
   RMSE 9.60 → 8.71. Most of it is not predictable from players' records.
2. The forecast passes fielding through at face value: 0.098 wins per projected run.
3. The candidate's changes point the right way for fielding (corr with surprise +0.13) but the
   wrong way for wins: frontier error on the change +0.27 (0.15) wins a run, where −0.1 would
   mean it was worth its face value.
4. Fielding is under-weighted in the forecast, not over: frontier error on projected fielding
   −0.20 (0.05) wins a run, so a projected run is worth about 0.3 wins, not 0.1.
5. No double counting with the pitchers: last season's actual team fielding does not predict
   the error (−0.003 (0.016)) given the projection.
6. Together: the play change is negatively correlated with the production projection (−0.29),
   so it compresses the teams production rates best or worst. Production and play
   projections side by side: actual fielding loads on play (1.55 (0.61)) not production
   (−0.21 (0.59)), but wins error loads on production (−0.31 (0.15)) not play (+0.12 (0.15)).
   Scaling projected fielding up, in sample (optimistic): ×3 takes the frontier 9.60 → 9.36,
   the candidate 9.63 → 9.47.

Reading: the play measure predicts outs on balls in play better, but production's projection
carries wins information beyond that. Candidates: what Statcast and DRS measure that the play
model does not (outfield arms, double plays, holding runners: runs that never show as a hit or
an out), or a team-level factor fielding stands in for (the team pitching compression,
docs/R&D/staff_effect.md). The ×3 is a lead, not a fix: fix the model, not with a multiplier.

## Runs beyond the out (2026-12-09): not a skill, does not explain the wins gap

Explanation 1 above: Statcast and DRS see runs our outs-only measure cannot (arms, double plays,
holding runners). `advance.py`: a cross-fitted regressor predicts each ball's Statcast
`delta_run_exp` from the ball, batter speed, runners and outs, the park and what happened (out
by position, single, double, triple, error); R² 0.963, residual sd 0.071 runs. The residual
(extra bases, runners thrown out, double plays, sacrifice flies) is credited to the fielder who
handled the ball. `advance_eval.py` scores it; team actual fielding is now also measured in each
ball's actual run change, which includes all of that.

At the player level the residual is small and not a skill: player-season sd 1.7 runs,
year-to-year correlation −0.01 (300+ PA both seasons).

Team projections, 2017–2026 without 2020. Wins proxy = frontier error + 0.098 × (projection −
production), the forecast's measured pass-through; on the outs (OF) candidate it gives 9.651
against the real backtest's 9.631, so it is a little pessimistic.

| Team projection | sd runs | r, actual (outs) | r, actual (all runs) | Wins RMSE proxy (n/9) | Wins error on production / this |
| --- | --- | --- | --- | --- | --- |
| Production | 10.5 | 0.311 | 0.342 | 9.602 | |
| Outs (OF) | 10.1 | **0.343** | **0.379** | 9.651 (4/9) | −0.31 (0.15) / 0.12 (0.15) |
| Outs + beyond (OF) | 10.3 | 0.326 | 0.369 | 9.643 (3/9) | −0.24 (0.13) / 0.05 (0.14) |
| Outs + beyond (all) | 11.6 | 0.304 | 0.347 | 9.634 (4/9) | −0.15 (0.08) / −0.06 (0.07) |
| Half production, half outs + beyond | 10.4 | 0.328 | 0.368 | 9.610 (4/9) | −0.09 (0.15) / −0.12 (0.15) |
| Production + beyond | 11.0 | 0.274 | 0.324 | 9.590 (7/9) | −0.05 (0.17) / −0.15 (0.16) |

Explanation 1 is refuted. Even against actual fielding measured in full runs (arms and double
plays included), the outs-only play projection beats production (0.379 vs 0.342), and adding
runs beyond the out makes every projection worse on fielding. Production's extra wins
information is not about runs on balls in play that our outcome missed. What remains: a
team-level factor fielding stands in for (explanation 2), or something production's numbers
carry outside fielding altogether. The next test is whether production's projected fielding
predicts the error in runs scored or runs allowed.

## Cross-yardstick table (2026-12-09)

Hitter WAR accuracy can't judge the play measure: the fielding part of measured WAR is the mean
of Statcast and DRS, so production forecasts its own yardstick. `cross_yardstick.py` scores
each preseason projection (rate × the season's PA) against each measured fielding: Statcast,
DRS and play. Player-seasons 2017–2026 without 2020, non-catchers, 200+ PA, measured by all
three; correlations, season-centered. Diagonal cells (own source) are inflated; the
off-diagonal cells are the fair comparisons.

| Projection ↓ / measured → | Statcast | DRS | Play | All (2,662) |
| --- | --- | --- | --- | --- |
| Statcast | *0.556* | 0.326 | 0.301 | |
| DRS | **0.394** | *0.457* | **0.391** | |
| Play | 0.345 | **0.374** | *0.371* | |
| Production | 0.530 | 0.432 | 0.382 | |

| Projection ↓ / measured → | Statcast, OF | DRS, OF | Play, OF | Statcast, IF | DRS, IF | Play, IF |
| --- | --- | --- | --- | --- | --- | --- |
| Statcast | *0.644* | **0.439** | **0.404** | *0.488* | 0.247 | 0.247 |
| DRS | **0.494** | *0.444* | 0.395 | **0.325** | *0.466* | **0.392** |
| Play | 0.430 | 0.362 | *0.346* | 0.298 | **0.385** | *0.382* |

(Outfielders: at least half their chances that season in the outfield; 1,115 OF, 1,547 IF.)

- Statcast is the most self-flattering: 0.556 on itself, about 0.31 on the others. Its
  persistent quirks are concentrated in the infield (0.488 on itself, 0.247 on DRS and play).
- DRS is the best all-round projector on yardsticks it is not built from.
- In the outfield the play projection loses to Statcast and DRS on every other yardstick,
  including its own measure (Statcast predicts next season's play-measured outfield fielding
  0.404, play itself 0.346). The team-level outfield edge (0.379 vs 0.342) did not hold up
  player by player; with 270 team-seasons it was within noise.
- In the infield DRS and play agree with each other (0.39) and Statcast is the outlier.

Infield variants on the wins proxy (`advance_eval.py`; frontier 9.602): infield from half DRS,
half play 9.586 (6/9); infield from DRS 9.584 (6/9); infield thirds 9.596. Gains of 0.02 are
within run-to-run noise. Not taken to a backtest.

## Less noise: a reliability yardstick and hit distance (2026-12-09)

`reliability.py` is a fast noise check (seconds, no projection): split-half reliability (a
player-season's credit in odd vs even games, 40+ chances in each half, stepped up to a full
season) and same-season validity against Statcast and DRS, by infield and outfield. A fix that
lowers noise should raise reliability without losing validity.

`plays_v4.py` adds Statcast's projected distance (`hit_distance_sc`) to the model with the
ballpark: v4 for air balls only; v5 (`all`) for ground balls too, where it is the first bounce
(it follows launch angle, 99th percentile 142 feet, and within exit-velocity and launch-angle
bins hits and outs differ by only a few feet).

| | v2 | v4, air-ball distance | v5, all balls |
| --- | --- | --- | --- |
| Log loss | 0.528 | **0.487** | 0.494 |
| Infield reliability (full season) | 0.406 | **0.420** | 0.417 |
| Infield vs Statcast / DRS | 0.490 / 0.731 | **0.502 / 0.744** | 0.499 / 0.741 |
| Outfield reliability (full season) | 0.404 | 0.481 | **0.486** |
| Outfield vs Statcast / DRS | 0.657 / 0.788 | 0.704 / 0.811 | **0.704 / 0.813** |

Distance on fly balls is the largest gain on the play model yet: a fifth more signal per season in
the outfield with validity up, so the old model was charging outfielders for mis-estimated
difficulty. The ground-ball first bounce adds nothing beyond launch angle and exit velocity; v4
is the version to use.

Cross-yardstick with v4 (`cross_yardstick.py fielding_plays_v4.parquet`), outfielders:

| Projection ↓ / measured → | Statcast | DRS | Play (v4) |
| --- | --- | --- | --- |
| Statcast | *0.643* | **0.439** | **0.447** |
| DRS | **0.494** | *0.444* | 0.419 |
| Play, v2 → v4 | 0.430 → 0.455 | 0.362 → 0.376 | *0.346 → 0.389* |

The play projection improves on every yardstick but still trails Statcast in the outfield: with
distance and hang time it is converging on what Statcast's catch probability already uses, minus
the fielder's starting position. In the infield v4 is unchanged (vs DRS 0.393, vs Statcast
0.295).

## Projecting per chance instead of per PA (2026-12-09): no gain

`chances.py` (v4 plays): each player's credit per chance at each position over the three seasons
before (3:2:1), shrunk by k chances of zero, k per position from its split-half reliability
(k = n(1 − r)/r for a half season of n chances: 1B 910, 2B 563, 3B 583, SS 612, LF 371,
CF 321, RF 256), not tuned on outcomes. Projected runs = Σ rate × his chances per PA there ×
PA. Pooled: one rate per chance across his positions, k their chance-weighted mean.

Correlation of preseason projection with measured fielding next season (player-seasons
2017–2026 without 2020, non-catchers, 200+ PA; outfielders / infielders by chance share):

| Projection | All: DRS | All: play | OF: Statcast | OF: DRS | IF: DRS | IF: play |
| --- | --- | --- | --- | --- | --- | --- |
| Play per PA (current) | **0.383** | **0.394** | **0.455** | **0.376** | **0.393** | **0.396** |
| Per chance, by position | 0.366 | 0.372 | 0.448 | 0.363 | 0.370 | 0.370 |
| Per chance, by position, k/2 | 0.369 | 0.378 | 0.445 | 0.360 | 0.378 | 0.380 |
| Per chance, by position, 2k | 0.359 | 0.363 | 0.446 | 0.361 | 0.361 | 0.358 |
| Per chance, pooled | 0.378 | 0.389 | 0.454 | 0.370 | 0.385 | 0.393 |

Team runs saved (r) and wins proxy (frontier 9.602): thirds with play per PA 0.332, 9.607;
pooled per chance 0.330, 9.622; by position 0.322, 9.633.

Per position loses: a rate split by position cannot borrow a player's skill at short for his
games at second. Pooled per chance ties per PA. Plate appearances already track chances closely
enough, and per-PA keeps the information that players who get more chances per PA (the
middle of the field) are placed there because they field well. Closed.

## First base and receiving (2026-12-09)

`cross_yardstick.py fielding_plays_v4.parquet`, first basemen (80%+ of chances at first; 359
player-seasons): every measure is weakest here. Measured spread is the smallest (sd 4.8 Statcast,
4.5 DRS, 3.6 play runs) and the measures agree least (same season Statcast~DRS 0.41, play~DRS
0.66, play~Statcast 0.45). Projections against next season:

| Projection ↓ / measured → | Statcast | DRS | Play |
| --- | --- | --- | --- |
| Statcast | *0.450* | 0.110 | 0.145 |
| DRS | **0.298** | *0.309* | **0.206** |
| Play | 0.239 | **0.257** | *0.184* |

Statcast is most self-flattering at first (0.45 on itself, 0.11–0.15 on the others); DRS is the
best projector on others' yardsticks; the play measure is noisy at first (split-half 0.10).

The play model never credits receiving: a scooped throw is an out for the thrower, a throwing
error a hit charged among the fielders it expected to make the play. `receiving.py` measures it:
ground balls fielded by the pitcher, second, third or short that became an out or a throwing or
missed-catch error (311,705 throws; 1.34% errors, 12.7 per team a season), expected rate by
season, position and exit velocity, 0.70 runs per error, credited to the first baseman on the
field.

- Size: sd 2.4 runs per first baseman-season (300+ throws), range −8 to +7.
- Skill: split-half 0.13 (full season 0.23), year-to-year 0.16. True-skill sd about
  √0.23 × 2.4 ≈ 1.1 runs a season; a projection shrinks that to about half a run.
- Not in DRS (same season 0.09; 0.04 given the play measure), little in Statcast (0.18). Adding
  it to the play measure moves first basemen away from DRS (0.66 → 0.59).

Receiving is a real but small skill that no measure here carries; at about half a projected run
per team it cannot move the forecast. Not added.

## Receiving: split each throw between thrower and first baseman (2026-12-09): adopted in the measure

Judged on the measure alone, not the forecast. `receiving_split.py`: on each ground-ball throw
from second, third or short (278,738), e = expected − actual throwing or missed-catch error
(expected by season, position and exit velocity). The play measure already gives e to the
fielders who handled the ball; a share alpha moves from the thrower to the first baseman on the
field, so team totals are unchanged. alpha from the true (split-half) variance of e per throw
in each role: receivers 1.0e-5 (split-half r 0.15), throwers 2.0e-5 (0.19), alpha 0.34.
Written as `fielding_plays_v4r.parquet` (v4 plus adjustment rows; `adj` in outs, read by
`reliability.py`, `cross_yardstick.py` and `player_inputs.play_fielding_rates`).

`reliability.py`, full-season reliability and same-season validity (Statcast / DRS):

| | v4 | v4 + receiving split |
| --- | --- | --- |
| 1B reliability | 0.218 | **0.251** |
| 1B vs Statcast / DRS | 0.530 / 0.687 | **0.567** / 0.677 |
| 2B reliability | 0.416 | 0.420 |
| 3B reliability | 0.399 | 0.395 |
| SS reliability | 0.483 | 0.483 |
| SS vs Statcast / DRS | 0.443 / 0.713 | 0.422 / 0.701 |
| 3B vs Statcast / DRS | 0.631 / 0.742 | 0.618 / 0.735 |

Cross-yardstick, first basemen (projection → measured next season): the play projection on its
own measure 0.184 → 0.226, on Statcast 0.239 → 0.262, on DRS 0.257 → 0.249; DRS's projection of
the play measure 0.206 → 0.240. The rest of the infield is unchanged.

First basemen gain a sixth more signal, and their measure becomes more predictable by every
projection. Throwers' reliability does not move (their share of e is small next to their range
credit), and their agreement with Statcast and DRS falls slightly, as expected: both charge the
thrower with the whole throwing error, as official scoring does. Adopted in the homebrew
measure: v4r is the version to use.

## Statcast's delta_run_exp misprices baserunners; RE24 instead (2026-12-09)

From a runner on first and nobody out, Statcast's `delta_run_exp` values a ground-ball double
play at −0.33 runs and a force out at −0.31, and a single at +0.44. `re24.py` computes run
values from base-out run expectancy on the play-by-play (RE table per season; 2025 matches the
standard table: 0.50 / 0.86 / 1.10 … with nobody out): double play −0.78, force out −0.33,
single +0.65. Written to `re24_pa.parquet` by game and at-bat. Two earlier results used
`delta_run_exp` for baserunner value and should be read with that in mind: run values instead of
outs (v3, class means) and runs beyond the out (`advance.py`, "not a skill").

## Double plays: starter and pivot (2026-12-09): adopted in the measure

The outs credit counts only the first out of a double play. `dp_pivot.py`: 66,211 ground-ball
chances with a runner on first and fewer than two outs that became an out (50% double plays).
A cross-fitted classifier gives each its double-play chance (exit velocity, launch angle,
spray, batter side, batter sprint speed, fielder, outs, runners, alignment, season; log loss
0.536 against 0.693 for the base rate). e = double play − expected, worth the season's RE24 gap
between a double play and another out from that state (mean 0.54 runs). Split between the
starter and the pivot (second baseman when third or short starts it, shortstop when first or
second does) by each role's true split-half variance: starter 5.0e-4 (r 0.18), pivot 5.2e-4
(r 0.23), so half each. Double-play runs per starter-season: sd 2.4. Written as
`fielding_plays_v4rd.parquet` (v4r plus adjustment rows).

| | v4r | v4r + double plays |
| --- | --- | --- |
| Infield reliability | 0.422 | **0.448** |
| Infield vs Statcast / DRS | 0.490 / 0.737 | **0.511** / 0.734 |
| 2B reliability | 0.420 | **0.441** |
| 2B vs Statcast / DRS | 0.499 / 0.762 | **0.518** / 0.745 |
| 3B reliability | 0.395 | **0.413** |
| 3B vs Statcast / DRS | 0.618 / 0.735 | **0.634** / 0.740 |
| SS reliability | 0.483 | **0.515** |
| SS vs Statcast / DRS | 0.422 / 0.701 | **0.448** / 0.707 |

Every infield position gains reliability with validity kept or up: double plays are a real,
shared skill of starter and pivot that the outs credit missed. Adopted: v4rd is the version to
use.

## Joint estimation of fielders (2026-12-09): more reliable, less valid; not adopted

Two joint fits, each on each season's odd and even games separately, scored by `reliability.py`
on the outs credit alone (no receiving or double plays), against v4's rule-based credit.

1. `joint.py`: ridge regression of each ball's team surprise (out − P(out)) on its fielders'
   shares, a per-chance skill per player-season, penalty λ chances (100, 400, 1,600).
2. `joint_mnl.py`: a multinomial on who starts the out, each fielder's skill shifting his class
   against his neighbours' (log-odds, prior sd τ = 0.075, 0.15, 0.3); credit = outs he adds
   over an average fielder with average teammates.

| | v4 (rule) | Ridge, λ 400 | Multinomial, τ 0.15 |
| --- | --- | --- | --- |
| Infield reliability | 0.420 | 0.457 | **0.556** |
| Infield vs Statcast / DRS | **0.502 / 0.744** | 0.476 / 0.696 | 0.459 / 0.677 |
| Outfield reliability | 0.481 | 0.489 | **0.668** |
| Outfield vs Statcast / DRS | **0.704 / 0.811** | 0.674 / 0.776 | 0.662 / 0.704 |
| 1B reliability | 0.218 | 0.197 | **0.551** |
| All vs Statcast / DRS | **0.569 / 0.761** | 0.517 / 0.701 | 0.469 / 0.641 |

Other settings move along the same line (more shrinkage: slightly more reliable, slightly less
valid). Both raise reliability and lower agreement with both outside measures at every
position, so the extra reliability is persistent structure that is not run value:

- The ridge fits only whether the team made an out, so it drops who made it; each ball's team
  surprise also carries what every teammate shares and keeps all season (pitchers' contact,
  team positioning).
- The multinomial rewards a fielder's share of the catchable balls. Who takes the ball between
  centre and the corners, or short and third, is persistent (priority, positioning) but an out
  taken from a teammate who would have made it is worth nothing. That is what the
  teammates'-outs-free rule removed, and the multinomial puts it back.

Reliability alone can be gamed; validity has to move with it. The rule-based credit stays.

## Outfield arms valued by RE24 (2026-12-09): adopted in the measure, half weight

Redo of runs beyond the out with RE24 in place of `delta_run_exp`, outfielders only (infield
double plays have their own credit). `of_arms.py`: 612,545 balls fielded by an outfielder; a
cross-fitted regressor predicts each ball's RE24 from the ball (with hit distance), batter
speed, runners, outs, park and outcome class (out by 7, 8 or 9, single, double, triple, error);
R² 0.908, residual sd 0.21 runs with runners on, 0.09 with the bases empty. The residual
(runners held, thrown out, advancing on the throw or tag-up) goes to the outfielder who handled
the ball.

Valued by `delta_run_exp` this was "not a skill" (year to year −0.01). Valued by RE24 it is a
noisy skill:

| Outfield arm credit, player-seasons | |
| --- | --- |
| Split-half reliability, full season | 0.274 |
| Year to year r (150+ balls both seasons) | 0.109 |
| Same-season r with Statcast arm runs | 0.600 |
| Same-season r with DRS's outfield-arm part | 0.670 |
| sd (ours / Statcast's) | 3.8 / 2.4 runs |

**Yardstick fix.** Baseball-Reference's DRS total (`runs_field`) leaves out its double-play
(`runs_infield`) and outfield-arm (`runs_outfield`) parts, which Statcast's total includes:
adding them raises DRS's agreement with Statcast from 0.540 to 0.594 (players not mainly at 2B, 3B or SS) and 0.543 to
0.568 (infielders). `reliability.py`'s DRS is now the total plus both parts. Under the old
yardstick arms looked like a loss against DRS (0.811 → 0.684) because it could not see them.
Production's fielding (`player_inputs.py`, `player_team_seasons.sql`) uses the same total, so
its DRS half also has no arms or double plays; not changed here.

Arm weight: our arm credit is noisier than either system's (their slopes on it 0.38 and 0.53).
Outfielders, 200+ chances, range credit + w × arm credit, same-season correlation:

| w | vs Statcast total | vs DRS + parts | vs their sum |
| --- | --- | --- | --- |
| 0 | 0.698 | 0.763 | 0.786 |
| 0.25 | 0.733 | 0.800 | 0.824 |
| **0.5** | **0.742** | **0.810** | **0.835** |
| 0.75 | 0.735 | 0.801 | 0.826 |
| 1 | 0.717 | 0.782 | 0.806 |

Noise yardstick, fixed DRS (v4rda = v4rd + half-weight arms, `fielding_plays_v4rda.parquet`):

| | v4r | v4rd | v4rda | v4rd + full-weight arms |
| --- | --- | --- | --- | --- |
| Outfield reliability | 0.481 | 0.481 | **0.487** | 0.455 |
| Outfield vs Statcast / DRS | 0.704 / 0.768 | 0.704 / 0.768 | **0.746 / 0.814** | 0.719 / 0.784 |
| Infield reliability | 0.422 | **0.448** | **0.448** | |
| Infield vs Statcast / DRS | 0.490 / 0.730 | **0.511 / 0.751** | **0.511 / 0.751** | |
| SS vs Statcast / DRS | 0.422 / 0.692 | **0.448 / 0.725** | | |
| All vs Statcast / DRS | 0.563 / 0.733 | 0.571 / 0.743 | **0.597 / 0.766** | 0.601 / 0.764 |

With the fixed yardstick double plays also gain against DRS (infield 0.730 → 0.751), which the
old one hid. The weight was picked on these yardsticks, one parameter, and agrees with the
slopes and with the reliability peak. v4rda is the measure.

## How v4rda performs beyond the noise yardstick (2026-12-09)

From v4 on, every version had been judged only on `reliability.py` (split-half plus same-season
agreement). Three further checks on v4rda.

**1. Projection against next season.** `cross_yardstick.py` now scores several plays files side
by side, measures DRS with its double-play and arm parts, and adds a DRS projection with those
parts ("DRS full") and production built on it. Player-seasons 2017–2026 without 2020,
non-catchers, 200+ PA; correlation of the preseason projection with the season's measured
fielding, season-centered. Diagonal cells (own source) are inflated.

| Projection ↓ / measured → | Statcast | DRS + parts | Play v4rda |
| --- | --- | --- | --- |
| Statcast | *0.556* | 0.350 | 0.329 |
| DRS (production's, no parts) | 0.394 | 0.455 | 0.415 |
| DRS + parts | **0.421** | *0.477* | **0.433** |
| Play v2 | 0.345 | 0.365 | *0.380* |
| Play v4 | 0.349 | 0.379 | *0.394* |
| Play v4rda | 0.369 | **0.398** | *0.411* |
| Production (½ Statcast, ½ DRS) | 0.530 | 0.444 | 0.411 |
| Production with DRS + parts | 0.534 | 0.453 | 0.417 |
| Thirds (Statcast, DRS + parts, play v4rda) | 0.504 | 0.457 | 0.437 |

- Each step from v2 to v4rda also projects better, against every yardstick and in both the
  infield and outfield: the gains are not only within the season.
- The play projection still trails DRS + parts against Statcast (0.369 vs 0.421), and DRS +
  parts predicts next season's *play* measure better than play's own history does (0.433 vs
  0.411). Restricting to 2019–2026, where every source has three seasons of history, changes
  nothing (0.410 vs 0.423), so the play file starting in 2016 is not the reason.
- Production with DRS + parts beats production on every yardstick and split (all: 0.534 /
  0.453, against 0.530 / 0.444). The production fix has support; not changed here.
- Adding play to the blend (thirds) does not beat production with DRS + parts against the mean
  of Statcast and DRS (0.529 vs 0.541).

**2. Pieces against their counterparts** (`components.py`; same season, non-catchers, 150+
chances; ours in runs, arms at half weight):

| Piece | n | r with Statcast part | r with DRS part | Statcast vs DRS |
| --- | --- | --- | --- | --- |
| Outs credit vs range | 2,913 | 0.597 | 0.757 (total) | 0.635 |
| Receiving (first basemen) | 774 | 0.402 | | |
| Double plays | 1,898 | 0.483 | 0.613 | 0.566 |
| Arms | 1,612 | 0.592 | 0.652 | 0.725 |

Every piece agrees with the outside systems about as well as they agree with each other; outs
credit and double plays sit closer to DRS than Statcast does.

**3. Year-to-year stability** (season rate per PA against the next season's, 200+ PA both,
same infield/outfield group, without 2020):

| | n | Statcast | DRS + parts | Play v4rda | DRS → next play | Statcast → next play |
| --- | --- | --- | --- | --- | --- | --- |
| All | 1,805 | **0.534** | 0.434 | 0.361 | 0.368 | 0.295 |
| Infield | 1,057 | 0.444 | **0.457** | 0.356 | 0.381 | 0.208 |
| Outfield | 748 | **0.647** | 0.404 | 0.374 | 0.360 | 0.451 |

The play measure is the least stable from season to season, although its split-half
reliability within a season is about 0.45–0.49. In the outfield, last season's Statcast
predicts next season's play measure better than play does itself (0.451 vs 0.374); in the
infield, DRS does (0.381 vs 0.356). So the other systems hold more of the persistent part of
what the play measure sees. A plausible mechanism: something persistent within a season but not
across seasons is in the play measure, such as team positioning or the staff's contact, which
the ball model does not see (it has no fielder starting positions). Test: compare the year-to-
year drop for players who change teams with those who stay.

## Alignment labels: what they add (2026-12-09)

No public per-play data gives where fielders stood: the MLB live feed (`feed/live`) has the
fielders by position (which Statcast's `fielder_2`–`fielder_9` already give), putout and assist
credits, and where the ball was fielded, but no starting positions or shift flags. The coarse
Statcast labels (`if_fielding_alignment`: Standard 65%, Infield shade 25%, Strategic 10% of 2025
balls in play; `of_fielding_alignment`: Standard 96%, Strategic 4%) have been ball-model
features since v2. To measure what they add, `plays_v4.py noalign` refits v4 without them
(`fielding_plays_v4_noalign.parquet`); `stability.py` is the year-to-year check.

| | v4 without labels | v4 |
| --- | --- | --- |
| Ball-model log loss | 0.507 | **0.487** |
| Infield reliability | 0.386 | **0.420** |
| Infield vs Statcast / DRS (same season) | 0.498 / 0.725 | **0.502 / 0.737** |
| Infield year to year | 0.339 | **0.362** |
| Infield projection vs Statcast / DRS next season | 0.288 / 0.381 | **0.295 / 0.391** |
| Outfield reliability | 0.480 | 0.481 |
| Outfield year to year | 0.341 | 0.347 |
| Outfield projection vs Statcast / DRS next season | 0.456 / 0.375 | 0.455 / 0.375 |

The labels help the infield modestly (most at second and short, where shades and shifts move
fielders) and do nothing in the outfield, where nearly every ball is "Standard". They were
already in, so nothing changes. They do not close the stability gap: the infield play measure
is 0.36 year to year against DRS's 0.46.

## Status: on ice (2026-12-09)

Paused. Without fielder starting positions (none public per play), positioning is an omitted
variable the ball model cannot separate from range: credit for a well-positioned fielder, or
a team's positioning, lands on the player. The coarse alignment labels recover only a little,
and the measure stays the least stable year to year (0.36 against Statcast 0.53, DRS 0.43). The
measure as it stands is v4rda. Open, outside this work: production's DRS half lacks DRS's
double-play and arm parts (adding them beat production on every yardstick in
`cross_yardstick.py`); the candidate `ml_il_sim_depth_play` is registered on this branch only.
