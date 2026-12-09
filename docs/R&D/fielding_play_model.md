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
