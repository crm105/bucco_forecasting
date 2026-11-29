# Organization depth in the forecast (2026-11-29)

## The gap

Players who were not on a team's Opening Day 40-man account for about 1.9 WAR per team-season
(2012-2026), with a spread across teams of about 2.5, and our forecasts gave all of it to
replacement level. Against Steamer, which projects nearly everyone, that is the largest
measured difference: in `bucco evaluate` from 2022, team WAR error from players a model does not
project is 2.38 for ours and 0.69 for Steamer's, although our batting and pitching rates and
team WAR by side are each better.

By where the player was on Opening Day (WAR per team-season; spread across teams):

| | Batting | Pitching | PA / IP a team |
| --- | --- | --- | --- |
| Own 40-man | 18.0 | 13.4 | 5,383 / 1,226 |
| Own minor-league depth | 0.38 (1.2) | 0.35 (1.0) | 212 / 71 |
| Another organization | 0.43 (1.1) | 0.44 (0.9) | 342 / 111 |
| No organization | 0.13 (0.7) | 0.17 (0.8) | 80 / 33 |

Only the team's own minor-league depth can be projected on Opening Day.

## What we did

- `bucco fit-ml --targets hitters pitchers --roster mlb_org`: the hitter PA and pitcher innings
  models refitted on the 40-man plus each organization's minor-league depth (Opening Day 40-man
  status as an input), saved apart from the frontier's (`ml_hitters_org.parquet`,
  `ml_pitchers_org.parquet`). Holdout on that population: hitter PA 81.2 (pipeline 193.1),
  innings 21.4 (28.2). The offense and pitcher-rate models do not depend on the roster.
- `load_marcel_data(org_depth=True)`: the depth players join their organization's team with
  those PA and innings, marked `depth`; the 40-man rows are unchanged.
- Reconciliation in tiers (`reconcile._tiers`): the 40-man is allocated as before, and depth
  players only fill the room it leaves at each position (hitters) or pool (pitchers), so a
  prospect never takes a regular's time. The earlier organization-depth test for pitchers
  (docs/R&D/ml_playing_time.md) gave every minor leaguer about 2 innings through the staff
  optimizer and lost (9.50 to 9.53).

## Results

`marcel_ml_il_sim` (reconciled, injury draws) with and without organization depth:

| | Without | With |
| --- | --- | --- |
| Record RMSE 2012-26 | 9.410 | **9.382** (7 of 14 better, t -0.5) |
| 2021-26 / 2022-26 | 10.060 / 9.625 | **9.999 / 9.535** (Steamer 9.388) |
| Team WAR error from unprojected players | 2.36 | **1.31** |
| Hitter PA (bias) / pitcher IP (bias) | 80.0 (-6.4) / 20.43 (-1.7) | **79.2** (-3.5) / **20.09** (-0.8) |
| Hitter PA in WAR | **0.22** | 0.24 |
| Rate error, hitters (WAR/600) / pitchers (WAR/180) | **1.82 / 1.63** | 1.86 / 1.66 |
| Team WAR batting / pitching / total | 6.42 / 4.70 / **9.04** | **6.39** / 4.74 / 9.07 |

The rate errors are scored on projected players who played enough, which now includes the
prospects, whose minor-league-based rates are noisier; it is not the same set of players.
