# Fielding from Statcast: measured and projected (2026-11-27)

## Data

`bucco extract savant` saves Baseball Savant's fielding run value for every fielder from 2016:
runs saved, total and by part (range, arm, double plays, receiving at first; framing, throwing
and blocking for catchers), and outs on the field at each position (`stg_savant__fielding`).
Savant counts framing in fielding run value only from 2018, so 2016–2017 framing comes from its
older catcher-framing leaderboard (`framing_source`). The parts add up to the total in every
season; league totals are near zero (fielding is measured against average).

## Measured fielding in actual WAR

From 2016 a batter's actual WAR (`marts.player_team_seasons`, the target of `bucco evaluate`)
includes his fielding runs over runs per win. Team fielding spreads about 2.5–2.8 WAR a season
and correlates about 0.3 with team offense. Before 2016 actual WAR stays offense plus positional
adjustment.

## Our own fielding projection

Each batter's fielding runs per PA over the three seasons before, weighted 3:2:1 (last season
first), with 1,000 PA of average (zero) fielding added in (`statcast_fielding_rates`;
weights and ballast chosen on 2017–2019 from a small grid; a separate ballast for catchers was
not better). It replaces the fielding part of the borrowed Steamer/ZiPS Def wherever a batter
has Statcast fielding (`marcel.apply_fielding_rates`, targets from 2017); rookies and players
without any keep the borrowed projection.

Fielding runs per 600 PA, hitters with 300+ actual PA, 2021–2026 (1,596 player-seasons):

| | RMSE | Catchers (180) | Others (1,416) |
| --- | --- | --- | --- |
| Projecting zero | 7.69 | | |
| Borrowed (mean of Steamer's and ZiPS's projected Def) | 7.01 | 10.81 | 6.45 |
| **Ours** | **6.51** | **9.68** | **6.06** |
| Half each | 6.53 | 9.86 | 6.05 |

Ours is better in all six seasons. Through the forecast (`marcel_ml_hitter_pa`, scored
2016–2026 against WAR with measured fielding):

| | WAR per 600 | Production | Team batting WAR | Team WAR | Record RMSE |
| --- | --- | --- | --- | --- | --- |
| Borrowed fielding | 1.844 | 0.655 | 6.35 | 9.04 | 9.56 |
| **Ours** | **1.824** | **0.649** | **6.25** | **8.91** | **9.46** |

Record better in 7 of 10 seasons (t −1.9). Adopted for the learned models (`STAFF_SETTINGS`,
`statcast_fielding`): registered backtests `marcel_ml_hitter_pa` 9.45 → 9.38 (2012–2026),
`marcel_ml_pitchers` 9.40 → 9.38 (2009–2026). `marcel_staff_optimized` keeps the borrowed Def as
the reference.

## Calibration check (2026-12-01)

Prompted by [war_components.md](war_components.md), where team fielding WAR earned 0.71 ± 0.40
wins per WAR against 1.22 for team WAR as a whole: is the fielding projection too spread out?
Actual fielding runs per 600 PA regressed on `ml_il_sim`'s projected (`batter_projections`),
hitters with 300+ actual PA, weighted by PA (no Savant row counts as 0, a DH). A slope of 1 is
calibrated; below 1 the projection overstates the differences between players.

| Source | Player-seasons | Slope | RMSE | Projecting zero |
| --- | --- | --- | --- | --- |
| Ours (Statcast), others, 2017–2026 | 2,074 | 0.90 ± 0.03 | 6.01 | 7.22 |
| Ours (Statcast), catchers | 253 | 0.91 ± 0.09 | 10.43 | 12.39 |
| Borrowed (Steamer/ZiPS), others, 2016 | 231 | 0.66 ± 0.08 | 7.22 | 7.89 |

- **Ours is close to calibrated.** The slope holds across amount of history (0.87–0.93 for
  non-catchers). Range (0.91), framing (0.86), throwing (0.82) and blocking (1.02) are near 1.
  Arm (0.65), double plays (0.39) and 1B receiving (0.44) are too spread out but small (projected sd
  1.0, 0.6 and 0.4 runs per 600).
- **Fixes gain nothing.** Walk-forward on 2019–2026 targets: one scale factor fitted on earlier
  seasons (0.89–0.93) gives RMSE 6.497 against 6.510; a separate ballast for each part (chosen
  1,000–5,000 PA, most for double plays) 6.517. Each is better in 4 of 7 seasons.
- **The borrowed fielding is too spread out**: 0.66 in 2016, the one season it can be checked
  (Statcast starts then; from 2017 it covers only a handful of hitters with 300+ PA). Scaling it by
  0.6 would cut its RMSE from 7.39 to 7.03 on all borrowed non-catchers (2016, plus 5 hitters from
  2017 on). It is the whole fielding input for 2012–2016 targets, so it plausibly accounts for
  much of the team-level discount. It touches only the backtest: forecasts from 2017 on use our
  projection for almost every regular.
- **Fielding is mostly unpredictable, not mis-scaled.** Ours explains about 31% of non-catchers'
  next-season variance (RMSE 6.01 against 7.22 for zero). More accuracy would have to come from
  less noise in the inputs (a second measure such as DRS, or more seasons), not from rescaling.
