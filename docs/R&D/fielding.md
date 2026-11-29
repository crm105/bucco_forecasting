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

## Learned fielding (2026-11-28)

`bucco.models.ml.fielding` (`bucco fit-ml --targets fielding`) predicts next season's fielding
runs per 600 PA for the same hitters as the weighted average, as the mean of two corrections to
it, each fitted walk-forward on earlier seasons only (PA-weighted, hitters with 100+ PA):

* trees (`core.walk_forward`, tuned per season) on the gap to the weighted average, from 15
  inputs: the weighted average, borrowed Steamer/ZiPS fielding, Marcel's positional
  adjustment, age, sprint speed the last two seasons, last season's share of outs at C, SS, CF
  and 1B, PA the last two seasons, fielding runs per 600 in each of the three seasons;
* a ridge line on the season's fielding: the weighted average and its negative part, age
  (centered at 28, plus a hinge past 30), last season's sprint speed, the share of outs at SS,
  CF, C and 1B, and the borrowed fielding.

Statcast fielding starts in 2016, so predictions start in 2021 (2017–2019 to fit and tune on);
earlier seasons keep the weighted average. `marcel_projections(ml_fielding=True)` uses them.

**What it corrects.** The weighted average has no aging and the same shrinkage for everyone.
Its error by age, 2021–2026 (actual minus projected, runs per 600): +1.06 at 25 and under,
+0.11 at 26–29, −0.40 at 30–33, −1.04 over 33. It also gave too little to fast runners (+2.0
at 29+ ft/s), shortstops (+1.3) and the worst projected fielders (+1.2).

**Player level** (fielding runs per 600 PA, hitters with 300+ PA, PA-weighted; this run's
baseline is 6.42 rather than the 6.51 above, on refreshed data):

| | All (1,577) | Catchers (172) | Others (1,405) | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Projecting zero | 7.65 | 11.6 | 7.10 | | | | | | |
| Weighted average | 6.42 | 9.86 | 5.94 | **6.25** | 6.87 | 6.59 | 6.18 | 6.20 | 6.41 |
| **Learned** | **6.32** | **9.71** | **5.84** | 6.35 | **6.74** | **6.46** | **6.07** | **5.99** | **6.28** |

Error by age after: +0.43, +0.21, +0.36, +0.19. Better in 5 of 6 seasons; the miss is 2021,
fitted on three seasons. Trees alone 6.37, the ridge line alone 6.34.

Tried and worse than the weighted average: ridge lines on each part of fielding run value
(range, arm, double plays, receiving, framing, throwing, blocking) weighted 3:2:1 and shrunk at
two ballasts, with or without age and speed (6.45–6.50): the parts' separate shrinkage
overfits six seasons. Trees on all 63 inputs (every part, every position share, three seasons)
gave 6.39.

**Forecast** (`marcel_ml_il_sim` with `ml_fielding`, hitter PA and offense models unchanged;
`bucco evaluate` from 2016):

| | WAR per 600 | Production | PA | PA in WAR | Team batting WAR | Team WAR | Record RMSE (2012–2026) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Weighted average | 1.82 | 0.65 | 81.48 | 0.23 | 6.40 | 9.04 | 9.386 |
| Learned | 1.81 | 0.65 | 81.45 | 0.23 | 6.39 | 9.04 | 9.384 |

Record 2021–2026 (the seasons it changes): 10.048 → 10.045, better in 4 of 6 (t −0.2). The
changes are small: in 2027 at most about ±3 runs per 600 PA for a regular (±0.3 WAR), young and
fast players up (Justin Crawford +3.4, Pete Crow-Armstrong +3.1, Konnor Griffin +3.0), slow or
older ones down (Nick Fortes −3.0, Alejandro Kirk −3.0, Mike Yastrzemski −2.5).

2027 team forecast (hitter models not yet refitted): 0.29 wins per team on average, most TOR
−0.8, ATH +0.7, WSH +0.6, ATL and LAD −0.6/−0.5; Pirates 81.8 → 82.1.

**Adopted** (2026-11-28): `ml_fielding` in `STAFF_SETTINGS`, so every learned model uses it, with
the hitter PA and offense and injured-list models refitted on it (their inputs include Marcel's
Def per 600; hitter PA RMSE 144.45). `marcel_ml_il_sim` also takes the learned positions
(docs/R&D/positions.md); together, record RMSE 9.396 against 9.386 before, within noise.
