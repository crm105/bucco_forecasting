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

## Defensive Runs Saved as a second measure (2026-12-01, retested 2026-12-08)

Sports Info Solutions' Defensive Runs Saved (Baseball-Reference's WAR table, `bucco extract
bref`, `stg_bref__fielding`) is charted from video rather than tracked, so its errors are partly
independent of Statcast's. The full study (player level, against teams' runs saved on balls in
play) is on the tag `archive/drs-fielding`; it was adopted there on `ml_il_sim` (wins RMSE 9.36 →
9.30, better in 11 of 14 seasons) but never merged.

Ported onto the frontier as the candidate `ml_il_sim_depth_drs`: DRS projected like our Statcast
fielding (3:2:1, centered on the league each season, 1,500 PA of average added in;
`player_inputs.drs_fielding_rates`), and half of each non-catcher's fielding projection taken
from it (`player_value.apply_drs_blend`). Catchers keep Statcast's, which has framing.

Wins, 2012–2026 without 2020 (420 team-seasons):

| | RMSE | MAE | 80% cover |
| --- | --- | --- | --- |
| `ml_il_sim_depth` (production) | 9.369 | 7.48 | 0.79 |
| **`ml_il_sim_depth_drs`** | **9.308** | **7.43** | 0.80 |

Better in 12 of 14 seasons (worse in 2015 by 0.15 and 2024 by 0.04); t −2.7 on the seasons'
RMSE differences. The earlier result replicates on the current frontier.

Adopted 2026-12-08 into the frontier, `ml_il_sim_depth`. Actual WAR in `bucco evaluate`
(`marts.player_team_seasons`) now measures fielding the same way from 2016: the mean of Statcast
fielding run value and centered DRS for non-catchers, Statcast alone for catchers. This changes
the player-level scores; wins are unaffected.

## DRS with its double-play and arm parts (2026-12-09): adopted

Baseball-Reference's DRS total (`runs_field`, our `drs_runs`) leaves out its double-play
(`runs_infield`) and outfield-arm (`runs_outfield`) parts, which Statcast's fielding run value
includes (found in docs/R&D/fielding_play_model.md: adding them raises DRS's same-season
agreement with Statcast from 0.54 to 0.59 outside the middle infield and 0.54 to 0.57 there).
Both production halves therefore measured different things.

- Measured fielding (`player_team_seasons`, the actual side of the evaluation) now uses DRS with
  both parts. This changes the evaluation yardstick, not the forecast.
- Projection: candidate `ml_il_sim_depth_drs_parts` (`drs_fielding_rates(parts=True)`, same
  1,500 PA ballast).

| | Frontier | DRS with parts |
| --- | --- | --- |
| Wins RMSE, 2012–2026 without 2020 | 9.308 | 9.311 |
| Hitter production error (WAR) | 0.64 | 0.64 |
| Hitter playing time (PA) | 81.06 | 81.14 |
| Team WAR total | 8.65 | 8.65 |
| Fielding projection vs measured fielding, r (2017–2026, non-catchers, 200+ PA) | 0.530 | **0.536** |
| Fielding projection error (runs) | 5.07 | **5.05** |

Forecasts move little (sd 0.2 wins per team); season wins differences go both ways. The
fielding projection gains on its own target in 7 of 9 seasons. A tie elsewhere; adopted for
consistency (both halves now cover the same plays) and the fielding gain, at no cost:
`drs_fielding_rates` takes the parts by default (parts=False for the total alone), and the
candidate's backtest results became the frontier's. By season (wins RMSE, candidate minus
frontier): 2012 −0.01, 2013 +0.02, 2014 +0.06, 2015 −0.06, 2016 0.00, 2017 +0.06, 2018 +0.02,
2019 −0.04, 2021 0.00, 2022 +0.03, 2023 0.00, 2024 +0.02, 2025 0.00, 2026 −0.02.
