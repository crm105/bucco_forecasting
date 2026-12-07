# International signings: the first season from the contract (2026-12-07)

## Problem

A player arriving from NPB, KBO or Cuba has no MLB or minor-league history, so every history
input to the learned models is blank. The tree models send all such rows to one leaf, so
Yamamoto and a depth signing get the same projection:

- **Rate:** the average of players with blank histories.
- **Playing time:** depth level, because the playing-time models are trained on everyone,
  fringe roster players included.

Players whose first season was on a major-league deal were projected far short of what they
played: pitchers got about 38 innings and threw about 85; hitters got about 198 PA and had about
332.

The Steamer comparison ([steamer_comparison.md](steamer_comparison.md)) points to the same group.
Across all players, about half of the gap between Steamer and us turns out right (about 0.4 for
hitters and 0.6 for pitchers), about the same in every group. That is what averaging two
forecasts gives. For players that look like international signings, more than all of the gap
turns out right: Steamer knows something we don't.

## Data

- **`data/manual/international_signings.csv`:** 139 contracts since 2010 (NPB 57, Cuba 55,
  KBO 27; 93 major-league deals). Each row has a source. Append each offseason; the rules are
  in `international_signings.md`.
- **`data/manual/qualifying_offer.csv`:** the qualifying offer of each offseason, used as the
  price of a good free agent.

## Features

Major-league deals only, two features:

- `l_rel = log(AAV / qualifying offer)`, which puts contracts from different winters on one
  scale.
- `yrs`, the guaranteed years (pitchers); `age` on July 1 of the season (hitters, from
  2026-12-07, see below).

Raw dollars, the posting fee and a single "contract value" feature were also tried; none did
better than these two.

## What it predicts

Each fit is linear and uses only contracts from earlier seasons: walk-forward, at least 8
contracts, with 2020 left out as a target (`bucco.models.ml.international`).

| Projection | Adjustment | Contract-only (walk-forward) | Ours |
| --- | --- | --- | --- |
| Hitters' PA | replaced by the fit | 165 RMSE | 239 RMSE |
| Pitchers' innings | learned innings plus the fit of their error | 59 | 71 |
| Pitchers' runs per 9 | learned rate plus the fit of its error, weighted by innings (20+ IP) | 2.01 WAR per 180 IP | 2.23 |
| Hitters' offense rate | not adjusted | — | — |

Contract value does not predict hitters' offense beyond our projection (correlation with our
error about 0), with or without the normalization.

Projected PA are capped at 700 and innings at 220.

## Backtest (2012-2026, against the production model before the change)

The players changed are a small share of each season, so overall error barely moves:

| | Before | With contracts |
| --- | --- | --- |
| Hitters' PA RMSE (bias) | 81.43 (−10.67) | 81.34 (−10.63) |
| Pitchers' innings RMSE (bias) | 21.53 (−3.00) | 21.49 (−2.98) |
| Playing time, in WAR: hitters / pitchers | 0.23 / 0.22 | 0.23 / 0.22 |
| Team WAR RMSE: batting / pitching / total | 6.05 / 4.62 / 8.45 | 6.05 / 4.63 / 8.46 |
| Wins: RMSE / typical miss / inside 80% range | 9.33 / 7.43 / 0.80 | 9.34 / 7.43 / 0.80 |

No season's wins error moves more than 0.1.

On the signings themselves, in the first season of the contract (all of them, then the ones the
change touched):

| | Hitters' PA RMSE | Hitters' WAR RMSE | Pitchers' IP RMSE | Pitchers' WAR RMSE |
| --- | --- | --- | --- | --- |
| Before, all (25 hitters / 41 pitchers) | 283 (bias +123) | 1.87 | 81 (bias +47) | 1.83 |
| With contracts, all | 249 (bias +58) | 1.84 | 71 (bias +29) | 1.70 |
| Before, changed (15 / 28) | 239 | 1.20 | 77 | 1.73 |
| With contracts, changed | 164 | 1.12 | 62 | 1.53 |

Seasons where WAR error went down: pitchers 8 of 9, hitters 4 of 9.

## Decision

Adopted into production (`ml_il_sim_depth`) on 2026-12-07. This is a post-hoc layer, which we
otherwise avoid. It is justified because the learned models have no data on these players,
which they can't fix on their own. The old production rows are kept in
`evaluate.backtest_results` as `ml_il_sim_depth.pre_intl`.

## Age and source league for hitters (2026-12-07)

The years term in the hitters' PA fit was −71 PA per guaranteed year. That came from young Cubans
on long deals who spent their first season in the minors (Gurriel, 7 years, 0 PA; Díaz,
Guerrero, Arruebarrena), so Sato (6 years, age 27) was projected 334 PA. The source league
(`from_league`) was already in the file. Age is computed from the MLB birth date, on July 1 of
the season: Cubans average 25, NPB and KBO signings 30.

Walk-forward on the saved predictions (each set: intercept plus these features):

| Feature set | Hitters' PA, walk-forward (15) | Leave-one-season-out (23) | Pitchers' IP, walk-forward (31) |
| --- | --- | --- | --- |
| value + years (before) | 165 | 225 | 60.6 |
| value + age | **147** | **217** | 59.5 |
| value + years + age | 200 | 225 | 62.1 |
| value + years + Cuba | 171 | — | 60.5 |
| value + years + age + Cuba | 234 | — | 71.9 |
| value + years + age + league | 235 | — | 73.5 |
| value only | 192 | 240 | 57.0 |

- **League adds nothing once age is in:** each version with country flags overfits the 15-23
  hitter contracts.
- **Hitters: value + age.** Each year of age adds about 51 PA: established NPB and KBO hitters
  play at once, while young Cubans start in the minors.
- **Pitchers: no set is clearly better** (all within 3 IP), so they keep value + years.

Backtest, against value + years (old rows kept as `ml_il_sim_depth.intl_yrs`):

- **Changed hitters (15):** PA RMSE 164 → 136, WAR RMSE 1.12 → 1.03, better in 7 of 9 seasons.
  All 25 hitters: PA 249 → 239, WAR 1.84 → 1.81.
- **Overall:** PA 81.34 → 81.31; team WAR (8.46) and wins (9.34, 7.43) unchanged; no season
  moves more than 0.03 wins.

Sato's 2027 projection rises from 334 to 457 PA.

## Known gaps

- **Role:** the contract carries no role, so relievers on large deals get innings sized for a
  starter. The adjusted innings for Matsui (2024) were about 125, and for Suárez (2022) about
  101. The depth chart cut them to 82 and 68 in the final projection, still more than a
  reliever throws. A
  starter/reliever flag in the contract file is the obvious next feature, once there are enough
  rows.
- **Pitchers' runs per 9:** on the 32 signings with 20 or more innings, the shift improves WAR
  per 180 innings (2.42 → 2.30) but worsens runs per 9 (0.87 → 0.91), the target it is fitted
  to. That's a small sample; it needs a look before more weight goes on it.
- **Minor-league deals and players without a reported guarantee** are left as the learned
  models project them.
- **Only the first contract season is adjusted.** After that, the player has MLB history.
