# Learned models without Marcel (2026-11-30)

## What we tried

The learned models (hitters' PA and offense, pitchers' innings and rates, injured-list time) had
Marcel's projections among their inputs: Marcel's playing time (`pipe`), offense or FIP rate and
projected WAR. Here they are fitted on the players' history alone, so that whatever signal Marcel
carries has to be found by the models themselves:

* **Features in dbt** (`ml_batter_features`, `ml_pitcher_features`, `ml_statcast_features`):
  the old Python history moved upstream, from one to four prior seasons (lags `y1_`..`y4_`, sums
  `tot2_`..`tot4_` and playing-time-weighted plain averages `avg2_`..`avg4_`; minor-league
  seasons as major-league equivalents, flagged by their share, as in Marcel), last season's
  second half (`y1h2_`: volume, share and rates against that half's league), and Statcast for
  the three prior seasons with the change from two seasons back to last (`sc1_`..`sc3_`,
  `scavg_`, `scd_`; null before Statcast). New Statcast measures: bat speed, fast-swing rate,
  squared-up rate, attack angle; pitchers' four-seam, sinker and slider spin and movement.
* **People details for minor leaguers**: /people was fetched only for players with an MLB line,
  so about 3,000 rows a season had no age. Now everyone with a minor-league line or on an Opening
  Day roster has one.
* Nothing derived from a Marcel projection is an input (`marcel=False`, the default; the old
  inputs stay available with `marcel=True` for comparison). Fielding is unchanged.

`bucco fit-ml` fits these, saves them next to the Marcel-input fits (`ml_*_own.parquet`), prints
player-level holdout tables against production and writes SHAP plots to `reports/ml/`.

## Player-level accuracy

Walk-forward holdout, 2016-2026 without 2020, players all four variants predict (other windows
rank the same). WAR-weighted: each playing-time miss weighted by the production model's projected
WAR per PA or inning, the same weights for every variant. Rates: weighted by actual playing time,
season means removed, players with at least 100 PA or 30 IP.

| Variant | Hitter PA RMSE | WAR-wtd | Offense /600 | Pitcher IP RMSE | WAR-wtd | Runs /9 |
| --- | --- | --- | --- | --- | --- | --- |
| Production (Marcel inputs, old features) | 144.5 | 0.489 | 16.23 | 35.7 | 0.465 | 0.790 |
| History + Marcel inputs (new features) | 144.6 | 0.490 | **16.16** | **35.7** | **0.462** | **0.781** |
| **History only** | 146.6 | 0.500 | 16.29 | 36.2 | 0.471 | 0.786 |
| Marcel alone | 163.8 | 0.596 | 16.31 | 37.3 | 0.485 | 0.808 |

Injured-list model, log loss 2012-2026: hitters 1.216 history only, 1.213 with Marcel inputs;
pitchers 1.204 and 1.201 (earlier seasons' bin shares: 1.30 and 1.38).

* The new features help: with Marcel kept they beat production on both rates.
* Dropping Marcel costs about 2% on playing time (2 PA, 0.5 IP) and a little on rates (0.13
  runs per 600 PA, 0.005 runs per 9). History alone still beats production on pitchers' rate
  and Marcel alone everywhere.
* SHAP: with Marcel inputs, Marcel's projection is by far the largest input of every model
  (PA: `pipe` 83 PA of average push against 13 for the next input). History only: four-season
  average offense; last season's MLB PA and the player's share of his team's role; two- to
  four-season strikeout rates and last season's second-half strikeouts; last season's MLB starts
  and innings. What Marcel adds that the features do not spell out is its fixed season weights
  and regression to the mean; a regressed weighted-history feature built in dbt is the next thing
  to try.

## Team forecast

`marcel_ml_il_sim_own`: the frontier (`marcel_ml_il_sim`) with these fits in place of the
Marcel-input ones (Marcel still supplies defense, baserunning and start share). Wins backtest
after the same rebuild:

| | 2012-26 MAE / RMSE | 2016-26 | 2022-26 |
| --- | --- | --- | --- |
| `marcel_ml_il_sim` | 7.47 / 9.39 | 7.53 / 9.51 | 7.83 / 9.68 |
| `marcel_ml_il_sim_own` | 7.48 / 9.41 | 7.48 / 9.50 | 7.77 / 9.74 |

A tie (team errors correlate 0.98). Team WAR RMSE is slightly worse (8.67 against 8.53), mostly
from the rate side. The 2027 forecasts differ by 1.4 wins per team on average, and spread teams a
little wider (standard deviation 6.5 wins against 6.0).

## Status

The frontier is unchanged: the history-only variant is no better on wins and slightly worse on
team WAR. It stays registered for the next round (regressed history features, then dropping the rest of Marcel: defense,
baserunning, start share; `ml_il_sim` already projects without it).
