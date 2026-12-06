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

## Status (superseded: see "Frontier" below)

The frontier was unchanged at this point: the history-only variant was no better on wins and
slightly worse on team WAR. It stays registered for the next round (regressed history features, then dropping the rest of Marcel: defense,
baserunning, start share; `ml_il_sim` already projects without it).

## Shrunk history features (2026-12-01)

The history-only models trailed the Marcel-input ones mostly where Marcel is strongest: a
weighted average over seasons pulled toward the league average by an amount that shrinks with
playing time. Shallow trees approximate that smooth combination coarsely, so it is now built in
dbt as fixed functions of each player's own history (`ml_batter_shrunk`, `ml_pitcher_shrunk`,
`scs{R}_` in `ml_statcast_features`): every league-relative rate of the three seasons before,
weighted equally or 5/4/3, shrunk by 200, 600 or 1200 PA (batters faced) of league average, with
its reliability; Statcast measures shrunk by 150 or 600 PA; playing-time baselines (0.5 x last
season + 0.1 x the season before, and the 5/4/3 average, of total and MLB-only volume). Several
versions of each, so the models choose. No Marcel projection is run.

Holdout 2016-2026 (same players and windows as above):

| Variant | Hitter PA RMSE | WAR-wtd | Offense /600 | Pitcher IP RMSE | WAR-wtd | Runs /9 |
| --- | --- | --- | --- | --- | --- | --- |
| Production (Marcel inputs, old features) | 144.5 | 0.489 | 16.23 | 35.7 | 0.465 | 0.790 |
| History + Marcel inputs | 144.6 | 0.490 | 16.16 | 35.7 | 0.462 | 0.781 |
| History only | 146.6 | 0.500 | 16.29 | 36.2 | 0.471 | 0.786 |
| **History only + shrunk features** | 146.1 | 0.497 | 16.23 | 36.0 | 0.468 | **0.782** |

Share of the gap to the Marcel-input variant closed: hitter PA 22%, offense 46% (now level with
production), pitcher innings 42%, pitcher rate 80% (2022-26: 0.772, the best of all variants).
Injured-list log loss: hitters 1.2142 (1.2158 before, 1.2135 with Marcel inputs), pitchers
1.2032 (1.2040, 1.2005). SHAP: the shrunk and baseline features take over at the top of every
model (offense: 4-season average then `s1200r_off600`; PA: `pt_a_mlb_pa` beside last season's
MLB PA; pitcher rate: `s200r_fip700` first; innings: `pt_a_mlb_ip` first).

### Per-stat half-lives on box-score history: no room (2026-12-06)

Ceiling check (scripts/eval_boxscore_halflife.py), before any refit: replace the six fixed
blends (equal or 5/4/3 by season, shrunk 200/600/1200 PA) with one estimate per stat, its
seasons weighted by a half-life in PA (each season's midpoint by the PA after it, so a
part-timer's older seasons fade more slowly) and its shrinkage, both tuned on 2005–16 targets.
Each input is calibrated linearly (PA-weighted) on 2005–16 and scored on 2017–26 (no 2020) by
PA-weighted RMSE of next season's stat, against the best existing blend chosen the same way.

| Stat | Best existing | Half-life (PA), shrink | Change |
|---|---|---|---|
| Offense per 600 (MLB) | s200r | 1000, 200 | −0.39% |
| Strikeout rate | s200r | 600, 100 | −1.05% |
| Walk rate | s200r | 600, 100 | −0.80% |
| Home-run rate | s200r | 1000, 100 | −0.07% |
| Stolen-base rate | s200r | 600, 100 | −2.30% |
| ISO | s200r | 1000, 100 | −0.08% |
| BABIP | s600r | 1500, 400 | −0.30% |

These are gains of single inputs; the Statcast half-life skills cut next-season skill error
5–15% and moved the offense model 0.15%. With 0.1–2% here (the offense estimate itself 0.39%)
there is no room for a refit; not pursued.

Aside: minor-league-translated offense (off600_mle) averages about −51 runs per 600, and its
shrunk blends pull toward 0, so they shrink toward the wrong mean (unshrunk predicts next
season's translated offense 14% better). Against the model's target, next season's MLB offense,
the unshrunk and shrunk versions tie (19.36 vs 19.33), and the MLB blend s200r_off600 beats both
(18.32), so it does not matter for the forecast.

## Where the remaining rate error is (`marcel_ml_il_sim`, 2012-2026)

Team rate error ("perfect playing time") split by player group, each group's share = its team
error's covariance with the total over the total's variance:

* Hitters: every experience group's share of the error equals its share of PA; established
  hitters (1000+ MLB PA in three seasons) carry 52%, 43% from offense. Older hitters are
  over-projected (31-33: +0.29, 34+: +0.34 WAR per 600 PA, against about +0.14 overall).
* Pitchers: established pitchers are projected best (31% of the error, 35% of innings);
  pitchers with little or no MLB time are over-projected (+0.38 to +0.47 WAR per 180, against
  about +0.17); pitchers on no roster 17%.

## Players off the rosters and players with no history (ml_il_sim)

Players on no Opening Day 40-man had no projection: 7.5% of PA and 11.6% of innings, about half
in-season debuts and half veterans on minor-league deals; plus a few arrivals from Japan, Korea
and Cuba with no history at all (the most valuable per player), and a few gaps in the MLB API's
roster history. Organization depth has been tried three times without gain
([mlb_rosters.md](mlb_rosters.md), [ml_playing_time.md](ml_playing_time.md), bench fill in
[il_model.md](il_model.md)).

* `ml_il_sim` now rates every player with a history who is on no roster (PlayerData.rates,
  learned rates only) and gives him no playing time; `bucco evaluate` scores those rates in a
  column of their own: 2.26 WAR per 600 PA (rostered 1.80), 1.95 per 180 innings (1.60).
* `impute` (off): rostered players with no history take the Steamer and ZiPS mean (22 hitters,
  42 pitchers, 2012-2027: Yoshida, Suzuki, Abreu, Yamamoto, Tanaka, Darvish...). Better player
  playing time, slightly worse wins (below), so left off for now.

`ml_il_sim` on the first history-only fits (before the shrunk features), wins 2012-2026 without
2020:

| | MAE | RMSE | 2016-26 RMSE | 2022-26 RMSE | Team WAR RMSE |
| --- | --- | --- | --- | --- | --- |
| `marcel_ml_il_sim` | 7.47 | 9.39 | 9.51 | 9.68 | 8.53 |
| `ml_il_sim` | 7.47 | 9.39 | 9.50 | 9.76 | 8.68 |
| `ml_il_sim` + imputation | 7.50 | 9.42 | 9.54 | 9.81 | 8.70 |

The forecast with no Marcel projection anywhere is level with the Marcel-based one on wins.

## Frontier: `ml_il_sim` (2026-12-01)

Adopted as the frontier (`bucco.models.FRONTIER`, the default for `bucco report`): the simplest
of the models that tie on wins, with no Marcel projection anywhere (no age curves, availability
factors, minor-league translations or component regression), and on the shrunk-feature fits the
best on the backtest:

| Wins, without 2020 | 2012-26 MAE / RMSE | 2016-26 | 2022-26 |
| --- | --- | --- | --- |
| `marcel_ml_hitter_pa` | 7.49 / 9.39 | 7.53 / 9.49 | 7.78 / 9.58 |
| `marcel_ml_il_sim` | 7.47 / 9.39 | 7.53 / 9.51 | 7.83 / 9.68 |
| **`ml_il_sim`** | **7.43 / 9.34** | **7.43 / 9.39** | **7.71** / 9.71 |

Imputation stays off. The frontier is named rather than taken from the top of the leaderboard,
which a hundredth of a win can reorder. Not yet supported by `bucco outlook`: its free-agent
section needs playing time for unsigned players, which the learned playing-time models do not
predict (they cover rostered players).

## Openers and minor-league translation (2026-12-01)

**Openers.** Start share (the staff optimizer's ability to start, cutoff 0.1) counted every MLB
start in full, so openers looked like swingmen. MLB starts now count at most starter innings / 3
(`bucco extract mlb-role-splits`, starter and reliever lines from the MLB Stats API). Mason
Montgomery (five 2026 starts, five innings) goes 0.108 -> 0.069 and projects in relief only.

**Minor-league offense translated (`off600_mle`).** The offense model read minor-league offense
at face value (against minor-league average), so a good Triple-A season looked like an
above-average MLB one: Akil Baddoo projected 97 wRC+, Henry Davis 90. `int__milb_batting_drops`
chains each level's drop to MLB from players at adjacent levels in the same season (only that
season and earlier): Triple-A -27, Double-A -45, High-A -64, Single-A -83 runs per 600 PA.
`off600_mle` (MLB plus translated minors) is added next to the raw `off600` as lags, averages
and shrunk rates.

Hitters, player-level holdout, 2016-26 (rate RMSE centered by season, PA-weighted; by prior MLB
PA raw):

| | PA RMSE | WAR-weighted | Offense RMSE | 1-300 prior MLB PA | 301-1000 |
| --- | --- | --- | --- | --- | --- |
| production | 144.5 | 0.489 | 16.23 | 18.12 | 16.33 |
| shrunk (previous frontier) | 146.1 | 0.497 | 16.23 | 18.00 | 16.29 |
| **+ translated (adopted)** | **146.0** | **0.497** | **16.18** | **17.75** | **16.25** |
| translated only (raw `off600` dropped) | 146.2 | 0.498 | 16.17 | 17.84 | 16.20 |

Dropping the raw offense entirely is level overall but worse for the least experienced, with
more upward bias (+0.5 to +0.8 runs in every experience bucket, against +0.4 to +0.7), so both
stay in. Calibration holds at the bottom: young hitters (<= 1000 MLB PA in three seasons) whose
translated shrunk record is about -30 runs/600 and who got 100+ PA hit -7.6 the next season,
projected -6.9, so heavy regression toward average is what such players do (among those who
keep playing).

2027: Baddoo 97 -> 90 wRC+ (126 -> 145 PA), Davis 90 -> 86. `ml_il_sim` 2012-26 wins MAE / RMSE
7.43 / 9.34 -> 7.42 / 9.34 (openers) -> 7.41 / 9.33 (translation). Pirates 80.0 wins (17th),
pitching 7th, lineup 28th.

Not done: the same translation for minor-league pitching (fringe pitchers are over-projected
by about 0.4 WAR per 180 innings).

## Minor-league pitching translated (2026-12-01)

The same procedure for pitchers, so hitters and pitchers are treated alike:
`int__milb_pitching_drops` chains each level's drop to MLB for each FIP run part (strikeout,
walk, home-run, other) from pitchers at adjacent levels in the same season (100+ batters faced
at the lower level, 50+ at the higher; only that season and earlier). 2026, runs per 700 batters
faced: Triple-A -21, Double-A -34, High-A -46, Single-A -58. The translated parts (`*_mle`,
summed as `fip700_mle` in the shrunk rates) go in next to the raw ones.

| Pitchers, holdout 2016-26 | Innings RMSE | WAR-weighted | Runs/9 RMSE | Bias, 0 prior MLB IP |
| --- | --- | --- | --- | --- |
| frontier | 36.18 | 0.468 | 0.785 | +0.048 |
| **+ translated (adopted)** | **36.08** | **0.466** | 0.786 | **+0.033** |

`ml_il_sim` wins 2012-26 MAE / RMSE 7.41 / 9.33 -> 7.45 / 9.36. A near tie, unlike hitters: the
frontier's rate model was already calibrated for prospects (pitchers with <= 300 MLB innings
and a translated record of about -25 runs/700 were projected -0.38 runs/9 and came in at
-0.49), having learned a discount from minor-league share and level. Adopted for symmetry with
the hitters; the pitching drops can be tuned (or muted) later.

The translation is a fixed additive drop per level and season: no age relative to level, and
the steps include promoted players' regression (they were promoted when hot), so they likely
run a little large. A learned translation is the natural next step for both.

"Production" in the holdout tables (`bucco fit-ml`, `bucco.models.ml.report`) is now the
frontier's own fits, with WAR weights from its projections, not the Marcel-input fits.
