# Pitching value beyond FIP (planned 2026-12-04; tests 1-3 run 2026-12-05)

Tests 1–3 are below under Results; test 4 (refitting on a new target) was not run.

## Why

Every pitcher's value, projected and actual, is FIP-based (player_pitching_seasons):
strikeouts, walks and hit batters, home runs, and innings. The conversions after FIP (to runs
above average, then WAR) are fixed arithmetic and add no noise. What FIP leaves out is skill
that shows in runs allowed and so in wins:

* contact quality: pitchers who keep exit velocity and barrels down allow fewer hits and extra
  bases on balls in play;
* ground balls: fewer home runs per batted ball, more double plays;
* infield flies: nearly automatic outs;
* home runs themselves: in one season mostly luck. The component work (pitcher_components.md)
  needed 2,400 batters faced of shrinkage for home runs against 300 for strikeouts.

If a metric that credits these skills tracks team wins better than FIP, it is a better target
for the pitcher models and a better measure of actual pitching value for the backtest.

## Candidates

All on the same footing: runs above average per 9 innings, park-neutral, summing to zero over
the league each season.

| Metric | What it uses |
|---|---|
| FIP (current) | K, BB + HBP, HR, IP |
| xFIP | FIP with home runs set to fly balls x the league home-run rate per fly ball |
| SIERA-like | K, BB, ground-ball, fly-ball and pop-up rates, with interactions (K and grounders matter more together) |
| Statcast expected runs (xRA) | each batted ball valued by the league's run value for its exit speed and launch angle (and spray, sprint speed for grounders), plus K, BB, HBP; from 2015 |
| RA9 / runs allowed | actual runs: the noisiest, and includes fielding and sequencing |

Statcast already gives the inputs: launch speed and angle per batted ball are in the pitch
cache, and the stuff model's target already charges each ball in play its exit-speed and
launch-angle average.

## From metric to wins

Analogous to WAR: runs above average per 9 x innings / 9, plus the same role-based
replacement runs, divided by runs per win. Only the runs-above-average part changes, so each
metric's "WAR" lines up with the current one at replacement level.

**Fielding is counted once.** Batting WAR includes fielding runs, so a metric that charges the
pitcher for balls in play would count defense twice. Metrics built from batted-ball quality
(xRA, SIERA, xFIP) are independent of the fielders behind him; RA9 is not, and would need the
team's fielding runs taken out (or a comparison without fielding on the batting side).

## Tests

1. **Same-season description.** Team-season actual wins (2015–26, without 2020) on team
   batting WAR plus each metric's team pitching WAR: R², RMSE, and the wins per WAR slope (1
   with no compression). A metric closer to runs allowed should explain more; this is the upper
   bound on what it can add.
2. **Stability.** Year-to-year correlation of each metric per pitcher (100+ batters faced in
   both seasons), and how many batters faced each needs before half its spread is skill. A
   target that describes wins but does not repeat cannot be projected.
3. **Prediction.** Next season's team runs allowed and wins from this season's team metric:
   does a metric that repeats and describes also predict better than FIP?
4. **As the projection target.** For the best one or two: refit the pitcher rate model on that
   metric (inputs unchanged), score the team backtest. Actuals stay as they are for scoring
   wins, so the comparison is fair. Judge on player-level error of next-season runs allowed
   first, then team wins.

A cheaper first step inside the current pitcher models: in the parts fit (calibration.md),
train the home-run part on expected home runs from contact quality instead of actual home
runs, still scored on actual FIP.

## Related

calibration.md (the parts and role variants), pitcher_components.md, stuff_models.md (the
whiff, chase and contact-quality components), park_factors.md, staff_effect.md.

## Results (2026-12-05): FIP already describes wins about as well as anything

`scripts/pitching_value_metrics.py`, 2016–26 without 2020. Measures as in Candidates (SIERA
not built), each in runs saved against the league.

**1. Same-season team wins** (300 team-seasons) on batting WAR plus each measure's team
pitching runs / runs per win:

| Pitching measure | Batting WAR | R² | RMSE (wins) | Pitching coefficient |
|---|---|---|---|---|
| Pitching WAR as now (FIP, park-neutral) | with fielding | 0.820 | 5.48 | 1.00 |
| FIP, not park-neutral | with fielding | 0.799 | 5.79 | 0.98 |
| xFIP | with fielding | 0.775 | 6.13 | 1.09 |
| xwOBA against | with fielding | 0.790 | 5.92 | 0.82 |
| wOBA against | without fielding | 0.818 | 5.50 | 0.86 |
| Pitchers' runs allowed (RA9) | without fielding | 0.831 | 5.32 | 0.87 |
| Team runs allowed | without fielding | 0.827 | 5.38 | 0.88 |

Runs allowed is not the pitcher's share: it is total run prevention (pitchers, fielders and
sequencing), which is why it is paired with batting WAR without fielding. The current split
(FIP for pitchers, fielding runs in batting WAR) divides the same total, and explains wins only
0.01 R² (0.15 wins RMSE) worse than the total itself. A better pitcher share, added to the same
fielding runs, can at most close that gap, so 0.15 wins is the ceiling. The share FIP misses is
the pitcher's own contact suppression: fielding runs are measured against each ball's expected
outcome, so neither bucket credits it. xwOBA against is that credit (fielding stays in batting
WAR), and it describes wins *worse* than FIP, as does xFIP. The rest of the same-season wins error (5.5) is sequencing and the batting side, not
how pitching is measured.

**2–3. Stability and prediction** (2,027 pairs of consecutive seasons, 200+ batters faced in
both; runs saved per 100 batters):

| Measure this season | r with itself next season | R² next runs allowed | R² next xwOBA | R² next FIP |
|---|---|---|---|---|
| FIP | 0.44 | 0.121 | 0.188 | 0.192 |
| xFIP | **0.59** | 0.134 | 0.212 | **0.247** |
| xwOBA | 0.49 | **0.138** | **0.244** | 0.179 |
| wOBA | 0.34 | 0.085 | 0.140 | 0.108 |
| Runs allowed | 0.26 | 0.065 | 0.093 | 0.073 |

xFIP repeats best and xwOBA predicts next season's runs allowed best, but these are inputs, not
targets: the rate model already has Statcast xwOBA, exit velocity, launch angle and barrels
against (features.SC_COMMON) and ground-out share, with FIP's parts over four seasons.

**Conclusion.** A new pitching value can gain at most 0.15 wins of same-season description,
and the contact-quality ones lose. Retargeting the pitcher models and the backtest to it (test 4)
is not worth running. Untested: training on a denoised target (expected home runs) while
scoring on FIP. The parts variant, which modelled actual home runs on their own, tied
(calibration.md), so a denoised home-run part would have to beat that tie by itself.

## Denoised target: expected home runs (2026-12-06), no gain

`scripts/eval_denoised_target.py`. About three-quarters of the target's sampling noise is home runs (13 runs each; calibration.md). Expected home runs replace each pitcher's home runs with the home-run rate of batted balls in the same exit-speed and launch-angle bin (3 mph by 4°, per season), scaled so the league's expected home runs equal its actual ones. Expected home runs repeat better than actual ones (0.42 vs 0.32 year to year, 400+ BF both seasons). The denoised target has sd 0.909 against 0.953 for the actual one (30+ IP), correlation 0.956. Three rate refits (production inputs, rate model only), all scored on the actual target:

| Rate RMSE, 30+ IP, 2016–26 | Change vs production | Seasons better (of 9) | Relievers | Starters | 0–100 prior IP | Age ≤25 |
|---|---|---|---|---|---|---|
| Trained on the denoised target | +0.14% | 4 | −0.31% | +0.45% | −0.41% | −0.32% |
| Lagged expected home runs as an input | +0.31% | 2 | +0.29% | +0.32% | +0.22% | −0.22% |
| Both | +0.27% | 2 | −0.24% | +0.62% | −0.31% | −0.25% |

By season, the denoised target ranges from −1.40% (2018) to +1.36% (2017). Not adopted:
- **Denoising the label does not lower error on the actual target.** Removing home-run luck from the training label can only help if the model was fitting that luck; with 30+ seasons of rows and shrinkage, it mostly was not. The small gains for relievers and thin histories (short samples, where home-run luck is largest) are offset by starters.
- **Expected home runs as an input add nothing** beyond the barrels, exit velocity, hard-hit and xwOBA against the model already has.
- The Statcast expected-runs target (variant b) was not run: it was to follow only if expected home runs showed promise.
