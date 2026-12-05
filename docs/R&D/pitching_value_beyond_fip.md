# Pitching value beyond FIP (planned, 2026-12-04)

Parked for a later date; nothing here has been tried.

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
