# Team WAR to wins: one line, separate slopes or Pythagorean (2026-11-27)

The player-projection models turn team WAR into a win percentage with one least-squares line,
fitted on earlier seasons only (`DepthChartModel.fit`):

    win% = intercept + slope × (team WAR − that season's league average)

then adjust for the schedule. With `marcel_ml_hitter_pa` the slope is about 1.26 wins per WAR,
above the textbook 1.0 because projected team WAR is more compressed than actual team WAR.

## What we tried

On `marcel_ml_hitter_pa`'s team batting and pitching WAR, 2014–2026 without 2020, each target
season fitted only on the seasons before it (from 2012), no schedule adjustment in any variant:

1. **Separate slopes**: win% = a + b × batting WAR + c × pitching WAR (each centered by season).
2. **Pythagorean**: runs scored = league runs + s_b × runs per win × batting WAR, runs allowed =
   league runs − s_p × runs per win × pitching WAR (last season's league runs per team and runs
   per win), win% = RS^x / (RS^x + RA^x), with s_b, s_p and x fitted by least squares.

| Conversion | Wins RMSE | Typical miss | Better than one line, by season | Top/bottom 3 teams, RMSE |
| --- | --- | --- | --- | --- |
| One line (current) | **9.51** | 7.69 | | 9.39 |
| Separate slopes | 9.52 | 7.68 | 7 of 12 (t +0.7) | 9.36 |
| Pythagorean | 9.52 | 7.69 | 7 of 12 (t +0.3) | 9.30 |

## Findings

- The separate slopes are not stably different: batting 1.33 wins per WAR in the 2014 fit and
  1.13 in 2026, pitching 1.03 and 1.38. The gap flips with the sample; one slope is enough.
- The Pythagorean fit sets its exponent at the lower bound (1.0, flatter than the usual 1.83) and
  scales WAR-implied runs by about 2: it undoes the projections' compression, as the line's slope
  does, and finds no curvature to use. Its small gain at the extremes (72 team-seasons) is noise.
- The conversion is not where the error is; projected team WAR is (rate error above all). Not
  adopted. Reliever leverage (FIP-based WAR weights every inning alike) is untested.

## Team runs instead of WAR (2026-12-09), adopted

Tested on the frontier (`ml_il_sim_depth`, 50 injury draws). Each team's mean allocations over
the draws were split back into runs:

* offense: batting WAR × runs per win − PA × replacement runs, minus fielding;
* fielding: PA × (def at the slot played − positional adjustment) / 700;
* pitching: allocation WAR × runs per win − IP × replacement runs for the pool (SP or RP), plus
  the leverage and depth-credit terms.

Positional and replacement terms sum to a per-season constant, because every team gets 6,240 PA
and 1,450 IP, so centring by season removes them. Fits are walk-forward from 2012, scored
2014–26 without 2020, with the schedule adjustment applied as in production. Scripts:
`docs/R&D/scripts/team_runs.py` (extract) and `fit_runs.py` (fits). The rebuilt production line
scores 9.252 here against 9.249 in the saved backtest: same seeds, tiny drift, largest in 2021
(0.35 wins on one team). Every variant uses the same rebuilt parts.

| Conversion (wins, 2014–26, 360 team-seasons) | RMSE | Mean abs | Seasons better than WAR line | t |
| --- | --- | --- | --- | --- |
| WAR line (production) | 9.252 | 7.365 | | |
| Runs, one line (same terms as WAR) | **9.240** | **7.349** | 10 of 12 | −1.5 |
| Runs scored + runs prevented (pitching + fielding) | 9.247 | 7.358 | 8 of 12 | −0.3 |
| Offense, fielding, pitching, separate slopes | 9.305 | 7.403 | 4 of 12 | +1.3 |
| Pure runs, no leverage or depth credit | 9.252 | 7.356 | 8 of 12 | 0.0 |
| Pythagorean, exponent fitted | 9.267 | 7.410 | 5 of 12 | +0.3 |
| Pythagorean, exponent 1.83 | 9.267 | 7.394 | 5 of 12 | +0.7 |

Findings:

- **The only difference from WAR is the per-season runs-per-win divisor.** "Runs, one line" is
  the WAR line without dividing by last season's runs per win (9.3–10.3). It gains 0.012 wins.
  Its t of −1.5 is the best of seven variants, so it is what chance alone would produce; not
  adopted.
- **Runs scored and prevented are worth the same.** Wins per 10 runs: offense 1.31 / 1.25 / 1.21
  and prevention 1.18 / 1.17 / 1.26 in the 2014, 2019 and 2026 fits. Both are above 1 because
  of the compression. The order flips between fits, as it did with batting and pitching WAR.
- **Fielding on its own slope is noise.** 2.26, 0.58 and 1.34 wins per 10 runs in the three
  fits; RMSE worse by 0.05.
- **Pythagorean gives no curvature.** The exponent goes to the lower bound (0.5) and the runs
  are scaled by about 4: the fit undoes the compression and stays linear.
- **Leverage and depth credit add nothing visible here.** Dropping them ties (9.252). They were
  adopted on their own tests; this one cannot tell them apart.

**Is last season's runs per win the noise? At most a little.** League runs per win (2006–26 without 2020) has
sd 0.34; last season's value misses this season's by 0.30 RMS (about 3%; corr 0.57), better
than the mean of all earlier seasons (0.37). The same runs were fitted with three divisors
(`docs/R&D/scripts/rpw_check.py`):

| Divisor of team runs | RMSE | Seasons better than last season's | t |
| --- | --- | --- | --- |
| Last season's runs per win (production WAR) | 9.252 | | |
| None (one constant) | 9.240 | 10 of 12 | −1.5 |
| This season's actual runs per win (oracle, unknowable) | 9.244 | 8 of 12 | −0.5 |

The true divisor helps a little (0.008 wins, t −0.5), so last season's 3% miss may cost
something. But a constant, which guesses this season's runs per win worse (0.37 against 0.30),
does best of the three. If the divisor's accuracy were what mattered, the constant would be worst.
The mechanism is half supported, and all three are within 0.012 wins. Runs line against the WAR
line: one-sided sign test p 0.02 (three of the ten "better" seasons gain under 0.1), paired t
over seasons p 0.15, over team-seasons p 0.44, best of six alternatives. A 3% slope error on a
team 10 WAR from average is 0.3 wins, small against a 9-win miss. Adopted 2026-12-09 at the user's call (`DepthChartModel(in_runs=True)`): it costs nothing.
Production backtest 2012-26: 9.311 to 9.303 wins RMSE (MAE 7.43 to 7.42), 10 of 14 seasons
better, t −1.1. The WAR line's results are kept as `ml_il_sim_depth.war_line`. The 2027
forecast moves at most 0.1 wins per team.

The conversion is closed: WAR, runs and Pythagorean are within 0.03 wins of each other. Don't
re-propose further forms.
