# Per-team forecast ranges from the injury simulation (2026-12-01)

Every team's forecast gets the same sd: the spread of the win line's errors over earlier seasons
(`DepthChartModel.fit`, about 9.2 wins). The injury simulation already measures how much each
team's WAR moves over its injury draws (`PlayerData.sim_sd`). It is computed and then dropped. The
idea: a top-heavy or injury-prone roster should get a wider range, a deep one a narrower range.

## What we tried

On `ml_il_sim`, target seasons 2014–2026 without 2020. Each target season is fitted on the seasons
before it (from 2012), as in the backtest. Team WAR and `sim_sd` were computed once per season and
reused; the study reproduces the saved backtest within 0.4 wins (mean) and 0.004 wins (sd). With
`v = (slope × sim_sd)²`, the injury spread in win percentage:

1. **Constant** (current): sd = spread of the fit's errors.
2. **Theory**: variance = constant² + v − (mean v over the fit), so the average stays the same and
   each team carries its own injury spread instead of the league average's.
3. **Fitted**: variance = a + k·v, with a ≥ luck² and k ≥ 0 fitted by maximum likelihood on the
   earlier seasons.

Scored with CRPS (a proper score for a whole forecast distribution, in wins; lower is better), log
score and 80% coverage.

| sd | CRPS | Log score | 80% cover | sd range (wins) |
| --- | --- | --- | --- | --- |
| Constant (current) | **5.243** | **3.653** | 79.7% | 8.8–9.5 |
| Theory | 5.246 | 3.656 | 80.3% | 8.6–10.2 |
| Fitted | 5.243 | 3.653 | 79.4% | 8.8–9.6 |

Theory beat the constant in 3 of 12 seasons. The fitted k is 0 from 2016 on (0.8 and 1.1 in the
2014 and 2015 fits), which is the constant model again.

## Findings

- **`sim_sd` measures team quality, not uncertainty.** It correlates 0.63 with centered team WAR:
  a good team has more WAR to lose when its stars get hurt. A bad team built from fringe players
  loses little, because its replacements are about as good.
- **It does not predict the size of our misses.** Correlation with |error| is −0.07. Regressing
  squared error on `sim_sd` and |team WAR| gives −18 per WAR of `sim_sd` (p = 0.12), the wrong sign.
  By thirds of `sim_sd`, RMSE runs 10.4 (low), 9.5, 7.9 (high), but median misses are alike (6.0,
  6.6, 5.6 wins), so the gap comes from a few large misses among weak teams, not a wider spread.
- **The ceiling was low anyway.** The injury spread is about 2.6 wins (0.8 to 5.0) against a total
  sd of 9.2; its variance is under 10% of the total. Game-to-game luck (6.4 wins) and rate error
  make up the rest, and both are the same for every team here.
- Not adopted. A per-team range would have to come from the large parts: how uncertain each
  roster's rates are (players with short or minor-league histories, aging players), not from
  injuries.
