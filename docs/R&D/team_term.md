# A team term in the WAR-to-wins line (2026-11-29)

## The question

The Rockies win 4-5 fewer games than their actual team WAR implies, in 2012-2019 (-5.4 a season)
and 2022-2026 (-4.2), and we overrated them by about 9 wins a season in 2022-2026. Is that a
park effect the WAR-to-wins line should carry?

## Not a park effect

Actual wins minus what actual team WAR implies (one line, 2012-2026 without 2020), against the
home park's runs factor: correlation 0.01 over all teams; without the Rockies, hitter-friendly
parks slightly over-win (+1.1 wins per +10% runs factor). The Rockies (-4.9) are an outlier but
not alone: the Mets average -5.1 over the same seasons, the Diamondbacks -3.5.

## A general team term: tried, not adopted

The gaps do persist: a team's gap correlates 0.29 with its gap the season before, and 14-season
team means spread 2.6 wins against 1.6 from noise. So `DepthChartModel(team_term=k)` adds each
team's mean miss against the model's own line over its last k training seasons as a second
input, fitted walk-forward:

| | 2012-19 | 2021-26 | 2012-26 |
| --- | --- | --- | --- |
| `marcel_ml_il_sim` | 8.892 | 10.060 | 9.410 |
| team term, last 3 seasons | 8.970 | 10.045 | 9.446 |
| team term, last season | 8.909 | 10.013 | 9.398 (2 of 8, 5 of 6 better; t -0.4) |

The fitted coefficient is about 0.1: our own forecast misses barely carry over, unlike the gaps
between actual WAR and wins (the projections absorb most of what persists).

## A Rockies-only offset: not adopted

From the saved backtest, lowering the Rockies by the walk-forward mean of their own past misses
(spread over the other 29 teams): full offset 9.402-9.420, half 9.380-9.396 (better in 7-9 of
11-13 seasons). Our Rockies misses are not stable (+19 in 2012, +23 in 2025, but -1 to -6 in
2016-2018 and 2021), the gain needs a tuned shrinkage, and it is one team: left out, in favor of
the player-level park inputs (docs/R&D/park_factors.md).
