# Team-error carryover (2026-11-23)

## What we tried

Adjust each team's forecast by part of how wrong our model has been about that team lately.
If we under-forecast a team by 10 wins last year, we add a little to this year's forecast; if we
over-forecast them, we take a little away.

## Why

When we checked our past forecast errors, they were not completely random from year to year.
A team's error was slightly correlated with its error the year before (about 0.14) and two years
before (about 0.10). Some organizations keep beating, or missing, their projections, likely
because of things projections do not capture well: player development, coaching, how a team
uses its bullpen. The Brewers, for example, have beaten our forecast by about 8 wins a year on
average since 2012, and the Angels have missed it by about 6.

## How it works

1. **Honest errors only.** For every past season, we rebuild the forecast we would have made at
   the time (using only earlier seasons) and compare it with what happened. That difference is
   the team's error for that season. 2020 is skipped: 60 games are too few to learn from.
2. **Recent error.** A team's recent error is its error last season, or the average of its last
   two seasons (we tried both).
3. **How much carries over.** From past seasons only, we measure how much of a team's recent
   error tended to show up again the next year. That share is the one number this method
   learns. It stays at zero until there are 3 seasons to learn from.
4. **The adjustment.** Forecast = model forecast + share × recent error. The adjustments are
   balanced across teams so the league still adds up to 2,430 wins. The 80% range is left as the
   model's own.

Code: `bucco.models.carryover.CarryoverModel`, which wraps any model.

## What it yields

Backtest error (RMSE, wins; lower is better), every forecast made without seeing its season:

| | 2012–2026 | 2016–2026 | 2022–2026 |
| --- | --- | --- | --- |
| `steamer_optimized` | 9.581 | 9.723 | 9.405 |
| + carryover, last season | 9.542 | 9.670 | **9.342** |
| + carryover, last two seasons | **9.514** | **9.631** | 9.365 |
| `steamer` | 9.501 | 9.601 | 9.388 |
| + carryover, last season | 9.464 | 9.550 | **9.322** |
| + carryover, last two seasons | **9.437** | **9.513** | 9.328 |

- **It helps every time we measured it,** for both models and in every window, by about 0.04 to
  0.07 wins.
- **But the gain comes from a few seasons.** Season by season, carryover beat the plain model in
  only 6 or 7 of 14 seasons; in the seasons where it helped, it helped by more than it hurt in
  the others. That evidence is suggestive, not conclusive (paired t about -1.4).
- **The share it learns is small and stable:** about 0.11 to 0.14 of last season's error, or 0.2
  of the two-season average, once it has a few seasons to learn from.
- **The 80% ranges still hold:** 78% of outcomes inside, as before.

## What it would do to 2027 (`steamer_optimized`, two-season version)

Share 0.19 of each team's average error over 2025–2026.

| Team | Recent error (wins) | Forecast now | With carryover | Change |
| --- | --- | --- | --- | --- |
| Brewers | +20.4 | 89.6 | 93.6 | **+4.0** |
| Guardians | +9.9 | 83.2 | 85.2 | +1.9 |
| Marlins | +9.5 | 77.0 | 78.9 | +1.8 |
| Yankees | +7.1 | 88.3 | 89.7 | +1.4 |
| Pirates | -0.8 | 81.5 | 81.4 | -0.2 |
| Orioles | -8.7 | 79.8 | 78.1 | -1.7 |
| Mets | -8.7 | 90.2 | 88.5 | -1.7 |
| Royals | -8.9 | 73.3 | 71.5 | -1.7 |
| Rockies | -10.6 | 64.7 | 62.6 | -2.0 |

The Brewers stand out: they beat our forecast by about 20 wins a season over the last two
years, so carryover adds 4 wins to theirs.

## Status

Tested, not adopted. Adopting it is a judgment call: a small, consistent gain from one learned
number, with the evidence resting on a handful of seasons.
