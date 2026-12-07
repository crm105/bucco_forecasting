# The injured-list model within a season (planned, 2026-12-06)

Not started. A note so the question is not lost.

## The question

The injured-list model (`bucco.models.ml.injuries`) gives each rostered player, on Opening Day,
a distribution of injured-list days over the whole regular season, and the injury simulation
(`bucco.models.injury_sim`) draws from it. It is scored only on full seasons: log loss of the
bins and RMSE of expected days ([il_model.md](il_model.md),
[injury_inputs.md](injury_inputs.md)). Two things we do not know:

1. **Timing.** Does the preseason forecast hold up through the season? Days lost are spread
   evenly over the season in the draws (any availability scales a full season), but injuries
   may come earlier for some groups (spring arm problems for pitchers) and later for others
   (late-season fatigue), and players already hurt on Opening Day lose their days first. Check:
   by month, predicted against actual share of players on the list and days lost, overall and
   by Opening Day status, kind of player (starter, reliever, regular, bench) and age.
2. **Updating.** Given what has happened by a date (days on the list so far, current status and
   the injury named in the transaction, workload and velocity to date), how well does the
   model, or a version of it fitted for that date, predict the rest of the season's days? This
   is what a mid-season forecast would need (see also [in_game_forecasts.md](in_game_forecasts.md)
   and `bucco forecast --as-of`).

## Data already in hand

- `intermediate.int__il_stints`: every placement since 2009 with start, activation and the
  injury's body group, so injured-list days can be cut at any date.
- `marts.player_preseason_status`: Opening Day status; the MLB Stats API roster endpoint gives
  status on any date (`bucco.extract.mlb_rosters`) if we need mid-season snapshots.
- MLB pitches from 2015 (`data/cache/savant/pitches`): workload, velocity and command to any
  date (`bucco.models.ml.pitch_load` computes them per season; the same code can take a date
  cut).

## Possible approach

- Timing first (cheap, no refit): from the saved holdout predictions
  (`ml_injuries_own.parquet`) and `int__il_stints`, actual days by month against the
  prediction spread over the season's days; a hazard curve by group.
- Then updating: rows at a few cut dates (May 1, June 1, July 1, August 1), target the rest of
  the season's days, inputs the preseason ones plus to-date injured-list days and status,
  injury group of a current stint, and to-date pitch load; walk-forward as the preseason model.
  Compare against carrying the preseason distribution forward (scaled to the days left) and
  against the current stint alone.
