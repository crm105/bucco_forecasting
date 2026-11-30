# Playing time without our own quality ratings (2026-11-29): no gain

## The question

Team WAR error splits into rates, playing time and players not projected, plus how rate and
playing-time errors move together. In 2022-2026 that interaction is +13% of our team-WAR error
variance and -10% of Steamer's: when we overrate a team's players we also give them too much
playing time, while Steamer's playing-time misses (from FanGraphs' depth charts) run against its
rate misses. Our PA and innings models take our projected quality as inputs, so the guess was
that they cause it.

## What we tried

The hitter PA and pitcher innings models refitted without (`hitters.PROJECTED_QUALITY`,
`pitchers.PROJECTED_QUALITY`, `pa_drop` / `innings_drop`, `new_bats=False`):

- **no projected quality**: Marcel's projected rates and WAR, roster ranks built on them, and the
  PA correction for strong bats new to the majors;
- **role and health only**: also past performance rates (`PAST_PERFORMANCE`), leaving past
  playing time, injured-list history, age, Opening Day status and roster size.

Rates unchanged; `marcel_ml_il_sim` otherwise as is (`load_marcel_data(ml_suffix=...)`).

## Results

| | Hitter PA holdout | Innings holdout | Record 2012-26 | 2021-26 | Interaction 2022-26 | 2016-26 |
| --- | --- | --- | --- | --- | --- | --- |
| Current | **144.9** | **37.1** | **9.395** | **10.022** | +13% | +10% |
| No projected quality | 147.1 | 37.4 | 9.437 (3 of 8, 2 of 6 better) | 10.054 | +12% | +10% |
| Role and health only | 150.3 | 38.1 | 9.476 (1 of 8, 2 of 6) | 10.065 | +13% | +11% |
| Steamer | | | 9.501 | 9.855 | -10% | -4% |

Removing quality makes playing time worse and leaves the interaction where it was, so the PA
model's use of quality is not what compounds the errors. The players we overrate lose time in
the season whatever their projected playing time was; what Steamer has is playing time from
outside the stats (teams' plans, which fold in health and scouting), whose misses run against
its rate misses. Not adopted.
