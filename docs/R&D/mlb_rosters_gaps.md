# Opening Day 40-man rosters: players the API's dated roster leaves out (2026-11-29)

## The problem

Our preseason rosters come from the MLB Stats API's 40-man roster on each team's Opening Day
(`rosterType=40Man&date=...`). It leaves out some players who were on it: Aaron Judge (2023),
Justin Steele (2023), Seiya Suzuki (2023), Fernando Tatis Jr. (2023), Framber Valdez (2022-2024),
about 105 players and 83 WAR over 2009-2026 (20 WAR in 2023 alone). They got no projection, and
their playing time went to others or to replacement level. Steamer, which assigns players to
teams itself, does not have this hole.

## Why

The dated roster lists a player only once a status event (activation, injured-list placement,
recall) follows his current roster entry. Judge's Yankees entry starts on 2022-12-20, when his
nine-year contract was signed; his first event after it was the 10-day injured list on
2023-04-28, and that is the first date he appears. Some players' roster records are missing
altogether: Valdez has no Astros entry in the API before 2025, in any roster view.

Tried and dropped: more snapshot dates (Judge is missing on every date until April 28), the
depth chart (`rosterType=depthChart` ignores the date and returns today's), and assigning
players to their last team unless a transaction shows them leaving (about half of those added
never played for the team: retirements and releases the API does not record).

## The fix

`bucco extract mlb-roster-gaps` (bucco.extract.mlb_roster_gaps) adds, for each season:

- players on a team's season 40-man (`rosterType=40Man&season=...`, no date) but not on any
  dated Opening Day roster, less those who joined the team after its Opening Day (selected,
  traded, claimed, signed to a major-league deal) or whose last move before it took them off a
  40-man (free agency, release, outright, designation, retirement, minor-league deal);
- players active in the team's first regular-season game (its boxscore) but on no dated roster:
  Valdez 2022-2023.

`stg_mlb__rosters` adds them to the dated rosters (status `A`), so the Opening Day status, the
preseason rosters and availability all see them.

| | Players (2009-2026) | Played for that team | WAR |
| --- | --- | --- | --- |
| Season 40-man, filtered by transactions | 94 | 97% | 61 |
| Active in the first game | 11 | 100% | 22 |

## Effect

`marcel_ml_il_sim` before refitting the learned models (recovered players at Marcel's playing
time): record RMSE 9.382 to 9.377 (2012-2026). 2023 is worse (10.23 to 10.46) because the
teams whose players came back underperformed: the Yankees with Judge go from 84.7 to 89.7
projected wins and won 82, the Astros with Valdez 90.7 to 93.7 (90), the Padres with Tatis
88.6 to 90.0 (82). The rosters are right either way.
