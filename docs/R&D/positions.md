# Learned positions: tried, kept unused (2026-11-28)

## The question

The lineup optimizer reads where a hitter can play from last season's games
(`lineup_optimizer.natives_from_games`): his most-played fielding position is the anchor (his
projected Def is taken to be there), and every position with 20+ games is one he "has played"
(no selection penalty there). Could a learned forecast of where he will play next season do
better?

## The model

`bucco.models.ml.positions` (`bucco fit-ml --targets positions`): for each hitter on an Opening
Day 40-man roster who played in one of the three seasons before, a tree classifier
(`core.walk_forward_proba`, from 2012, tuned on log loss) gives his share of next season's games
at C, 1B, 2B, 3B, SS, LF, CF, RF and DH. It is fitted on one row per player and position he
played, weighted by games there, so the probabilities are expected shares. Inputs: his share of
games at each position and games in each of the three seasons before, age, Marcel's positional
adjustment, Statcast fielding (from 2016), sprint speed and roster context (his rank among his
team's hitters and at his main position, how many share it and the gap to the best).

`load_marcel_data(ml_positions=True)` writes the predicted shares into the optimizer's
positions table as games out of 162 (`as_position_games`), so the predicted main position is
the anchor and every position with a share of 20/162 (12%) or more is one he plays; the
optimizer is unchanged.

## Player level

Hitters with 50+ games next season, 2012–2026 without 2020, weighted by games. Baseline: last
season's shares.

| | Learned | Last season |
| --- | --- | --- |
| Squared error of the nine shares | **0.165** | 0.203 |
| Same, positions pooled by adjustment (LF/RF, 2B/3B/CF) | **0.128** | 0.157 |
| Main fielding position right | **74.9%** | 74.5% |
| Main position right, pooled | **83.8%** | 82.8% |
| Share of games at positions counted as his | 87.6% | 83.5% |
| Positions counted as his | 1.84 | 1.62 |

The squared error is lower in all 14 seasons. Predicted shares are well calibrated (a predicted
20–40% share comes in at 28%; 80–100% at 90%), slightly low for small shares (5–10% predicted,
9% actual).

Most of the gain is on players who change: a quarter of games come from hitters whose main
position changes. On them the squared error falls from 0.59 to 0.40 and the model names the new
main position 18% of the time (28% pooled); on the rest it is slightly worse (0.084 against
0.071) and moves 6% of them off a main position that holds (4% pooled), so main-position
accuracy is nearly a wash. The common moves are hard: LF to RF and back (243 player-seasons,
called 4–21% of the time), CF to a corner, 2B to 3B. It is better at moves up and down the
spectrum with a reason in the inputs: 3B to 2B (36%), RF to CF (37%), LF to CF (33%), LF to 1B
(32%). DH share by age is slightly better than last season's (34 and over: 20.4% predicted,
19.0% last season, 23.3% actual).

At a share cut that keeps as many positions per player as last season's 20 games, it covers
only about a point more of next season's games; the gain at the default cut comes mostly from
listing more positions.

## Through the optimizer

The optimizer run once per season without injury draws (`marcel_ml_il_sim`'s inputs), its PA by
position against each hitter's actual PA by position (games share times PA), 2012–2026:

| | Last season's positions | Learned |
| --- | --- | --- |
| Actual PA matched at the right position | 61.3% | **62.3%** |
| Same, pooled | 66.6% | **67.2%** |
| Main position matches (PA-weighted) | 70.7% | **71.4%** |

Better in 9 of 14 seasons (one tied); the largest gain is 2021 (54.9% to 60.2%), after the short
2020 season.

## Forecast

`marcel_ml_il_sim` with `ml_positions` (backtest 2012–2026; `bucco evaluate` from 2016):

| | Record RMSE | Typical miss | WAR per 600 | PA | PA in WAR | Team batting WAR |
| --- | --- | --- | --- | --- | --- | --- |
| Last season's positions | 9.386 | 7.51 | 1.82 | 81.48 | 0.23 | 6.40 |
| Learned | 9.390 | 7.53 | 1.82 | 81.54 | 0.24 | 6.40 |

Better in 5 of 14 seasons (t +0.2); with the learned fielding as well, 9.390. The 2027 forecast
moves 0.13 wins per team on average (most: CHC −0.7).

## Findings

- A better forecast of where players play, but it hardly changes what the optimizer does with
  them: a moved anchor or an extra position changes a player's defensive value by a few runs at
  most, and the optimizer already moves players between positions with the fitted switch costs.
  Team WAR and the record do not improve; playing time gets slightly worse.
- Kept unused (`ml_positions` off). Worth retrying if the optimizer starts to use positions more
  directly (for example a prior toward the predicted shares), or with inputs that see moves
  coming (teams' depth charts, spring position news, a new signing at his position).
