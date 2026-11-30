# Reconciled playing time (2026-11-29)

## The question

The lineup and staff optimizers decide playing time by maximizing team runs. The learned models
predict hitter PA, pitcher innings and hitters' positions better than the optimizers allocate
them (docs/R&D/ml_playing_time.md, docs/R&D/positions.md: the optimizer placed hitters worse than
last season's positions, 71% against 75% main position right). Could a layer that only makes teams
add up, and credits value where players are predicted to play, replace the optimizers?

## The layer

`bucco.models.reconcile`; `playing_time="reconciled"` and/or `pitcher_playing_time="reconciled"`
in `load_marcel_data`, with or without the injury simulation (`injury_sim.simulate_season`
reconciles in each draw instead of optimizing). No input model is refitted.

- **Hitters**: learned PA (or drawn capacity) x predicted position shares; positions over their
  slot scaled down in proportion; the PA taken given back at the player's other predicted
  positions with room, then DH (`spill_over`); the rest of each slot to replacement level. Value:
  offense + replacement credit + positional adjustment at the position + his own fielding, no
  switch costs (players teams move keep their fielding relative to the new position), with the
  optimizer's catcher assumptions.
- **Pitchers**: learned innings split into rotation and bullpen by projected starts x 5.1 innings
  per start (830 rotation innings over 162 starts); each pool scaled down to 830 / 620 if over,
  the rest to replacement level; value with the staff optimizer's replacement levels and role
  adjustment; leverage unchanged.

Without the spill, 380-530 PA a team were cut at full positions while about 1,000 went to
replacement level elsewhere (record 9.49 / 9.48; with it 9.45 / 9.43).

## Results

Record RMSE (wins), against `marcel_ml_il_sim` (learned fielding and positions, both optimizers,
injury draws):

| Model | Hitters | Pitchers | 2012-26 | Better | t | 2022-26 | Better |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `marcel_ml_il_sim` | optimizer | optimizer | 9.396 | | | 9.628 | |
| `marcel_ml_hitter_pa` | as given | optimizer | 9.395 | 7 of 14 | +0.1 | 9.573 | 4 of 5 |
| reconciled hitters, injury draws | reconciled | optimizer | 9.406 | 7 of 14 | +0.2 | 9.626 | 3 of 5 |
| reconciled pitchers, injury draws | optimizer | reconciled | 9.425 | 2 of 14 | +1.8 | 9.653 | 1 of 5 |
| both reconciled, injury draws | reconciled | reconciled | 9.434 | 6 of 14 | +1.4 | 9.648 | 3 of 5 |
| both reconciled, no draws | reconciled | reconciled | 9.452 | 6 of 14 | +1.6 | 9.639 | 4 of 5 |
| both as given | as given | as given | 9.481 | 6 of 14 | +1.2 | 9.643 | 4 of 5 |

`bucco evaluate` from 2016:

| | Hitter PA (bias) | PA in WAR | Pitcher IP | Team batting | Team pitching | Team total |
| --- | --- | --- | --- | --- | --- | --- |
| `marcel_ml_il_sim` | 81.53 (-9.4) | 0.24 | 20.69 | 6.39 | 4.71 | 9.04 |
| `marcel_ml_hitter_pa` | 79.77 (-5.7) | 0.24 | 20.77 | 6.35 | 4.69 | 8.97 |
| both reconciled, no draws | **79.74** (-5.8) | **0.22** | **20.38** | 6.39 | 4.72 | 9.01 |
| both reconciled, injury draws | 80.00 (-6.4) | **0.22** | 20.43 | 6.42 | 4.74 | 9.09 |

## A better pitcher rule (2026-11-29)

Compared with the staff optimizer, the first rule left rotations short: some teams' predicted
rotation innings ran over 830 and were cut, others fell short and went to replacement level
(rotation 789-806 innings a team against the optimizer's 817-830), and the optimizer also moved
about 55 innings a team toward its better pitchers (correlation with rate 0.3-0.45). Variants,
with reconciled hitters and no injury draws (record RMSE):

| Pitcher rule | 2012-19 | 2021-26 | 2012-26 | Better than the staff optimizer, 12-19 / 21-26 |
| --- | --- | --- | --- | --- |
| Staff optimizer | **8.910** | 10.075 | 9.427 | |
| First rule | 8.952 | 10.081 | 9.452 | 1 of 8 / 3 of 6 |
| **+ spill: cut innings to the other pool** (kept) | 8.916 | 10.048 | 9.418 | 3 of 8 / 5 of 6 |
| + spill, tilt 0.1 toward better pitchers | 8.912 | 10.041 | 9.412 | 3 of 8 / 5 of 6 |
| + spill, tilt 0.2 | 8.917 | 10.029 | 9.410 | 4 of 8 / 5 of 6 |
| + spill, swingmen fill short rotations | 8.939 | 10.061 | 9.436 | 2 of 8 / 4 of 6 |

The tilt (innings x exp(tilt x runs per 9 above the team's mean), team total kept) was to be
chosen on 2012-2019; 0.1 won there by 0.004, which is noise, so it stays off (`TILT`). Spill is on
(`PITCHER_SPILL`), with no setting to tune.

## Adopted as the frontier (2026-11-29)

`marcel_ml_il_sim` now reconciles both sides in each injury draw (with spill). Against the same
model with both optimizers:

| | Both optimizers | Both reconciled |
| --- | --- | --- |
| Record RMSE 2012-26 | 9.396 | 9.410 (7 of 14 better, t +0.35) |
| 2012-19 / 2021-26 | 8.869 / 10.057 | 8.892 / 10.060 |
| Hitter PA (bias), PA in WAR | 81.53 (-9.4), 0.24 | **80.00** (-6.4), **0.22** |
| Pitcher IP (bias), IP in WAR | 20.69 (-2.3), 0.23 | **20.43** (-1.7), **0.22** |
| Team batting / pitching WAR | 6.39 / 4.71 | 6.42 / 4.70 |
| 2027 Pirates | 81.7 (12th) | 81.5 (9th) |

A tie on wins, better playing time on both sides, and one rule for both. The outlook values free
agents by reconciling too (`scenario.compare_lineups(options={"reconcile": True})`): a signing
now mostly takes replacement-level PA, since teammates keep their learned PA.

## Findings

- Reconciled hitters tie the optimizer on wins and are better on hitter playing time (value-weighted
  PA error 0.24 to 0.22) with a simpler model: hitters play where the position model predicts and
  the learned fielding is credited there.
- Reconciled pitchers under the first rule were worse in 12 of 14 seasons (+0.03 wins), from
  innings cut at over-full rotations and lost. With the spill rule they beat the staff optimizer
  without injury draws (9.418 against 9.427) and tie it with them.
- First kept as an option; adopted with the spill rule (above).

## Position slivers (2026-11-29): kept

The position model gives every hitter small shares (0.5-3%) at positions he does not play, and
the spill gives a full position's cut PA to any position he has a share at, so about 9-10% of all
PA (550-600 a team, about 120 of them at DH) land at positions with a predicted share under 5%
(Oneil Cruz at first base, Spencer Horwitz at second). Dropping shares under 5% and rescaling
(`MIN_SHARE = 0.05`, so the spill only reaches positions above it, then DH): record RMSE 9.395
to 9.431 (1 of 8 seasons better to 2019, 4 of 6 from 2021; 2021-26 unchanged at 10.022). The
small shares stand in for the fill-in moves teams do make. `MIN_SHARE` stays 0.
