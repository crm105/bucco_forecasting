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

## Findings

- Reconciled hitters tie the optimizer on wins and are better on hitter playing time (value-weighted
  PA error 0.24 to 0.22) with a simpler model: hitters play where the position model predicts and
  the learned fielding is credited there.
- Reconciled pitchers are worse in 12 of 14 seasons (+0.03 wins) although their innings are closer
  pitcher by pitcher: the flat 5.1 innings per start split is crude, and the staff optimizer's
  shift of innings toward the best arms within a team's total matches team pitching value better.
  A better rotation split (the learned innings by role, or each pitcher's own innings per start)
  is the next thing to try.
- Kept as an option, not adopted.
