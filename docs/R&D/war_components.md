# Is all WAR worth the same? Position groups and components (2026-12-01)

The win line gives every projected WAR the same weight (about 1.25 wins per WAR). The hypothesis:
some WAR is worth more than other WAR, by position or by kind, and a model given the pieces would
find it. [war_to_wins.md](war_to_wins.md) found no stable difference between batting and pitching;
this splits further.

## What we tried

On `ml_il_sim`, team WAR (the mean over the injury draws) split two ways, each piece centered by
season. Both splits add back up to team WAR exactly:

- **Position groups**: batting WAR at C, infield (1B, 2B, 3B, SS), outfield and DH, from the lineup
  optimizer's allocations; starters (SP pool), relievers (RP pool) and the leverage credit.
- **Components**: hitting, baserunning (projected BsR per PA times allocated PA), fielding
  (defense at the position minus its positional adjustment, including switch costs and the DH age
  credit) and positional adjustment; SP, RP and leverage.

Target seasons 2014–2026 without 2020, each fitted on the full seasons before it (from 2012), with
the schedule adjustment on every prediction:

- **OLS**: a free weight on each piece.
- **Ridge**: weights shrunk toward the line's single slope; the shrinkage is chosen by leaving one
  training season out at a time.
- **Boosted trees** (depth 2, 150 rounds): fitted on the pieces, and fitted on the line's residual.

| Model | Wins RMSE | Seasons better than the line (of 12) |
| --- | --- | --- |
| One line (current) | **9.32** | |
| Ridge, components | 9.33 | 6 |
| Ridge, position groups | 9.35 | 8 |
| OLS, position groups | 9.58 | 5 |
| OLS, components | 9.63 | 4 |
| Line + trees on residual, position groups | 9.95 | 2 |
| Trees, position groups | 10.06 | 1 |
| Line + trees on residual, components | 10.12 | 2 |
| Trees, components | 10.25 | 2 |

## Findings

- **No gain.** The ridge's cross-validation picks infinite shrinkage, which is the line again, for
  the components in 11 of 12 seasons. For position groups it shrinks almost all the way: in 2026 the
  weights run 1.21–1.29 wins per WAR. Free weights cost about 0.3 wins; trees cost 0.6–0.9.
- **The full-sample weights hint at differences but do not hold up out of sample.** OLS on all 420
  team-seasons (2012–2026 without 2020), wins per WAR (± one standard error), against a line slope of 1.22:

  | Piece | Wins per WAR | Team sd (WAR) |
  | --- | --- | --- |
  | Hitting | 1.20 ± 0.15 | 4.11 |
  | Baserunning | 3.41 ± 1.01 | 0.48 |
  | Fielding | 0.71 ± 0.40 | 1.21 |
  | Positional | 2.11 ± 0.80 | 0.64 |
  | Starters | 0.82 ± 0.28 | 2.24 |
  | Relievers | 2.46 ± 1.06 | 0.95 |
  | Leverage | 1.47 ± 2.20 | 0.38 |

  By position group: C 1.49 ± 0.51, infield 0.89 ± 0.21, outfield 1.40 ± 0.23, DH 0.94 ± 0.52.

  The direction fits a story about reliability: projected fielding is discounted, and starters'
  WAR (FIP-based, so noisy) less than hitting. Relievers are worth more than FIP-based WAR credits,
  which fits leverage. Baserunning at 3.4 is two standard errors above the line and may stand in
  for something else (young, athletic rosters). With seven weights one such result is expected by
  chance, and none survives the walk-forward test.
- **Why the data cannot tell.** The pieces with the most different weights are the smallest:
  baserunning varies by 0.5 WAR across teams, leverage by 0.4, positional by 0.6. A 1-win-per-WAR
  error in their weight moves a team by half a win, against 6.4 wins of luck and about 7 wins of
  projection error. Hitting (sd 4.1 WAR) dominates the spread and sits on the line.
- Not adopted. If anything is worth following up, it is on the player side: whether projected
  fielding and starter WAR should be shrunk harder before they reach team WAR, and whether
  reliever leverage is under-credited. Both are tests of player projections against player
  outcomes, which have thousands of rows rather than 420.
