# Is depth under-credited? Backtest residuals against roster depth (2026-12-09)

Question: are the frontier's misses (actual − forecast wins) positive for teams with more depth?
Residuals are from the production backtest (`ml_il_sim_depth`, team-runs line, 2012–26 without
2020, RMSE 9.303). Depth measures come from the frontier's own Opening Day projections, with no
look-ahead, and are centred by season. Scripts: `docs/R&D/scripts/depth_resid.py`,
`depth_mech.py`, `org_robust.py`.

## Roster depth: no

**Residual wins per sd of each depth measure (420 team-seasons; t clustered by season)**

| Measure | Wins per sd | t | Seasons positive |
| --- | --- | --- | --- |
| Bench hitters: WAR/600 of the 40-man's 10th–14th hitters by projected PA | +0.23 | 0.5 | 5 of 14 |
| 40-man hitters beyond the top 9 projected above 0.5 WAR/600 | +0.18 | 0.5 | 10 of 14 |
| Rotation depth: WAR/150 of pitchers 6–8 by projected starts | +0.08 | 0.3 | 7 of 14 |
| Bullpen depth: WAR/60 of relievers 8–12 by projected innings | +0.08 | 0.2 | 7 of 14 |
| Minor-league pitching depth: top 10 organization pitchers, WAR/60 (as in depth credit) | −0.18 | −0.5 | 6 of 13 |
| **Minor-league hitting depth (`org_hit`): top 10 organization hitters, WAR/600** | **+1.21** | **2.3** | 9 of 13 |

The injured-list simulation and the pitching depth credit cover depth on the 40-man and in
the pitching pipeline: nothing is left there. Minor-league hitting depth is the exception. The
model has no equivalent of the pitching depth credit for it: hitter PA beyond the 40-man go to
replacement level at 0 WAR (`RESERVE_PA` = 0).

## `org_hit` is real, but it is not depth

* **Robust.** The organization's top 3, 5, 10, 20 or 40 hitters all give +1.1 to +1.2 wins
  per sd (t 2.2–2.9). It is stronger in 2019–26 (+1.9, t 2.5, 5 of 6 seasons) than in
  2012–18 (+0.6, t 0.8). It is uncorrelated with the forecast (0.07) and with
  minor-league pitching depth (−0.07). 2021 is missing: no 2020 minor-league season.
* **Depth explains little of it.** Hitters not on the Opening Day 40-man average 636 PA and
  1.0 WAR per team. `org_hit` predicts their WAR only weakly (+0.19 per sd, t 1.5). Holding
  fixed the WAR they actually produced, `org_hit` still predicts +1.0 wins per sd (t 2.1).
* **It shows up in pitching as much as batting.** Team WAR error (actual − projected) per sd
  of `org_hit`: batting +0.67 (t 1.7), pitching +0.72 (t 3.1). Minor-league hitters cannot
  make a team's pitchers beat their projections.

So `org_hit` marks organizations whose whole roster beats its projection. That matches the
team-shared compression in calibration.md and the staff effect (staff_effect.md). Candidate
mechanisms, not yet separated:
1. **Trade capital.** A deep farm system buys help at the deadline. Test: WAR from players
   acquired in-season from other organizations, batting and pitching, against `org_hit`.
2. **Organization quality.** Good scouting and player development show up both in the farm and
   in players beating their projections. Test: Opening Day players' WAR against projection,
   against `org_hit`.
3. **Young players.** Farm-rich teams carry more young hitters, whom the frontier
   under-projects (+1.1 runs per 600 for 25 and under; steamer_comparison.md). Test: `org_hit`
   with the 40-man's age mix held fixed.

**Ceiling:** in sample, one term on `org_hit` takes 9.303 to about 9.224. Walk-forward it
would be less, perhaps half. That is larger than any lead since DRS, so it is worth separating
the mechanisms before choosing a fix. A team-level term is a post-hoc layer, allowed only if
the effect cannot be placed in the player models.
