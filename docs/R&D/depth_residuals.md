# Is depth under-credited? Backtest residuals against roster depth (2026-12-09)

**Status: depth is fully credited. The `org_hit` link below is most likely chance; its
"organization quality" reading is retracted (see the last section). Don't build on it.**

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

So `org_hit` marks organizations whose rosters beat their projections. That matches the
team-shared compression in calibration.md and the staff effect (staff_effect.md).

## Which mechanism (2026-12-09)

Each team's actual WAR, batting and pitching separately, was split into parts and each part
regressed on `org_hit` (390 team-seasons, 2012–26 without 2020–21, season-clustered t;
`docs/R&D/scripts/org_mech.py`). The parts:

* Opening Day 40-man players' rate against projection: actual time × (actual − projected WAR
  rate). Split into 25-and-under and 26+, and re-weighted by projected time to remove in-season
  selection.
* Their playing time against projection: (actual − projected time) × projected rate.
* Call-ups from the team's own minor-league depth.
* Everyone else who joined: trades, waivers, free agents.

**Team WAR per sd of `org_hit`, by part**

| Part | Batting | Pitching |
| --- | --- | --- |
| Opening Day players, 26+, rate vs projection | **+0.47 (t 1.5)** | **+0.49 (t 2.5)** |
| ... re-weighted by projected time | +0.43 (t 1.4) | +0.45 (t 3.0) |
| Opening Day players, 25 and under, rate vs projection | −0.03 (t −0.2) | +0.05 (t 0.6) |
| Opening Day players, playing time vs projection | +0.01 (t 0.1) | +0.13 (t 1.6) |
| Own call-ups | +0.26 (t 2.2) | +0.09 (t 1.6) |
| Acquired in-season | −0.08 (t −1.1) | +0.01 (t 0.2) |

**Residual wins per sd of `org_hit`, adding controls one at a time** (alone: +1.21, t 2.3)

| Control | `org_hit` coefficient |
| --- | --- |
| Acquired WAR | +1.29 (t 2.8) |
| Call-up WAR | +0.84 (t 1.9) |
| Young players' share of projected time | +1.17 (t 2.1) |
| Young Opening Day players' rate vs projection | +1.18 (t 2.0) |
| **Older Opening Day players' rate vs projection** | **+0.21 (t 0.6)** |

1. **Trade capital: rejected.** Farm-rich teams get no more WAR from acquisitions. They give
   acquired players fewer PA (−50 per sd, t −2.1) and fewer innings (−11, t −2.4), playing
   their own call-ups instead.
2. **Young players: rejected.** Farm-rich teams do not carry more young players (share of
   projected time +0.003 per sd), their young players do not beat projections, and holding
   either fixed leaves the effect.
3. **Organization quality: supported, through veterans.** Players 26 and older on the Opening
   Day roster beat their projected rates, in batting and in pitching. Held fixed, they absorb
   about 80% of the effect (+1.21 to +0.21). Re-weighting by projected time barely changes
   them, so it is real performance per PA and inning, not struggling veterans benched sooner.
   Call-ups (real depth) are the remaining part, mostly batting (+0.26 WAR).
4. **Not a few teams, not last season.** Dropping any one team moves the effect by at most 0.2
   wins per sd. Last season's outperformance or miss adds nothing and leaves it unchanged.
   `org_hit` correlates only 0.28 with itself year to year. It is all in 2019–26: Opening Day
   rates batting +0.86 (t 2.3), pitching +0.82 (t 3.2); 2012–18 about 0.

**Reading.** Organizations whose minor-league hitters project well (by our off-roster rates)
also get more from their established players than we project, since 2019. That fits player
development: pitch design and swing changes, the era of team "pitching labs". A strong farm
system is a visible trace of it. Why minor-league *hitting* depth marks it and minor-league
pitching depth does not is open.

**What a fix would be (withdrawn, see the retraction below).** A team-context input in the player rate models: the player's Opening
Day organization's minor-league hitting depth, for hitters and pitchers. It is a per-player
input the trees can use, so it is not a post-hoc layer. Two cautions from the staff inputs:
`org_hit` is built from the learned models' off-roster rates, so it needs a rebuildable source
(no frozen first stage); a projection-free version from minor-league stats (the organization's
hitters' rates against level and age) avoids that. Ceiling: about 0.08 wins in sample, less
walk-forward.

## Retraction: not organization quality, most likely chance (2026-12-09)

Raised by the user: minor-league hitting projections should not predict a team's major-league
pitching. If organizations really differed in quality, team identity would carry it.
`docs/R&D/scripts/team_fe.py`:

| Test (production residuals, 2012–26) | Result |
| --- | --- |
| Team's mean past miss (walk-forward) predicting this miss | +0.04 wins per win (t 0.4); 2019–26 +0.14 (t 0.6) |
| 30 team dummies, in sample | adj R² −0.005, F p 0.57 |
| Last season's `org_hit` predicting this miss | +0.39 (t 0.8); 2019–26 −0.41 (t −0.6) |
| `org_hit`, shuffled within season (2,000 draws) | p 0.015 for this one test |

* **The models have no team dummies.** Only roster context, where a player stands on his own
  team. Dummies would not help: team identity explains no more of the misses than chance. That
  agrees with the earlier lagged wins error test (corr +0.06 year to year).
* **The organization-quality reading fails.** A lasting trait would make past misses and last
  season's `org_hit` predictive. Neither is.
* **The `org_hit` link is likely chance.** p 0.015 alone, but it was one of six depth measures
  (about p 0.09 for the best of six), then sliced by era and by part.
* **The "veterans absorb 80%" step was close to automatic.** Opening Day veterans' rate error
  is the largest part of team error (sd 4.4 batting, 2.9 pitching WAR). Any team variable that
  happens to correlate with the misses shows up mostly there. It was not evidence of a mechanism.

No fix to build. The general point stands: depth on the 40-man and in the minor-league
pitchers is already credited, and team identity leaves nothing to capture.
