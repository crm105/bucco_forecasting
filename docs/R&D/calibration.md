# Calibration of extremes (2026-12-04)

Projected team WAR is worth about 1.17 wins per WAR in the backtest: projections are too close
to average for teams. This checks where, from the frontier's cached walk-forward projections
(ml_il_sim_depth, staff inputs, 2012–26 seasons scored) against actual park-neutral WAR, with
`scripts/diagnose_calibration.py`. Slopes are actual on projected, centered by season: 1 is
calibrated, above 1 the projections are too compressed.

## Players are calibrated; teams are not

| | Batting | Pitching |
|---|---|---|
| Team WAR, actual on projected (420 team-seasons) | 1.10 (t vs 1 +1.5) | 1.25 (+3.5) |
| Player rate, weighted by actual time | 0.90 (−5.2) | 1.00 (+0.2) |
| Player rate, weighted by projected time | 1.01 (+0.5) | 1.10 (+4.3) |
| Player playing time, actual on projected | 0.95 (−5.1) | 0.97 (−3.3) |

Players' rates are about right across the range, by tenths of the projection too. The
batting 0.90 is selection: hitters who start well get more time, which tilts actual-time
weights toward over-performers (1.01 with projected-time weights).

**The compression is shared within teams.** Each team's average player rate error, weighted
by projected playing time (no in-season selection), rises with the team's projected WAR:

| Projected team | Batting, WAR per 600 PA | Pitching, WAR per 150 IP |
|---|---|---|
| Bottom third | −0.15 | −0.20 |
| Middle third | +0.03 | −0.01 |
| Top third | +0.12 | +0.21 |
| Slope per projected team WAR | +0.024 (t 3.4) | +0.055 (t 7.3) |

Over a season that is roughly ±1.5 WAR of batting and ±2 WAR of pitching between the top and
bottom thirds: the same player projection comes true higher on a good team and lower on a bad
one. A player-level fit cannot see it: across all players a team's quality is unrelated to his
own projection, so the player slope stays at 1. The staff inputs already in the pitcher models
(org_error, staff_ip) do not absorb it.

Candidate causes, not yet separated: good organizations' private information (they keep and
acquire the players they know to be better than their numbers), how they use players
(platoons, bullpen roles, rest), development and coaching, and bad teams leaving struggling
players in place for want of alternatives.

## Within players: misweighting, not compression

* Pitchers: starters are too compressed (slope 1.12, t +3.9), relievers too spread (0.75,
  −6.6). At a fixed projection, last season's strikeout rate (+0.09 WAR per 150 IP per sd,
  t 5.3), walk rate (−0.07, t −4.2) and starter share (+0.06, t 3.2) still predict the error:
  the rate model under-uses strikeouts and walks. Home-run rate does not.
* Hitters: no MLB time last season 0.61 (−4.2) and part-timers 0.70 (−7.0): projections for
  thin histories are too extreme. No stat of last season predicts the error beyond the
  projection (baserunning t 1.9, fielding 1.4).
* Playing time: pitchers projected worse pitch more than projected (+5.6 IP in the bottom
  fifth, +0.2 in the top; t −4.3), so actual innings spread team quality less than projected
  (actual-time team pitching on projected, 0.82).

## Next

1. The team-shared error: a teammate-quality input (the projected WAR of the rest of the
   roster) in the hitter and pitcher rate models is the model-level fix; test it against the
   alternative of a team-level layer, which is defensible here because a single player's model
   cannot see his teammates otherwise.
2. Pitcher rates: strikeout and walk components (see pitcher_components.md), starter/reliever
   handling.
3. Thin-history hitters: shrink harder (prospects and part-timers).
