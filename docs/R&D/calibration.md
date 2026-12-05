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

## Teammate adjustment, offline: no gain (2026-12-04)

`scripts/eval_teammate_adjust.py`: each player's projected rate plus b x his teammates'
projected WAR (main projected team, without his own; centered), b fitted walk-forward on
earlier seasons' rate errors. Team wins: total projected WAR against actual wins, the slope
fitted on earlier seasons for baseline and adjusted alike (a simpler conversion than the
backtest's, so only the difference counts). Seasons 2015–26 scored.

| Adjusted side, teammate quality | b (per 600 PA / 150 IP per WAR) | Player rate RMSE | Team wins RMSE |
|---|---|---|---|
| none | | 1.8411 / 1.3796 | 9.498 |
| hitters, teammates' batting WAR | 0.021 | 1.8400 | 9.531 |
| hitters, teammates' total WAR | 0.020 | 1.8382 | 9.530 |
| pitchers, teammates' pitching WAR | 0.023 | 1.3777 | 9.497 |
| pitchers, teammates' total WAR | 0.015 | 1.3759 | 9.514 |

Players gain 0.1–0.3% and team wins get worse or tie. Once the wins per WAR slope is refitted,
a teammate adjustment mostly stretches one side's team WAR, which is the separate-slopes idea
war_to_wins.md rejected. For hitters it stretches the wrong side: team batting is the less
compressed (1.10 against pitching's 1.25), and the single wins slope (1.17) already stretches
it more than it needs. Not adopted. The team-shared error is real, but its fix has to come
through what differs between good and bad teams (playing time, how players are used), not a
stretch.

## Pitcher rate by part and by role: no gain (2026-12-05)

`pitchers.fit_and_save(rate_mode=...)`, scored with `scripts/eval_pitcher_inputs.py --variants
frontier parts role`. Parts: one model per FIP part (strikeout, walk, home-run, other runs per
9; they sum exactly to the target), summed. Role: separate models for starters (three-season
start share 0.5+) and the rest.

| | Frontier | Parts | Role |
|---|---|---|---|
| Rate RMSE 2012–26 | 0.760 | 0.759 | 0.764 |
| Rate RMSE 2016–26 | 0.785 | 0.785 | 0.789 |
| Innings RMSE 2016–26 | 36.115 | 36.106 | |
| Rate slope, starters / relievers | 0.98 / 0.89 | 1.00 / 0.86 | 0.97 / 0.85 |
| Last season's K rate in the error (t) | 2.1 | 1.7 | 3.7 |

(`scripts/calibrate_pitcher_rate.py frontier parts role`: slope of actual on predicted runs per
9, 2016–26.) Parts ties, role is worse in every window (half the data per model). parts_role
was stopped unfinished. Not adopted.

**The WAR-scale findings above were mostly role bookkeeping, not rate.** On the rate model's own
target the starters are calibrated (0.97–1.00) and strikeouts are a weak signal (t 2). Splitting
the WAR per inning error into its runs part and its replacement part (which follows the share
of games started; `scripts/split_pitcher_war_error.py`): starters' WAR slope 1.14 but runs slope
0.97. Good projected starters keep their rotation spots and earn the starter's replacement
credit; poor ones lose them. Higher-strikeout pitchers start more than projected (t 9.7), but the
role part's error is a third the size of the runs part's (sd 0.44 against 1.30 WAR per 150 IP).
Relievers are a little too spread on both scales (0.83–0.85).

**Lesson** (memory: ceiling check before fits): a t of 3–5 on about 6,000 pitcher-seasons is
under half a percent of error variance, so the most any fit could gain was a tie. Check the
lead on the model's own target and compute its ceiling before refitting.

## Batting ceiling checks: thin histories, platoons, swing path, no room (2026-12-05)

`scripts/ceiling_batting.py`, from the cached frontier projections, rate error per 600 PA
(hitters with 100+ PA), team wins scored walk-forward as in the teammate check (2015–26).

**Thin-history hitters.** Hitters with no MLB time the season before: slope 0.61 with
actual-PA weights, 0.45 with projected-PA weights (t −4.9). Best case, their projections
rescaled to that group's line fitted on earlier seasons: player rate RMSE 1.841 → 1.851
(+0.5%, actual PA weights; +0.3% projected), team wins 9.498 → 9.563. Worse. The slope is
selection, not over-confidence: only those with 100+ actual PA are scored, and a newcomer
projected to be poor gets 100 PA mostly when he hits, so the low end over-performs among the
scored. Shrinking every newcomer makes the projections of the ones who play worse.

**Platoon advantage.** Each team's share of plate appearances with the platoon advantage, from
Statcast (330 team-seasons 2016–26, sd 7 points, year-to-year r 0.66): with the *same
season's* share, which no forecast could know, it explains 0.3% of team batting WAR error
(+0.3 WAR per sd) and team wins RMSE goes 9.638 → 9.639. Players' rates already carry the
platoon use they had; how much more or less a team platoons does not show in its wins. A
platoon-aware lineup optimizer has no room.

**Swing path.** The bat-tracking columns not yet in the models (swing length, swing path tilt,
attack direction, contact depth; swing speed, fast-swing rate, squared-up rate and attack angle
already are, features.SC_ONLY), last season's averages against the rate error, 2025–26 (699
hitters): no t above 1.5, and out of sample (leave a season out) the rate RMSE gets 1.4% worse.

None is worth a refit.
