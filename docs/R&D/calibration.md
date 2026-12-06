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

## Rate models trained on everyone who played: adopted (2026-12-05)

The hitter offense and pitcher rate models were fitted, and scored, only on players with 100+
PA or 30+ innings in the season being predicted. That cut is on the outcome: players who start
badly lose their jobs and fall under it, so the models learned what fringe players do *given
that they kept their jobs*. Grouped by projected PA before the season (2012–26, everyone who
batted, weighted by PA), hitters projected for 50–100 PA hit 4.0 runs per 600 worse than
projected, and 100–200 PA 2.4 worse; pitchers projected under 20 innings were 0.14 runs per 9
worse.

Variant (scripts/eval_train_all_pa.py): the same inputs and grid, trained on everyone with MLB
playing time that season, weighted by it as before (the PA or innings weight is the inverse
of a rate's noise variance, so a 5 PA season counts 1/120 of a regular's). Training on everyone
crosses 10,000 rows, where HistGradientBoosting turns on early stopping by itself; the rate fits
now run without it (core.fit `early_stopping`), which the cut fits never reached anyway.

Change in RMSE (centered by season, weighted by actual playing time), groups by playing time
known before the season:

| Group | Hitters | Pitchers |
|---|---|---|
| Projected 350+ PA / 110+ IP | −0.10% | −0.94% |
| Projected 200+ PA / 50+ IP | −0.10% | −0.36% |
| Projected under 200 PA / 50 IP | −0.79% | +0.23% |
| Last season 350+ PA / 110+ IP | +0.08% | −1.39% |
| Last season under 200 PA / 50 IP | −0.76% | −0.51% |
| Everyone who played | −0.30% | −0.41% |
| *Actual 100+ PA / 30+ IP (the old score)* | *+0.46%* | *+1.05%* |

Hitters' mean error by projected PA closes to about 0 in every group (50–100: −4.0 to −0.8;
100–200: −2.4 to −0.1; 500+: +1.2 to +0.1); pitchers' too. The old score is the one that gets
worse, entirely from players projected as fringe who reached the cut anyway (hitters projected
under 200 PA with 100+ actual: +1.29%): many got there by playing well, which a projection made
before the season cannot know. The cut score keeps players by their outcome and so favors a
model fitted on the same cut; `bucco fit-ml` now reports everyone who played first and the cut
second.

The production refit reused the experiment's walk-forward predictions for seasons whose tuning
fits stayed at or under 10,000 rows (hitters before 2024, pitchers before 2023), where early
stopping was off in effect; the experiment's tuning ran in worker processes that did not see
its patch, so the later seasons were refitted with early stopping off throughout. The clean
refit, everyone who played (2012–26): offense 18.212 → 18.155 runs per 600 PA (2022–26: 17.951 →
17.888); pitcher rate 0.986 → 0.979 runs per 9 (2022–26: 1.017 → 1.011). The old cut: offense
16.115 → 16.191, pitcher rate 0.760 → 0.765. The PA model, fed the new offense predictions,
146.00 → 145.74.

Team backtest (ml_il_sim_depth, 420 team-seasons): RMSE 9.37 → 9.35, MAE 7.45, bias 0, 80%
coverage 0.79. The 2027 Pirates: 82.4 → 83.2 wins, 10th → 9th.

Open: the PA and innings models fit more than 10,000 roster rows, so they already use early
stopping; whether turning it off helps them is a separate question.

## Where the pitcher rate error is: noise, and an even spread (2026-12-06)

`scripts/split_rate_error.py` splits the frontier rate model's squared error (production walk-forward predictions, runs per 9, centered by season, innings-weighted, 30+ IP, 2016–26 without 2020) into two parts:
- **Sampling noise:** the chance variation of a FIP-based runs per 9 over a pitcher's batters faced, even with his talent known. It is computed from the league's strikeout, walk plus hit-batter and home-run rates per batter faced: about 28.5 / IP, ±0.44 runs per 9 at 150 innings and ±0.69 at 60. It leaves out the target's other part, so it understates the noise a little. Home runs, weighted 13, are about three-quarters of it.
- **Excess:** everything else, talent-estimation error plus real change in talent (aging, injury, new pitches, roles). This is the only part model work can reduce.

| Group | Pitcher-seasons | Share of IP | RMSE | MSE | Noise | Excess | Bias (actual − predicted) |
|---|---|---|---|---|---|---|---|
| All | 4,648 | 100% | 0.791 | 0.626 | 0.355 | **0.270** | 0.000 |
| Starters | 2,405 | 66% | 0.743 | 0.553 | 0.278 | 0.275 | −0.048 |
| Relievers | 2,243 | 34% | 0.877 | 0.769 | 0.508 | 0.261 | +0.094 |
| Age 25 and under | 975 | 20% | 0.836 | 0.699 | 0.366 | 0.333 | +0.060 |
| 26–29 | 1,948 | 42% | 0.782 | 0.612 | 0.357 | 0.255 | 0.000 |
| 30–33 | 1,221 | 26% | 0.775 | 0.601 | 0.354 | 0.247 | −0.016 |
| 34 and over | 504 | 12% | 0.776 | 0.602 | 0.335 | 0.267 | −0.071 |
| 0–100 prior MLB IP | 1,893 | 31% | 0.885 | 0.783 | 0.462 | 0.321 | +0.075 |
| 101–300 | 1,840 | 37% | 0.801 | 0.642 | 0.379 | 0.262 | +0.015 |
| Over 300 | 914 | 32% | 0.671 | 0.450 | 0.222 | 0.229 | −0.091 |
| No IL days last season | 3,015 | 62% | 0.807 | 0.651 | 0.372 | 0.279 | +0.013 |
| 1–59 IL days | 913 | 22% | 0.766 | 0.587 | 0.318 | 0.269 | −0.041 |
| 60+ IL days | 720 | 16% | 0.762 | 0.581 | 0.342 | 0.238 | +0.003 |
| 120+ IL days | 335 | 7% | 0.791 | 0.625 | 0.363 | 0.262 | −0.033 |
| Fastball down 1+ mph (last vs two back) | 477 | 11% | 0.797 | 0.635 | 0.331 | 0.304 | −0.055 |
| Fastball within 1 mph | 1,871 | 43% | 0.755 | 0.569 | 0.334 | 0.236 | −0.030 |
| Fastball up 1+ mph | 444 | 10% | 0.774 | 0.599 | 0.346 | 0.253 | +0.056 |

- **The excess is spread evenly.** Every group sits between 0.23 and 0.33, so no observable group holds a pocket of error that injury or aging inputs could target. Relievers' larger RMSE is all noise (fewer batters).
- **Thin history is the one clear pocket.** Pitchers 25 and under and those with 0–100 prior MLB IP have about 0.1 more excess per inning than veterans (0.32–0.33 vs 0.23). Better information on young and thin-history pitchers would pay there, yet stuff grades (versions 1–2, parts) and minor-league Statcast have not delivered it.
- **Injury history is not where the misses are.** Pitchers with 60+ or 120+ IL days the season before have average or below-average excess and no bias, given that they pitched 30+ innings. The rate model already has injured-list days and stints. Injury mostly costs playing time, which the innings model and injury simulation handle.
- **Biases are small and partly selection.** They range from about ±0.05 to ±0.09 runs per 9; squared, 0.003–0.008, against an excess of 0.27. Selection on the 30+ IP window flatters relievers and the young: those who reached 30 innings did so partly by pitching well. Veterans (over 300 prior IP, 34 and over) and fastballs down 1+ mph come in worse than projected, and fastballs up better. These point the same way as aging and velocity trend, but are small.

So for this target the improvable error is mostly real change and estimation error spread across all pitchers. The concentrated part is thin history. Aging and velocity-trend biases are worth at most a few thousandths of MSE.
