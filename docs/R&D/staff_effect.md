# Staff effect: pitchers do better on better-projected staffs

Status: open research question, worth a deeper study outside the forecast, and an R&D
objective for the forecast (below): capture the staff effect again without a frozen first stage.
The staff inputs that carried it (2026-12-04 to 2026-12-08) were removed from production.

## R&D objective: the staff effect without a frozen first stage (2026-12-08)

**Why the inputs went.** The production pitcher model took `org_err9` (the organization's error
last season), `staff_ip9` (teammates' projected rate, weighted by projected innings) and
`team_move`. Both projection-based inputs read a first stage frozen once on 2026-12-03/04
(`staff_first_stage*.parquet`, gitignored), because the model that consumes them also makes the
projections. That snapshot came from an older pitcher model, missed 42 of 666 pitchers on 2027
Opening Day rosters, and could not be rebuilt: deleting it silently regenerated it from the
current predictions, changing production inputs.

**What removing them cost (2026-12-08).** Same fit without the two groups, everything else equal:

| | with staff inputs | without |
| --- | --- | --- |
| Pitcher rate RMSE, 2012-26 (everyone who played) | 0.9790 | 0.9790 |
| Pitcher innings RMSE, 2012-26 / 2022-26 | 37.68 / 35.73 | 37.72 / 35.94 |
| Wins RMSE, 2012-26 (no 2020), 50 injury draws | 9.338 | 9.366 |

Without them, wins were worse in 9 of 14 seasons, including all of 2023-26. Small but
consistent: the effect is real, so the objective is to recover about 0.03 wins with inputs that
rebuild from code.

**Candidate approaches, not run:**
1. *Stacked calibration on the no-staff model.* Build org error and teammate quality from the
   base model's own out-of-sample predictions (no circularity: the base never sees them) and fit
   a small walk-forward linear correction to each pitcher's rate residual, with terms interacted
   by team_move (acquired +0.77 vs returning +0.37 in the decomposition). Allowed under the
   post-hoc exception (an effect per-pitcher trees see as row noise). Unlike the rejected
   `org_effect`, it works per pitcher, not as a team-level shift. Cheapest: reuses the no-staff
   fit. Start here, with a ceiling check on rate residuals.
2. *Projection-free inputs.* Organization error and teammate quality against each pitcher's
   shrunk three-season rate (`marts.ml_pitcher_shrunk`) instead of learned projections: plain dbt
   features. Noisier (the baseline's own aging and regression misses leak in).
3. *Sequential self-feeding fit.* Fit seasons in order: season t's org error from the
   production model's own t-1 predictions, teammate quality from a quick no-staff pass. Exact and
   rebuildable, about twice the fit time.
4. *Usage half (separate track).* About half the team-level link is who gets the innings. Draw
   pitcher rates around their projections in the injury simulation and let the staff optimizer
   move innings toward pitchers who are pitching well.

Bar for adoption: recover most of the 0.028-win gap with no frozen artifact.

## What we found (2026-12-03/04)

- **Compression.** Using actual innings, our pitcher rates are calibrated per pitcher (slope 1.01)
  but compressed per team (slope of actual on projected team pitching 1.66; Steamer 1.22).
- **Shared effect.** Holding a pitcher's own projection fixed, his teammates' projected rate
  predicts his actual rate. Coefficients: ours +0.57 (se 0.08), Steamer's +0.30.
  - The effect is strongest for pitchers new to the team: acquired +0.77, no MLB innings last
    season +0.83, returning +0.37.
  - Source: `scripts/decompose_pitching_compression.py`.
- **Persistence.** A team's pitching error carries into the next season (corr 0.29), and only the
  previous season matters.
  - It carries over to acquired arms and to pitchers with no MLB innings last season, while a
    pitcher's own error barely persists (corr 0.06).
  - This contradicts a FanGraphs finding that ZiPS team errors don't persist (r² ≤ 0.02, all
    projections, not pitching staffs).
- **Who ends up pitching.** Teammates weighted by actual innings carry the signal. Those weighted
  by preseason roster and past innings carry much less: with both in, +0.87 and −0.47.
  - Weighting by projected innings (`staff_ip`) gets part of the way: +0.28, against +0.20 for
    the past-innings weighting.
- **Pitching only.** Hitters, measured the same way (frontier out-of-sample projections, actual
  playing time, 2012–26), don't show it:

  | | Hitting | Pitching |
  |---|---|---|
  | Next-season correlation of team error | +0.04 | +0.24 |
  | Held-out RMSE using last season's error (wins) | 4.96 → 4.97 | 4.11 → 4.01 |
  | Team slope | 1.12 | 1.44 |
  | Teammates coefficient, per player | +0.17 (se 0.06) | +0.49 (se 0.07) |

  - Hitters have a smaller within-season teammate effect that doesn't persist.
  - Anything common to both (data, park adjustment, run scoring) is unlikely to be the cause.
    That points to something specific to pitching: development, coaching, catching or usage.
- **Not trades.** In the actual-innings metric, in-season arrivals throw 10% of innings and
  carry about 12% of the error variance. Stayers carry 81%. Source:
  `scripts/diagnose_trade_flow.py`.
- **Adopted in the forecast (2026-12-04).** The production pitcher fit
  (`pitchers.PRODUCTION_EXTRA`) is `org_error` plus `staff_ip`: last season's team error and
  teammates weighted by projected innings. Full-model backtest, 2012–26:

  | | Before | After |
  |---|---|---|
  | Team pitching WAR RMSE | 4.613 | 4.589 |
  | Team pitching slope | 1.27 | 1.16 |
  | Total team WAR RMSE | 8.516 | 8.440 |
  | Wins RMSE (a tie, 8 of 14 seasons better) | 9.361 | 9.365 |

  Player level tied. What-if placements get the new team's staff context (`staff.placed`).
- **Model inputs close little of it.** Feeding last season's team error and the teammates measure
  to the rate model cuts the team slope from 1.44 to 1.32 and team RMSE from 4.14 to 4.11 wins.
  - Afterwards the inputs leave almost no per-pitcher signal, yet the actual-innings teammates
    coefficient is still +0.32.

## Outside literature

- Gould & Winter (2007, IZA DP 3096; CEPR DP 6527), 1970–2003 data:
  - A pitcher's output rises with his staff's pitching quality and is unaffected by the team's
    hitting; it survives player fixed effects.
  - They read it as effort complementarity among workers who produce the same output.
- Public projection systems (PECOTA, ZiPS) are built on player history and park adjustments. We
  found no published organization, coaching or teammate term (Steamer not checked).
- Commentary on teams beating their pitching projections (for example the Guardians' 2024
  bullpen) is common, but it's anecdotal or put down to bullpen noise.

## Questions for a deeper study

1. **Mechanism.** Which explains it best: coaching and development (pitch design, usage), team
   defense and catching beyond what FIP removes, park residuals, effort complementarity
   (Gould–Winter), or the organization choosing whom to pitch (allocation skill)?
2. **Coaching changes.** Does the effect follow pitching coaches and front offices? Does the team
   error move when the pitching coach or the head of pitching development changes?
3. **Before and after a move.** Do pitchers who change teams pick up the new organization's
   effect? Compare the season before and after a trade, matched to non-movers.
4. **Allocation or performance?** How much is the organization choosing whom to pitch (the
   actual-innings result) and how much is pitchers doing better?
5. **Over time.** Is it growing since about 2015 with pitching labs, and are some organizations
   persistently ahead?
6. **Hitters.** Does a hitting version exist? Gould–Winter found hitters' output falls with
   their team's pitching quality.

The work needs data we don't have: coaching staff histories and in-season transaction dates.

## Planned study: primary-catcher injuries (difference-in-differences)

The question is whether part of the staff effect is the catcher. When a team's main catcher goes
on the injured list mid-season, his staff loses him and nothing else changes. Do that staff's
pitchers do worse than their own pre-injury level, relative to other staffs over the same dates?

**Data on hand.**
- Pitch-level Statcast, 2015–26 less 2020 (`data/cache/savant/pitches/`): every pitch has the
  catcher (`fielder_2`), pitcher, game, date, location, count, call and run value.
- Injured-list transactions with effective dates (`staging.stg_mlb__il_transactions`).
  `list_days` is the list type (7, 10 or 60), not the actual absence.
- Scale: 96 injured-list placements between May and August of a team's primary catcher (most
  pitches caught that season; he catches 56% of the team's pitches on average).

**Events.** Each event is a team-season whose primary catcher goes on the injured list between
May 1 and August 31.
- Measure his actual absence from the pitch data: from his last pitch caught before the
  placement to his first after. Keep absences of 14+ days.
- Require at least 30 days with him as the main catcher before the injury (he caught 60%+ of the
  team's pitches in that window).
- Drop events where the team also changed its pitching coach or traded a top-3 catcher in that
  window, when we can tell.

**Design: stacked difference-in-differences** (one stack per event, to avoid the
staggered-timing bias of two-way fixed effects).
- *Treated:* pitchers on the event team who threw in both windows.
  - Pre: the 30 days before the injury.
  - Post: the absence, capped at 30 days.
- *Controls:* pitchers on teams whose primary catcher caught throughout both windows, over the
  same calendar dates. Their change absorbs the season's trends: weather, fatigue, the league
  run environment.
- *Unit and weights:* pitcher × window, weighted by batters faced, with pitcher × event fixed
  effects and window × event fixed effects.
- *Errors:* clustered by team-season.
- *Estimate:* the treated × post coefficient.
- *Event-study version:* weekly leads and lags, −4 to +4 weeks, to check the pre-trends are
  parallel.
- *Reversal:* when the catcher returns, the effect should undo itself (an on-off-on design).

**Outcomes** (per batter faced or per pitch, park handled by the comparison):
- Run value per pitch (`delta_pitcher_run_exp`).
- K−BB%.
- xwOBA allowed.
- *Mechanism split:*
  - Framing: called-strike rate on taken pitches, given location and count.
  - Pitch selection: pitch mix and zone rate against the pitcher's own baseline.
  - Contact quality: xwOBA on contact.

  If the effect survives with framing held fixed, that points to game-calling, preparation or
  rapport rather than receiving.

**Variation in dose.**
- How much better the regular catcher's framing is than his replacement's (prior-season framing
  runs).
- How long the pitcher had worked with the regular catcher (shared pitches the season before).
- Starters against relievers.

**Placebos.**
- Backup catchers going on the injured list (little exposure; expect no effect).
- Injuries to a regular at another position (tests whether the catcher matters specifically or
  any lost regular disrupts the team).
- Fake injury dates.

**Threats.**
- *Pitchers who move.* Some pitchers change teams or get hurt during the window. Keep the same
  pitchers in both windows.
- *Endogenous timing.* An injury could follow a bad stretch. The event-study pre-trends test
  this.
- *Personal catchers.* Some pitchers already threw mostly to the backup. Code each pitcher's
  pre-period share of pitches thrown to the regular and use it as the dose.
- *Small samples.* Each window is about 30 days, so per-pitcher rates are noisy. Pool by event.
  Expect power to detect effects of about 0.1 runs per 9 at best.

**First pass: game-calling, before the injury study.** Catcher WAR credits fielding (framing,
blocking, throwing). Pitch calling, sequencing and preparation are in no metric we use, and
would show up exactly as shared, persistent pitcher error on a staff.
1. With or without you on the pitch data: each pitcher's run value per pitch, adjusted for count
   and batter, with a catcher random effect after the called-strike (framing) part is taken out.
2. Reliability: the catcher effects' correlation from one season to the next, or between split
   halves. Skill persists, noise doesn't.
3. Team link: each team's pitches caught, weighted by those effects. Does that absorb our team
   pitching error and its carryover (corr 0.24)?

References:
- SABR Baseball Research Journal, Fall 2025, "Hitter and catcher adaptation": calling scored as
  weaker hitter outcomes than the pitch's trajectory and the hitter's skill predict.
- Pavlidis (SABR) on game-calling runs.
- Baseball Prospectus game-calling and framing studies (with or without you).

**First-pass result (2026-12-04, `scripts/catcher_calling.py`, 7.9M pitches, 2015–26):**
- *Identification:* a team's pitchers throw almost only to its catchers, so with pitcher effects
  only differences between catchers on the same team are identified. A team's catcher level
  can't be told apart from its pitchers' quality. A model with one catcher effect across the
  league gives pure noise.
- *Within teams, calling is barely detectable:* split-half correlation +0.08, next season +0.07,
  true spread about 6 runs per 10,000 pitches. With framing left in the numbers are the same
  (+0.07 / +0.05), although framing is a known skill (its called-strike rate alone splits at
  +0.67). Run value per pitch (sd about 0.15 runs) is too noisy to measure catchers, so this is
  a power result, not evidence of no effect.
- *No team link:* team calling runs, from each catcher's skill in other seasons, correlate +0.02
  with the frontier's team pitching error and leave its carryover unchanged (0.14; this is the
  adopted frontier, so lower than the 0.24 before the staff inputs).
- *Next, with a lower-noise outcome:*
  - Split calling into pitch selection and location (the expected value of the pitch thrown,
    from a pitch-quality model given type, location, count and batter; low noise) and hitter
    response (actual minus expected; noisy).
  - Then the injury difference-in-differences.

**Pitch-selection channel (2026-12-04, `scripts/catcher_selection.py`):**
- *Outcome:* each pitch's expected runs saved from what was thrown (pitch_value v1's model of
  physics, location and count, out of fold by pitcher, league-average calls), against hitter
  response (actual minus expected).
- *Selection is a real, persistent catcher effect within teams* (per pitch, the expected value
  has sd 0.036 against 0.154 for response):

  | Channel | Split-half | Next season | True spread (runs per 10,000 pitches) |
  |---|---|---|---|
  | Selection | +0.28 | +0.23 | 3.3 |
  | Response | +0.09 | +0.07 | 6.5 (mostly noise) |
  | Actual total | +0.11 | +0.07 | 7.3 |

- *Not framing leaking in:* selection correlates −0.18 with framing (called strikes above
  expected), and with framing taken out it still carries over (+0.22).
- *Partly portable:* next-season correlation +0.28 for catchers who stayed on the team, +0.09
  for those who changed teams (n = 166). It's partly the catcher, partly the pairing or the team's
  plan.
- *Small at team level:*
  - Team selection runs from each catcher's other seasons: sd 0.27 wins, corr +0.10 with the
    frontier's team pitching error (b 1.5).
  - Team error RMSE 4.206 → 4.189 if added at face value.
  - No change to the carryover (0.14).
- *Reading:* catchers measurably shape what gets thrown, worth about ±3 runs a season for a
  regular. It's too small and too team-bound to explain the staff effect. The hitter-response
  part (sequencing, hitters guessing) can't be measured from outcomes; the injury study is the
  remaining test for it.

**Components and organization development (2026-12-04, `scripts/diagnose_org_development.py`):**
- *Persistent error is in strikeouts and walks, not home runs.* Team surprise against each
  pitcher's own prior rates:

  | Component | Share of variance | Corr with frontier error | Next-season corr |
  |---|---|---|---|
  | Strikeouts | 0.31 | +0.72 | +0.34 |
  | Walks | 0.18 | +0.56 | +0.36 |
  | Home runs | 0.46 | +0.80 | +0.11 |

  Home runs are the largest piece but mostly luck.
- *Stuff development explains the season but isn't an organization trait.*
  - Teams whose pitchers gained stuff (pitch_value v2) or fastball speed, net of aging, beat
    their projection that season (corr +0.25 / +0.24).
  - An organization's gains don't persist (−0.01 / −0.04 next season) and don't predict next
    season's frontier error (−0.02 / 0.00), for stayers or arrivals alike.
- *No better lag than the one adopted:* last season's strikeout, walk or combined surprise
  predicts the frontier's error no better than last season's total (held-out RMSE 4.222 → about
  4.20 at best).
- *Reading:* what persists is strikeout and walk outcomes, not stuff gains. That points to
  approach and usage (pitch mix, zone strategy, sequencing) more than physical development. The
  part predictable before the season looks largely used up by `org_error`. The rest is
  development during the season, which only in-season data can see; recent-window pitch grades
  are the candidate.

**Link to the staff effect.** A clear catcher effect would explain part of the shared
within-team error, because one regular catcher touches the whole staff. It would also suggest a
model input, catcher continuity, that our earlier framing input missed (that input measured
framing quality, not continuity, and tested no gain).

## Team-level organization effect vs. pitcher inputs (2026-12-04)

`bucco.models.org_effect` adds b × last season's team error, credited per allocated inning. It is fitted walk-forward and centered by season, and it is off by default. It was tested on top of three pitcher fits (`scripts/backtest_pitcher_variants.py --org`):

| Variant | Wins RMSE | 2016–26 | Team WAR | Pitching WAR | Slope |
|---|---|---|---|---|---|
| `staff_ip` only | **9.354** | 9.447 | 8.459 | 4.586 | 1.198 |
| Pre-staff (no staff inputs) | 9.361 | — | 8.516 | 4.613 | 1.273 |
| Frontier (`org_error` + `staff_ip`) | 9.365 | — | 8.440 | 4.589 | 1.156 |
| B: `staff_ip` + effect | 9.384 | 9.489 | **8.354** | **4.570** | 1.008 |
| C: pre-staff + effect | 9.393 | 9.494 | 8.393 | 4.573 | 1.043 |
| A: frontier + effect | 9.397 | 9.517 | 8.366 | 4.592 | 1.007 |

- **The effect adds noise to wins.** Every effect variant loses about 0.03 wins RMSE. The shift it makes has a slope of +0.04 against the actual wins residual in A and +0.26 in C. In A, an uncorrelated shift with sd 0.82 alone predicts the loss: √(9.3645² + 0.82²) = 9.400.
- **The slope "fix" is mostly attenuation.** Adding spread that doesn't track outcomes flattens actual-on-projected toward 1. It is not evidence that the effect captured anything.
- **It is not the WAR-to-wins conversion.** The shift is uncorrelated (−0.01) with actual wins not explained by actual WAR.
- **The three variants without the effect are indistinguishable on wins.** Seasons were resampled for a 90% interval on the squared-error difference: `staff_ip` vs frontier [−0.74, +0.32], 6 of 14 seasons better. `staff_ip`-only ties the frontier on player accuracy (rate RMSE 0.759 vs 0.760), but leaves more staff signal at the team level (teammates coefficient 0.389 vs 0.356, slope 1.35 vs 1.30 with actual innings).
- **Decision:** leave the team effect off. A post-hoc layer fitted on about 30 team pairs per season can't estimate its slope well enough.

### Projected team batting explains most of the compression

Actual team pitching WAR, 2012–26 (frontier projections, projected innings):

| Regressors | Slope on projected pitching | Residual RMSE |
|---|---|---|
| Projected pitching | 1.25 | 4.57 |
| + opponents faced (projected batting, 52/162 division) | 1.19 | 4.55 |
| + own projected batting | **1.05** | 4.50 |
| + both | 1.03 | 4.49 |

- **It acts through rates.** The rate-only team error with actual innings correlates +0.26 with projected batting, both in 2015–19 (0.27) and 2021–26 (0.25).
- **League doesn't explain it.** League means are within ±0.3 wins, both before and after the universal DH. Removing them leaves persistence at 0.13 (from 0.14).
- **Candidate mechanisms:**
  - organization quality on both sides;
  - usage: deep teams pull struggling pitchers;
  - fielding and framing, which are inside batting WAR from 2016.
- **Next:**
  - split projected batting into offense and fielding/framing;
  - check which pitching component it predicts;
  - compare pitchers who kept their innings with those who lost them;
  - then fit a pitcher model with a team-batting-quality input (model-level, frozen first stage like `staff_ip`).

### Team batting split: mostly offense, not defense (2026-12-06)

scripts/check_team_batting_defense.py. Pitcher runs are FIP-based (strikeouts, walks and hit
batters, home runs), so fielding on balls in play cannot move them mechanically, while framing
can. 270 team-seasons, 2017–26 without 2020; target: team pitching error with actual innings
(actual minus projected pitching WAR, sd 4.54 wins); projected batting with actual PA split into
offense, non-framing fielding and framing (each batter's prior Statcast fielding per PA, 3:2:1
with 1,000 PA of zero, as the projection builds it) and the rest (positional adjustment,
baserunning, replacement).

| Projected batting part | sd (wins) | Correlation with the error | Joint regression, per win | Error sd it accounts for |
|---|---|---|---|---|
| Total | 4.46 | +0.35 | | |
| Offense | 3.99 | +0.33 | **+0.34 (t 5.0)** | 1.35 |
| Non-framing fielding | 1.12 | +0.12 | +0.21 (t 0.9) | 0.24 |
| Framing | 0.51 | +0.21 | +1.27 (t 2.4) | 0.65 |
| Rest | 0.86 | −0.01 | +0.12 (t 0.4) | 0.10 |

* **Offense carries most of it**, and offense cannot reach FIP: it is organization quality or
  usage, not defense.
* **Non-framing fielding, the negative control, is not significant**, as it should be if the
  effect were mechanical (its one hint: home runs, +0.38, t 2.3, possibly outfielders robbing
  them).
* **Framing is real but small**, about 1 win of pitcher FIP per win of projected framing: the
  double count already known (actual WAR credits framing to the catcher and again inside pitcher
  FIP; see the framing check, closed 2026-12-03, scripts/check_framing_total_team.py). It shows in strikeouts (+0.48, t 2.4),
  not walks (t 0.7).
* **With actual same-season framing held fixed**, projected batting keeps most of its link
  (+0.36 to +0.31 per win, t 5.2), and offense its whole (+0.33).

By FIP part, projected pitching held fixed, offense's coefficient is about +0.06 on each of
strikeouts, walks and home runs (t 1.0–1.8): spread across all three, as an organization or
usage effect would be, not concentrated where a mechanism would put it.

Next: separate organization quality from usage. Usage is selection on the outcome within the
season (a deep or contending team pulls a struggling pitcher, so its innings go to pitchers who
are pitching well), the same survivor effect found in the rate models' training cut
(calibration.md); check it by comparing pitchers who kept their projected innings with those who
lost them, by team quality.

### Open ideas, not run (2026-12-06)

The batting link is a proxy: hitter projections carry no information about a team's pitchers or
coaches, so +0.34 per win means team offense tracks something that also moves its pitchers
(payroll, front office, contention). A pitcher fit with a team-batting input would model the
proxy, not a mechanism, and is dropped. Ideas raised, in the order proposed:

1. **Kept vs lost innings, by team quality** (proposed above). Superseded by 2: it still leans on
   team batting as the quality measure.
2. **Usage, tested directly, no hitters involved.** Mechanism: managers respond to results, so
   a struggling pitcher loses starts or is sent down and one pitching well gains innings; scoring
   with actual innings tilts them toward whoever did well, more so on teams with depth to swap
   in. Checks:
   - does a pitcher's first-half performance predict his second-half innings beyond his
     projected innings?
   - is that response stronger with the team's projected pitching depth (the depth projections)?
   - does the team pitching error shrink when scored with projected rather than actual innings?
     The published forecast uses projected innings: if the compression mostly disappears there,
     it is an evaluation artifact with nothing to fix in the model.
3. **Framing attribution**: framing inside pitcher strikeouts and walks, measured per pitch
   rather than per team. Ceiling check run, no room (next section).

### Team offense as a pitcher input: no gain (2026-12-06)

The proxy was tried anyway, as a test of whether the rate model can use it:
bucco.models.ml.team_offense, team_off = the Opening Day team's projected offense in wins (each
roster batter's learned offense per 600 PA times learned PA, frozen first stage, centered by
season; from 2012), added to the production pitcher fit (scripts/eval_pitcher_inputs.py
--variants team_offense; scripts/eval_team_offense.py against production's saved fit).

**Why little was expected.** Per pitcher, team_off correlates +0.026 with the production rate
error (8,037 pitcher-seasons, 2012–26; in-sample linear gain 0.03%). The team-level link
(+0.34 wins per win of team offense, with actual innings) mostly sits outside what the rate
model predicts. Preseason projected offense gives the same link as offense with actual PA
(+0.34, r +0.28; the two correlate 0.93), so it is not hindsight. Split (pitchers who spent the
season with their Opening Day team, single team):

| Team pitching error, per win of projected team offense | Slope |
|---|---|
| WAR error, everyone | +0.34 |
| WAR error, single-team pitchers on their Opening Day team | +0.25 |
| — runs part (FIP runs against projected runs) | +0.17 |
| — replacement credit (actual role against projected start share) | +0.08 (r +0.29) |
| The rate model's own error, those pitchers summed by team | about +0.13 |

The other ~0.1 is pitchers not on the Opening Day team (trades, call-ups). Usage (roles,
acquisitions) carries about half of the team-level link.

**Result.** Pitcher rate RMSE (runs per 9, centered, innings-weighted):

| Target | 30+ IP, production | + team_off | Change | Everyone, change |
|---|---|---|---|---|
| 2014 | 0.6778 | 0.6783 | +0.08% | +0.03% |
| 2015 | 0.6990 | 0.6993 | +0.05% | +0.15% |
| 2016 | 0.7748 | 0.7759 | +0.15% | +0.16% |
| 2017 | 0.8106 | 0.8155 | +0.61% | +0.30% |
| 2018 | 0.7698 | 0.7635 | −0.83% | −0.41% |
| 2019 | 0.8154 | 0.8214 | +0.74% | +0.26% |
| 2021 | 0.8183 | 0.8217 | +0.41% | +0.26% |
| 2022 | 0.7882 | 0.7877 | −0.06% | −0.11% |
| 2023 | 0.7756 | 0.7778 | +0.29% | +0.11% |
| 2024 | 0.7856 | 0.7848 | −0.10% | −0.02% |
| 2025 | 0.7907 | 0.7907 | −0.01% | −0.06% |
| 2026 | 0.7799 | 0.7755 | −0.57% | −0.26% |
| 2012–26 | 0.7652 | 0.7657 | +0.07% | +0.03% |
| 2016–26 | 0.7910 | 0.7916 | +0.08% | +0.03% |

2012–13 are unchanged (no earlier seasons with the input to learn from). Better in 5 of 12
seasons, worse overall. Team pitching error with actual innings (eval_staff_team.py): RMSE 3.940
→ 3.953 wins, slope 1.249 → 1.230, teammates coefficient 0.35 → 0.33. Innings tied (37.75).
Not adopted; the input stays optional (pitchers.EXTRA "team_offense") and off.

### Framing per pitch: no room in pitcher rates (2026-12-06)

scripts/ceiling_pitch_framing.py. Accounting is already settled (the wins forecast credits
framing once, through catcher fielding; actual WAR counts it twice). The open question was skill
estimation: a pitcher's past strikeouts and walks include the framing he received, so if his
catchers change his projection should move, more for a pitcher with many close calls. The
team-level inputs (fr_team9, fr_past9, fr_delta9; tied 2026-12-03) ignore who caught him and how
many borderline takes he gets.

Per pitch (Statcast 2015–26, taken pitches with a 10–90% called-strike chance for their location,
count and batter side): framing = (strike − chance) × the count's strike-over-ball run value.
Per pitcher-season: all framing received (recv9), the part attributed to his catchers' season
skill (cat9), and his borderline takes per 9 (expo9). Inputs for season t from t−1 to t−3
(3:2:1 by innings), plus his upcoming catchers' skill (Opening Day roster) times his exposure,
and the change. Target: the frontier rate model's walk-forward residual, 2017–26 without 2020,
7,310 pitcher-seasons; least squares fitted on the other seasons, scored on the held-out one.

| Inputs | Everyone | With pitch history | 50+ IP |
|---|---|---|---|
| Frontier residual RMSE (runs per 9) | 1.021 | 0.963 | 0.749 |
| Team-level (the 2026-12-03 inputs) | −0.01% | −0.02% | +0.01% |
| Pitch-level past (received, catchers' part) | −0.03% | −0.04% | −0.10% |
| Pitch-level change (upcoming × exposure, past, change) | −0.01% | −0.01% | −0.02% |
| Pitch-level all | −0.03% | −0.06% | −0.05% |
| Oracle: this season's actual catcher framing | −0.29% | −0.24% | −0.26% |

* **The ceiling itself is tiny.** Knowing exactly what framing a pitcher's catchers will give
  him that season cuts the error 0.3%. The catchers' part has sd 0.034 runs per 9 across
  pitcher-seasons (50+ IP), against a residual of about 1 run per 9: under 1 run per 180 innings.
  Summed over a staff it reaches about 5 runs (the 0.5-win team spread), which is why it shows
  at team level and not per pitcher, and at team level the forecast already credits it once.
* **Received framing is mostly not the catcher:** all framing received has sd 0.149 and
  correlates 0.47 with the catchers' part; the rest (umpires, the pitcher's own command and
  deception) persists as much (year to year 0.34) and the model already sees it in his
  strikeouts and walks.
* **2026 shows less framing to find**, consistent with ABS challenges: borderline takes fell
  24% (85,950 → 65,341, same pitch count) and the catcher spread per borderline take fell from
  about 4.2 to 2.6 (thousandths of a run, catchers with 1,000+). Framing history will be worth
  less from 2027 on.

Not built: per-pitch framing cannot improve pitcher rates by more than about 0.3% even with
perfect knowledge, and practical inputs reach 0.1% at best.

### Parks: a small part (2026-12-04)

Projections and the actual team WAR they are scored against are both park-neutral (`war_approx_neutral`), so parks enter the team error only if a park factor is mis-estimated. Because a team plays in the same park every year, such a miss would persist like the organization effect.

The frontier's team pitching error (actual innings, 2015–26, 330 team-seasons) against `marts.park_factors`:
- **Four park factors together** (HR, strikeouts, unintentional walks, runs): R² 0.015. Next-season persistence goes from 0.142 to 0.124 once they are removed.
- **Component surprises:**
  - HR surprise vs the HR factor: +0.14.
  - Strikeout surprise vs the strikeout factor: +0.15. This suggests strikeout factors are under-corrected, since they are shrunk (weight about 0.8). It is also the strongest franchise-level link (+0.27).
  - Walks: about 0.
- **Wins:** actual wins beyond actual neutral WAR show no park link (−0.01), and the wins error shows −0.07. The conversion doesn't need a park re-correction, because a park scales both runs scored and runs allowed.
- **Untested:** park × pitcher-type fit, for example an organization building a staff suited to its park. Neutral factors are league averages, so that would show up as organization effect.

### Park × pitcher type: nothing (2026-12-04)

`scripts/diagnose_park_staff_fit.py` uses each pitcher's type from his previous three seasons: fly-ball share and strikeout rate. That type is interacted with his main team's home-run park factor, and with its change for movers (1,236 of 4,002 pitcher-seasons).

| Test | Result |
|---|---|
| Fly-ball share × park HR factor | t +0.9 |
| Fly-ball share × change in park, movers | t −0.4 |
| Strikeout rate × change in park, movers | t +1.1 |
| Staff fly-ball share × park, team level | t −0.4 |
| Staff strikeout rate × park, team level | t +1.5 |

Parks don't hide a type-specific bias.

**Side finding: strikeout rate is under-weighted.**
- **Per pitcher:** with his own projection held fixed, his prior strikeout rate predicts his error (t +4.7, R² about 0.005). The projection's own coefficient is −0.14 (t −3.8), so high-strikeout pitchers beat their projections.
- **At team level, with actual innings:** staff strikeout rate looks strong (t 5.1, R² 0.08) and absorbs projected pitching. With projected-innings weights, it is collinear with projected pitching (t 0.5 once that is included). The actual-innings version is partly selection, since pitchers having good seasons get more innings.
- **Candidate model-level check:** pitcher rate calibration by strikeout-rate bin. Trees flatten extremes, so the best strikeout pitchers could be shrunk too far.
