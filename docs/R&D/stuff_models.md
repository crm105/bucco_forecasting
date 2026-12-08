# Stuff models: a homebrew pitch-value model (2026-12-02 to 12-03)

## Why

The arsenal inputs ([pitcher_embedding.md](pitcher_embedding.md)) describe what a pitcher
throws: mix, and speed and movement against the league. They did not help, even for pitchers
with thin MLB history. A stuff model is different: it maps a pitch's physics to the outcome a
pitch like it gets (whiffs, run value). It answers "is his sinker better or worse than sinkers
like it", which the archetype shape inputs (`aq_`, distances from the archetype centre) do not.

## Homebrew or public?

Public stuff models (FanGraphs Stuff+, PitchingBot, others) share one recipe: pitch physics plus
differences from the pitcher's fastball, fed to a gradient-boosted model of run value or whiff
probability, using the same public Statcast pitches. The data, not the method, sets the
ceiling, so a homebrew model would be about as good as theirs as a pitch metric, not much
better (rough odds of clearly beating it: 10-20%; of matching it: 70-80%).

Where homebrew could still beat a public model for us:

* **No look-ahead.** Fitted walk-forward, so backtests stay honest (see below).
* **Trained for prediction.** Choose the target and inputs by how well they predict the next
  season, not by how well they describe the pitch.
* **Minor leagues.** Triple-A pitch tracking is public from 2023. A model fitted on MLB pitches
  and applied to Triple-A gives debutants a stuff grade. These pitchers have no MLB arsenal
  data at all, which is the group the arsenal test could not reach.
* **Outputs by pitch type, plus location.** A grade per pitch and a command grade (zone and
  edge rate given the count), not one number.

Cost: pitch-level Statcast, about 700,000 pitches a season (about 8 million since 2015). That
means a few hours of extraction and a few GB of parquet; LightGBM fits it on a laptop.

## What was built

Public Stuff+ was dropped (its fitted weights and revised values see later seasons; see the
first version of this note in git history). Instead, a joint model of each pitch's physics,
location and count, in the spirit of Pitching+:

* **Data**: Savant pitch-by-pitch, 2015-2026, about 715,000 pitches a season, 1.1 GB
  (`bucco extract savant-pitches`; `src/bucco/extract/savant_pitches.py`).
* **Version 1** (`src/bucco/models/ml/pitch_value.py`): speed, spin, arm-side and vertical
  movement, release side, height and extension (each against its season's league, since
  tracking moved from PITCHf/x to TrackMan in 2017 and Hawk-Eye in 2020), gaps from the primary
  fastball, batter side, plate location and count. Target: runs saved per pitch, count-neutral,
  balls in play charged their exit speed and angle average. Gradient-boosted, out of fold by
  pitcher; season s graded by a model fitted on s-2 to s. Grades per pitcher-season: joint value
  per 100 pitches and its stuff part (the same pitch at league locations) and location part,
  overall and for fastballs, breaking balls and offspeed.
* **Version 2** (`pitch_value_v2.py`): adds vertical and horizontal approach angle, arm angle
  (2020+), seam-shifted wake (spin axis minus the movement-implied axis, 2020+), release
  consistency, gaps to every other pitch, arsenal spread; physics and target adjusted for the
  park, target adjusted for the batter.
* **Inputs** by target season: last season, the pitch-weighted three-season average and that
  average shrunk by 500 pitches (`pitch_value.features`; options `pitch_value`, `pv_groups`,
  `pv2`). No grade uses a pitch thrown after its season.

## Results

**The grades are a real, stable skill.** Season-to-season correlation for pitchers with 300+
pitches both seasons: stuff part 0.79, joint 0.68, location 0.56 (version 1).

**They describe and predict, but the frontier already knows it** (`scripts/eval_pitch_value_premise.py`;
runs per 9, IP-weighted, season-centered, 2016-2026 without 2020; R-squared on held-out halves
of pitchers; version 1, version 2 within 0.01):

| Predictors | R2 |
| --- | --- |
| Same season: joint value | 0.26 |
| Same season: stuff part / location part | 0.16 / 0.05 |
| Next season: last season's runs per 9 | 0.16 |
| Next season: last season's grades | 0.14 |
| Next season: both | 0.21 |
| Frontier | 0.239 |
| Frontier + grades | 0.241 |

**Single correction on the frontier, by target season** (`eval_pitch_value_residual.py`;
correlation of the joint value with the frontier's error):

| Target | 2016 | 2017 | 2018 | 2019 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v1 | +0.09 | +0.21 | +0.01 | +0.01 | +0.17 | -0.01 | -0.02 | +0.04 | -0.04 | +0.10 |
| v2 | +0.09 | +0.18 | -0.01 | +0.01 | +0.15 | -0.05 | +0.01 | +0.04 | -0.02 | +0.13 |

Grades by pitch group were worse than the overall grade in every season (`eval_pitch_value_groups.py`).

**As inputs to the frontier pitcher fits** (`eval_pitcher_arsenal.py`, frontier cached):

| Runs per 9 RMSE | frontier | pitch_value | pv_groups | pv2 |
| --- | --- | --- | --- | --- |
| 2012-26 | 0.761 | 0.760 | 0.761 | 0.762 |
| 2016-26 | 0.786 | 0.785 | 0.786 | 0.787 |
| 2022-26 | 0.776 | 0.777 | 0.778 | 0.776 |
| 1-100 prior MLB IP | 0.845 | 0.842 | 0.842 | 0.846 |
| 23 and younger | 0.904 | 0.902 | 0.900 | 0.900 |
| Innings RMSE / WAR-weighted | 36.12 / 0.469 | 36.06 / 0.468 | 36.23 / 0.471 | 36.18 / 0.471 |

Not adopted. MLB pitch grades measure the skill the frontier already has from multi-season
results, strikeout and walk rates and velocity; neither a correction nor model inputs find
more, and version 2's physics changes nothing. Tabled, with two routes left for later:

* **Minor-league grades**: apply the MLB model to Triple-A pitches (Savant, 2023+) so debutants,
  who have no MLB pitches, get a grade; only 2024-26 can be scored.
* **Recent form**: grades from part of a season (last ~500 pitches, recency-weighted, late fade),
  which needs per-pitch grades saved with dates.

## Recent-window grades (2026-12-04)

`scripts/eval_recent_grades.py` tests grades over part of a season. It uses the v2 per-pitch out-of-fold grades, saved under `pitch_value_v2/pitches/`. Each window is added to the full-season grade as window minus full, and the target is the season after.

| Target (next season) | Full-season R² | Best window | Added R² | t |
|---|---|---|---|---|
| Stuff grade | 0.537 | recency-weighted stuff (half-life 500) | +0.006 | +5.5 |
| Strikeout rate | 0.255 | last 1,000 pitches, stuff | +0.004 | +3.8 |
| Walk rate | 0.026 | August on, whole grade | +0.0075 | −4.9 (fewer walks) |
| Frontier rate error (30+ IP) | 0.003 | August on, stuff | +0.003 | +3.4 |

- Late-season form carries forward; there is no sign of fatigue reverting.
- It is the one grade signal the frontier doesn't already absorb, but it is a very small share of the rate error.
- Candidate inputs: stuff decay − full, and August on − through May. Expect a tie at most.

### Window length, role, and the FIP counterfactual (2026-12-04)

**Stuff windows** (`scripts/scan_recent_windows.py`), predicting the frontier's rate error next season:
- Short windows are best: half-life 100–250 pitches or the last 150–250 pitches. All pitchers +0.003, starters about +0.0025, relievers about +0.006 (t 3–3.6).
- The signal fades by the last 1,000 pitches (+0.0005), which is a whole season for most relievers.
- The stuff part carries it; the whole grade doesn't (t at most 1.8).
- The best window is about the same for starters and relievers, so one input (half-life 250) is used, and the model can weight it by role. This is `bucco.models.ml.recent_form`.

**FIP windows** (`scripts/scan_recent_fip.py`): the same windows, built from FIP's events (strikeouts, walks plus hit batters, home runs) with half-lives in pitches.
- Over all pitchers they add nothing to any target (R² ≤ +0.0007, |t| ≤ 1.7).
- **Starters:** the sign is negative (t −1.3 to −1.8), so a late FIP surge reverts.
- **Relievers:** about +0.002 (t about 2), flat across half-lives. That reads as a season-long trend, not recency, and it shrinks to t 1.5–1.7 once recent stuff is in.
- **Strikeout rate:** recent FIP points the wrong way (t −2.5).
- **Why:** a 250-pitch window is about 65 batters, too few for strikeouts, walks and home runs, while a per-pitch stuff grade stabilizes in far fewer pitches. Recency in outcomes is noise; recency in stuff is signal.

### Recent-form input fitted (2026-12-04): a tie

The frontier plus `recent_form` (stuff half-life 250 minus full, and pitches graded) was fitted walk-forward with `scripts/eval_pitcher_inputs.py --variants frontier recent_form`.

| | Frontier | + recent form |
|---|---|---|
| Rate RMSE, 30+ IP, 2016–26 | 0.7868 | 0.7862 (better in 5 of 10 seasons) |
| — starters | 0.7148 | 0.7146 (3 of 10) |
| — relievers | 0.8489 | 0.8480 (5 of 10) |
| — no MLB last season | 0.9151 | 0.9140 (6 of 10) |
| Innings RMSE 2012–26 | 37.63 | 37.60 |

The scan's R² of +0.003 is about what the fit returns: a 0.08% gain, half of seasons better. Of the homebrew grade routes, only MiLB grades remain untested.

**Adopted anyway (2026-12-04)**, in `pitchers.PRODUCTION_EXTRA`, so that a better stuff model carries through to the pitcher models: recent form is built from the per-pitch grades, which `bucco grade-pitches` rebuilds whenever `pitch_value_v2.MODEL_VERSION` changes. Production refit: rate RMSE 2016–26 0.786 → 0.785, innings 36.08 → 36.12 (noise); team backtest wins RMSE 9.364 → 9.361.

## Minor-league stuff: ceiling check, no signal (2026-12-05)

Savant's minor-league Statcast (savant_minor_pitches: Triple-A fully tracked from 2023, about a
third of 2022; Florida State League from 2021) gives pitch tracking for pitchers before MLB.
Before building a stuff model for those pitches, `scripts/ceiling_milb_stuff.py` checked whether
the raw ingredients of stuff in a pitcher's minor-league season (fastball speed and its 90th
percentile, four-seam rise, whiffs per swing, swinging strikes, called strikes plus whiffs,
chase and zone rates, hard-hit rate and expected wOBA on contact, centered by level) explain
the frontier's rate error the next season, each target season held out in turn.

| Inputs | No MLB innings the season before (116) | Some MLB innings (464) | All rated pitchers (2,354) |
|---|---|---|---|
| none: frontier RMSE | 0.884 | 0.790 | 0.775 |
| swinging strikes | +0.8% | +0.2% | +0.1% |
| swinging strikes, fastball speed | +0.5% | +0.5% | +0.1% |
| called strikes + whiffs, speed, xwOBA on contact | +1.2% | +0.9% | +0.2% |
| all eleven | +3.3% | +4.3% | +1.0% |

Every set makes the out-of-sample error worse, and the fitted effects are near zero (a
standard deviation of swinging-strike rate is worth about 0.01 runs per 9). The frontier already
has each pitcher's minor-league strikeout, walk and home-run rates, translated to MLB, and those
carry what whiffs and velocity say. The sample is small (target seasons 2022–26, 580 pitchers
with a minor-league Statcast season and 30+ MLB innings the next), so a large effect would have
shown and a small one could not pay. Not building minor-league stuff grades; recheck when
Triple-A has a few more tracked seasons. The data stays in the cache.

## Future work: what the stuff model predicts, and sequencing

Parked for a later date (2026-12-04). Pitch parts were tried 2026-12-06 (below); sequencing on 2026-12-08 ([pitch_sequencing.md](pitch_sequencing.md)). The plan from here (2026-12-07) is [towards_better_stuff_model.md](towards_better_stuff_model.md).

### Predict the parts of a pitch's value, not run value directly

The model maps each pitch straight to its run value, which is noisy: most of a pitch's run value is decided by whether it is swung at, missed or put in play, and how hard. Public stuff models (Stuff+, Pitching+) mostly model those parts and recombine them. The idea:

* separate models, on the same inputs, for the probability of a swing (in and out of the zone: chases), of a whiff given a swing, of a called strike given a take, and of a foul given contact; and for contact quality (expected run value from exit speed and launch angle) given a ball in play;
* recombine them into an expected run value per pitch with each outcome's count-specific run value, and grade stuff from that as now (location drawn from the league's);
* the parts are also candidate inputs in their own right: a pitcher's whiff and chase grades may predict his strikeout and walk rates better than one blended value (the side finding in staff_effect.md, that high-strikeout pitchers beat their projections, points the same way).

Each part should stabilize in fewer pitches than run value, which matters most for short samples (relievers, recent form, MiLB grades). Judge it like version 2: the grades' year-to-year stability, then the pitcher models' holdout error with the new grades.

**Tried 2026-12-06: a slightly steadier metric, no gain for the pitcher models.**

Built as `bucco.models.ml.pitch_parts` (graded with `scripts/build_pitch_parts.py`, about 6 minutes a season, 2015–25 without 2020; grades in data/grades/pitch_parts). It uses version 2's inputs and fitting: models fitted on seasons s−2 to s, out of fold by pitcher, 400,000 pitches per fold model, 4 league-location draws. Five parts:
- swing;
- whiff given a swing (foul tips count);
- called strike given a take;
- foul given contact;
- contact quality given a ball in play (its exit speed and launch angle bin's runs saved).

They are recombined with each count's mean runs saved for ball, called strike, whiff, foul and ball in play that season, and made count-neutral. Per pitcher-season: recombined pitching and stuff values per 100 pitches, plus the parts at league locations (swings, whiffs and called strikes per pitch, contact quality).

`scripts/eval_pitch_parts.py`, against version 2's per-pitch grades:

| Grade | Odd vs even games (same season) | Next season (300+ pitches both, 3,465 pairs) |
|---|---|---|
| v2 stuff | 0.955 | 0.748 |
| Parts stuff | 0.896 | 0.759 |
| v2 pitching | 0.827 | 0.644 |
| Parts pitching | 0.771 | 0.641 |
| Whiffs per pitch | 0.950 | **0.806** |
| Called strikes per pitch | 0.773 | 0.708 |
| Swings per pitch | 0.772 | 0.676 |
| Contact quality | 0.932 | 0.707 |

The within-season split flatters both: the physics and arsenal inputs are nearly the same in both halves.

Last season's grades (shrunk by 300 pitches) as predictors, each target season held out (2016–26, 3,469 pitcher-seasons with 30+ IP and 100+ BF the season before):

| | Frontier rate error | Strikeouts, beside last rate | Walks, beside last rate | Strikeouts, beside frontier-style inputs | Walks, beside frontier-style inputs |
|---|---|---|---|---|---|
| v2 | −0.16% | −3.3% | −3.2% | −1.30% | −0.93% |
| Parts, all | −0.13% | −4.9% | −2.9% | −1.49% | −0.61% |
| v2 + parts | −0.10% | −5.3% | −3.4% | −1.63% | −0.87% |

"Frontier-style inputs" are shrunk multi-season strikeout and walk rates and Statcast whiff, chase, zone-contact, K% and BB%, without 2021. Its last-season inputs come from shortened 2020, and they break a linear fit when it is held out. Against a weak baseline, parts predict strikeouts better than version 2; against what the frontier already has, the two are the same.

**As rate-model inputs** (`scripts/eval_pitch_parts_inputs.py`; rate model only, production settings): last graded season's grades and the three-season average (both shrunk by 300 pitches), with pitches graded.

| Rate RMSE, 30+ IP | Production | + parts | Parts in place of raw Statcast (373 → 244 inputs) |
|---|---|---|---|
| 2012–26 | 0.7652 | 0.7665 (+0.17%) | 0.7655 (+0.05%) |
| 2016–26 | 0.7910 | 0.7928 (+0.23%) | 0.7915 (+0.06%) |
| Everyone, 2016–26 | 1.0158 | +0.01% | −0.06% |
| Seasons better, 2017–26 | | 5 of 9 | 5 of 9 |
| Relievers | 0.8769 | +0.31% | −0.24% |
| Starters | 0.7434 | +0.18% | +0.28% |
| 0–100 prior MLB IP | 0.8847 | +0.15% | +0.03% |
| Age 25 and under | 0.8360 | −0.71% | −0.92% |

2012–16 are unchanged: no earlier seasons have grades to learn from. Single seasons move up to about ±2% either way, which is how sensitive the fit is to any change in inputs.

Not adopted:
- **Added, the parts grades lose.**
- **In place of raw Statcast, a tie** (adopted 2026-12-06, below) with 143 fewer inputs (20 Savant metrics in seven forms each, plus three sample counts, replaced by 14 grade inputs). Per-pitch grading runs once per season, about 6 minutes; the rate refit, the fast loop, would carry 35% fewer inputs (refit time not measured). A candidate, not adopted: next checks are refit time and a version that keeps the Savant contact inputs (the replacement loses on starters, +0.28%).
- **Thin-history pitchers** (0–100 prior MLB IP), where steadier grades should pay, gain nothing.
- **Pitchers 25 and under:** the one consistent hint, −0.7% and −0.9%, within the season-to-season swings.

**2023 (2026-12-06).** Both parts versions lose about 2% in 2023, which sets their totals; without it the replacement averages about −0.2% a season. Not explained:
- *Not tuning:* refitting 2023 under all 18 grid settings, the replacement is worse in every one (+0.5% to +2.0%, median +1.25%); the walk-forward's pick (15 leaves, 200 per leaf, 150 rounds, the worst) adds the rest.
- *Not a few pitchers:* the loss is spread over hundreds of small misses (the top 10 pitchers are 106% of the net loss, the top 50 are 246%).
- *Not weaker grades:* the 2022 grades predict 2023 outcomes as well as other seasons' grades predict theirs (stuff 0.34, pitching 0.27 correlation).
- *Not one grade:* added alone, every grade makes 2023 slightly worse (+0.1% to +0.5%) and 2024 slightly better (−0.1% to −0.5%).
The trees combine the grades in ways learned through 2022 that did not carry to 2023. The 2023 rule changes (pitch clock, shift ban) are the obvious suspect but untested. In the other direction, 2018 gains 1.4%, so 2023 sits at the edge of the usual season-to-season spread.

**Adopted 2026-12-06: parts in place of raw Statcast** (`pitchers.PRODUCTION_EXTRA` gains `pitch_parts`; rate model only, the innings model keeps its Statcast inputs). The 2009–26 rate predictions are the evaluated ones (same inputs, order and settings); 2026 was graded for the 2027 inputs. Refit and frontier backtest:

| | Before | After |
|---|---|---|
| Pitcher rate RMSE, 30+ IP, 2012–26 | 0.765 | 0.766 |
| Pitcher innings RMSE, 2012–26 (bias) | 37.73 (+0.17) | 37.68 (+0.05) |
| Team wins RMSE, 2012–26 | 9.347 | 9.310 |
| Team wins RMSE, 2022–26 | 9.67 | 9.55 |

By season (team wins RMSE change): 2012–16 unchanged (no grades to learn from), 2017 −0.10, 2018 −0.02, 2019 −0.04, 2021 +0.19, 2022 −0.19, 2023 −0.12, 2024 −0.15, 2025 −0.23, 2026 +0.11: better in 7 of 9. The team gain comes with a tied pitcher rate, so it is not the rate model being more accurate per pitcher; the 2027 forecast projects the top starters less extremely (Skenes 4.3 to 3.7 WAR, Jones 3.8 to 3.2) and teams moved by up to 2.4 wins (sd 1.1). Reasons to adopt: the tie at player level, a smaller rate fit, better grades now feed the model directly, and the team backtest.

The frontier gets the same skill from strikeout and walk history and Statcast rates (the same wall as versions 1 and 2). Of the stuff routes, only sequencing (below) is untried.

### Sequencing

The model grades every pitch on its own; it does not know what came before. How a pitch plays off the previous one (speed difference, tunneling: how long two pitches look alike out of the hand before they separate, same or opposite location) and how predictable a pitcher's choices are may carry value that the arsenal-gap inputs (nearest other pitch, spread) only approximate. Open questions before building anything: whether sequencing effects are a pitcher skill that persists from season to season or mostly count and game-state noise, and how much arsenal shape already captures. A first check: add the previous pitch's type, its speed and movement differences and the location gap as inputs, and see whether the stuff grades become more stable or more predictive.
