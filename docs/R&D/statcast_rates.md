# Statcast inputs for hitting and pitching rates: in the learned models (2026-11-27)

## Data

`bucco extract savant` saves Baseball Savant's custom leaderboard for batters and pitchers from
2015 (`stg_savant__players`): PA, strikeout and walk rates, xwOBA, exit velocity, launch angle,
barrel, hard-hit and sweet-spot rates, whiff rate, swing rates outside and inside the zone,
in-zone contact, sprint speed (batters) and average speed by pitch type (pitchers). It stays in
the pipeline, so each season adds history.

## Inputs

`ml.core.with_statcast`: for each player, the three seasons before (12 measures each plus PA, and
sprint speed for batters, fastball and slider speed for pitchers) as sc1_* to sc3_*, and the
PA-weighted three-season average of each as scavg_*. Missing before 2015.

- **Pitchers:** added to the learned FIP-based rate model (`ml.pitchers`).
- **Hitters:** a new learned offense model (`ml.hitters`): park-neutral offense runs per 600 PA,
  relative to the season, from Marcel's projected rate, age and three seasons of history plus the
  Statcast inputs; trained from 2004 on hitters with 100+ PA. In `marcel_ml_hitter_pa` its rate
  replaces Marcel's offense at the learned PA, and WAR moves by the change over runs per win.

Strict walk-forward, tuned per target season (`bucco fit-ml`).

## Results

Holdout RMSE, 2012–2026 without 2020:

| | Marcel | Learned, no Statcast | **Learned + Statcast** |
| --- | --- | --- | --- |
| Hitters, off runs per 600 | 16.24 | 16.21 | **16.19** (better in 7 of 14 seasons; 6 of the last 7 from 2022) |
| Pitchers, runs per 9 | 0.778 | 0.762 | **0.763** |

Through the forecast (`bucco evaluate`, 2016–2026; `bucco backtest`, record from 2012 for
`marcel_ml_hitter_pa`, 2009 for `marcel_ml_pitchers`):

| | Off runs per 600 | WAR per 600 | Team batting WAR | Team WAR | Record RMSE |
| --- | --- | --- | --- | --- | --- |
| `marcel_ml_hitter_pa`, Marcel offense (before) | 15.99* | 1.824 | 6.25 | 8.91 | 9.38 |
| `marcel_ml_hitter_pa`, learned offense + Statcast | **15.93** | **1.82** | 6.36 | 8.97 | 9.45 |
| `marcel_ml_pitchers`, rate + Statcast | | | | 8.91 | 9.36 (was 9.38) |

\* Marcel's offense rate as scored in `marcel_ml_pitchers`, which uses the same rates.

Adopted on player-level accuracy: per-player offense is a little better, but team batting WAR and
the record are a little worse. The learned offense is slightly compressed (season spread of
projected offense about 5% narrower than Marcel's among 300+ PA hitters; correlation 0.96 with
Marcel's) and its errors appear to add up less well across a roster. Pitchers gain nothing yet
(their target, FIP-based runs, is strikeouts, walks and home runs, which lagged rates already
carry).

## Why gains are small, and what to retest

- Under walk-forward, a target season's model sees Statcast only in its training seasons: two for
  a 2018 target, none for 2016. Hitters' gains are concentrated from 2022, when several training
  seasons carry it; they should grow with each new season.
- About 40 Statcast inputs on about 6,000 rows (hitters) dilute what signal there is.

Retest with: a compact set (three-season averages of xwOBA, barrel rate, exit velocity, whiff
rate, chase rate, sprint speed for hitters; whiff, chase, in-zone contact, fastball speed,
barrel rate against for pitchers); fixed model settings; seasons left out one at a time (training
on all others) to rank variants, then a walk-forward backtest for any variant that wins. Repeat
after each new season, and check whether team batting WAR recovers.

## Pitch-level hitter skills: ceiling check, no room (2026-12-05)

`scripts/ceiling_hitter_statcast.py`: eleven skills the models do not have, built from MLB
pitches per hitter-season (90th percentile and maximum exit velocity, launch angle spread,
pulled air balls, whiffs per swing against fastballs, breaking balls and offspeed, xwOBA on
contact against 95+ mph, swings at the heart of the zone, takes well outside it, run value per
pitch), against next season's frontier offense error (runs per 600, 100+ PA), each season
predicted from a fit on the others. 3,130 hitter-seasons, 2016–26.

| | RMSE | With the inputs |
|---|---|---|
| All | 15.417 | 15.355 (−0.40%) |
| Top consensus fifth | 15.390 | 15.356 (−0.22%) |
| Hitters 34+ | 16.095 | 16.116 (+0.13%) |
| 2022–26 | 15.313 | 15.290 (−0.15%) |

The best single inputs are 90th percentile exit velocity (t 3.2) and heart-of-the-zone swings
(2.9). A linear fit is the generous case (it is fitted on the error itself); as model inputs
next to the 40 Statcast columns already there, less would survive. They do not explain where
Steamer beats us (the fit's correlation with Steamer minus ours is 0.18; whiffs by pitch
type −0.2): the top fifth and the older hitters gain nothing. Not worth a refit.

### Refit with the skills (v1): a tie (2026-12-05)

`scripts/eval_hitter_statcast.py`: the offense model fitted walk-forward twice on the same rows,
targets and grid, current inputs (297) against current plus the skills (319: last season's raw
value and the three seasons pooled and shrunk toward the league). Offense model holdout, runs per
600 PA:

| | Current | With skills | Change |
|---|---|---|---|
| 2012–26 | 16.139 | 16.137 | −0.02% |
| 2016–26 | 16.202 | 16.198 | −0.02% |
| 2022–26 | 15.981 | 15.963 | −0.11% (better in 4 of 5 seasons; 2026 worse) |
| Top consensus fifth | 15.108 | 15.147 | +0.26% |
| Hitters 34+ | 16.593 | 16.641 | +0.28% |

Not adopted. The residual screen (−0.40%) overstated it, as expected. Next round (v2), set before
seeing these results: skills centered by season (v1's are raw, so league-wide drift in exit
velocity and the 2020 Hawk-Eye switch are left to the trees); an exposure-weighted velocity input
(his xwOBA against 95+ mph minus against slower pitches, times the league's 95+ share, which rose
from 13% of pitches in 2015–19 to 21% in 2026); whiffs by pitch type weighted by the league's
current pitch mix.

### v2: centered by season, exposure-weighted: a tie (2026-12-05)

`scripts/eval_hitter_statcast_v2.py`, set before seeing v1's results: every skill centered by
season; his xwOBA on contact against 95+ mph minus against slower pitches, times the league's
95+ share last season (`velo_exp`); whiffs by pitch group relative to the league's, at last
season's league pitch mix (`whiff_mix`). 26 new inputs, one walk-forward fit, against v1's
current-inputs fit.

| | Current | v1 (raw) | v2 (centered, exposure) |
|---|---|---|---|
| 2012–26 | 16.139 | 16.137 | 16.129 (−0.06%) |
| 2016–26 | 16.202 | 16.198 | 16.188 (−0.09%) |
| 2022–26 | 15.981 | 15.963 | 15.972 (−0.05%) |
| Top consensus fifth | 15.108 | 15.147 | 15.111 (+0.02%) |
| Hitters 34+ | 16.593 | 16.641 | 16.590 (−0.02%) |

Centering removed v1's losses on the top fifth and older hitters, but nothing gains more than
0.1%. Not adopted: 26 inputs and a pitch-level build for a tie. Pitch-level hitter skills are
closed for now; the existing Statcast summaries already carry what they know. Revisit only with
a different kind of information (for example, the outcome-component models in stuff_models.md
on the hitter side), not more summaries of the same pitches.

### Single half-life estimates, phase 1 (MLB only): replace beats current with fewer inputs (2026-12-05)

`scripts/eval_hitter_halflife.py`. Each of 25 skills is one exponentially weighted average over
the hitter's MLB events of its kind (pitches, swings, batted balls, plate appearances, tracked
swings), centered on each season's league and shrunk toward it, with its effective sample. The
half-life is derived per skill from the data, not searched: the steady-state Kalman filter for
a talent that drifts as a random walk, with the noise per event, the talent spread and the
year-to-year talent correlation estimated from the seasons before each target season.

Derived half-lives (upcoming season, in events of the skill's kind): bat speed, fast swings,
attack angle, swing length 77–94 tracked swings; whiffs against offspeed, breaking balls,
fastballs 72, 105, 108 swings; exit velocity 103 batted balls; strikeout rate 106 PA; chase 190
pitches out of the zone; xwOBA 178 PA; barrels 274 batted balls; walk rate 345 PA; 105+ mph and
sweet spot about 440 batted balls; run value per pitch about 10,000 pitches (no recency). Swing
mechanics and approach move fast; power tails and walks are steady.

| | Inputs | 2012–26 | 2016–26 | 2022–26 | Top fifth | Hitters 34+ |
|---|---|---|---|---|---|---|
| Current | 297 | 16.139 | 16.202 | 15.981 | 15.108 | 16.593 |
| Add (current + 25 estimates + 25 samples) | 347 | 16.120 (−0.12%) | 16.175 (−0.17%) | 15.927 (−0.34%) | 15.107 | 16.684 (+0.55%) |
| Replace (add without the 105 per-season columns of the 15 covered measures) | 242 | **16.115 (−0.15%)** | **16.168 (−0.21%)** | **15.906 (−0.47%)** | **15.094** | 16.672 (+0.47%) |

By season (2016–26), replace is better in 5 of 10 seasons (mean −0.034, t −1.4), mostly 2023
(−0.15) and 2026 (−0.19); the trees barely use the new inputs before 2018, when they have few
seasons of them. The best hitter Statcast result so far, and with 55 fewer inputs: as good or
better with a simpler structure. The one loss is hitters 34+ (+0.5%), where Steamer is also
ahead of us. Phase 2 (pitch-expected skills, then minor-league pitches with an estimated
discount) builds on this structure.

### Longer half-lives predict the skills better but not offense: not adopted (2026-12-05)

The derived half-lives run short. Scored on predicting each hitter's next-season skill (centered,
weighted by its events, 2017–26 targets, 50+ events), a half-life 2–4 times the derived one is
best for 23 of 25 skills (2× or 4× best in 147 of 197 skill-seasons), cutting that error 5–15%
for chase, whiff, strikeouts, bat speed and xwOBA; no decay at all is worse again. Only the 105+
mph tail and run value per pitch prefer the derived value. Likely cause: the drift per event is
the season-to-season talent change divided by the median season of hitters with 50+ events,
which counts part-timers, so each event gets too much drift.

Replace refitted with every half-life ×3 (HL_SCALE in scripts/eval_hitter_halflife.py,
variant replace_3x):

| | 2012–26 | 2016–26 | 2022–26 | Top fifth | Hitters 34+ |
|---|---|---|---|---|---|
| Current | 16.139 | 16.202 | 15.981 | 15.108 | 16.593 |
| Replace (derived) | 16.115 (−0.15%) | 16.168 (−0.21%) | 15.906 (−0.47%) | 15.094 | 16.672 (+0.47%) |
| Replace ×3 | 16.145 (+0.03%) | 16.209 (+0.04%) | 16.002 (+0.13%) | 15.085 (−0.15%) | 16.653 (+0.36%) |

Better skill estimates did not give a better offense projection: ×3 ties the current inputs.
The derived version's measured gain stands, but its explanation is open. Either it is noise (5 of
10 seasons, t −1.4), or the short derived half-lives matter because they carry recent form that
the four seasons of box-score history (strikeout and walk rates, ISO, BABIP) do not, while ×3
estimates overlap that long-run history. These fits cannot tell the two apart. ×3 not adopted.

By season, offense RMSE change against current (2016–17 are zero: the trees have no seasons of
the new inputs to learn from yet):

| | 2018 | 2019 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|
| Replace (derived) | +0.056 | −0.036 | +0.014 | −0.027 | −0.145 | −0.040 | +0.021 | −0.186 |
| Replace ×3 | +0.067 | −0.079 | −0.014 | +0.362 | −0.163 | +0.172 | −0.086 | −0.195 |

Both are better in 5 of 8 seasons and share the 2023 and 2026 gains; ×3's overall tie comes from
2022 and 2024. With about 460 hitters a season, single seasons move by 0.1–0.2 on luck alone.

**Adopted 2026-12-05: Replace at the derived half-lives** (bucco.models.ml.hitter_skills,
HL_SCALE = 1), on its own gain, the 55 fewer inputs and the pathway (phase 2: pitch-expected
skills, minor-league pitches).

### To circle back: 2× half-lives and the 2020 season

* **2×.** The skill check puts the best half-life at 2–4× for most skills, and ×3's offense loss
  sits in two seasons. Refit Replace at ×2 (HL_SCALE = 2) against ×1. Before reading any single
  season, measure how much a season moves from refitting alone (the fits are deterministic, so
  by refitting on resampled hitters; 2022's +0.36 under ×3 may be the season's tuning landing
  differently).
* **2020.** The estimates keep 2020's events (only the half-life parameters leave 2020 out). That
  season was 60 games with no minor leagues, expanded rosters, the universal DH and empty parks;
  its skill readings are probably noisier than other seasons'. Short memory (×1) leans on 2020's
  events for 2021 (+0.014 there), and longer memory (×3) carries them into 2022 (+0.362). 2024
  (×3 +0.172) cannot be 2020, so this is at most part of the story. Test, decided before
  fitting: ×1 and ×2, each with 2020's events kept and dropped (dropped: they neither count nor
  age the estimate), scored by season, with 2021–22 read against the resampled-refit spread.

  **Checked 2026-12-06 (scripts/eval_hitter_2020.py): 2020 stays at full weight; the retest is
  ×1 against ×2 only.** Instead of dropping 2020, each 2020 event can count as a fraction d of a
  normal one (in the estimate and in aging older events), d derived from the data, not tuned on
  offense: for players with seasons on both sides, how far their 2020 reading sits from the
  average of 2019 and 2021, against the same for normal seasons between two others (2016–18,
  2022–25), after the noise their event counts explain and the usual two-year talent drift.

  2020's events were somewhat less informative: d 0.75–0.80 for chase, zone contact, strikeouts,
  walks and exit velocity, about 1 for run value per pitch, pull-air and the 105+ mph tail;
  0.88 pooled (bootstrap 10–90% ranges about ±0.15 per skill). Then next-season skill error
  (as in the ×3 check), against 2020 at full weight:

  | Target | Half-life | Derived d | Pooled 0.88 | Dropped |
  |---|---|---|---|---|
  | 2021 | ×1 | −1.09% (15 of 21 skills better) | −0.91% | +12.1% |
  | 2021 | ×2 | −0.13% | −0.10% | +11.4% |
  | 2022 | ×1 | +0.04% | +0.03% | +2.1% |
  | 2022 | ×2 | +0.07% | +0.05% | +2.9% |
  | 2023 | ×1, ×2 | 0.00% | 0.00% | +0.2% to +0.4% |

  Dropping 2020 is much worse: a 60-game season is still evidence, often a hitter's latest.
  Discounting helps 2021's skills by about 1% at ×1 and nothing after; the ×3 check moved
  skills 5–15% for 0.15% of offense, so 1% in one season has no room. And 2022's skills do not
  move at all, so 2020 does not explain ×3's 2022 offense loss (+0.36), which leaves the
  refit-spread explanation.

### 2× half-lives, with and without the 2020 discount: ties; half-life search closed (2026-12-06)

scripts/eval_hitter_2x.py: Replace refitted at ×2, with 2020's events at full weight and at the
derived per-skill discount (capped at 1), against production (×1, 2020 full), all trained on
everyone who played with early stopping off. Targets before 2016 have no skill inputs and are
production's. Offense, centered RMSE per 600 PA over everyone who played:

| | 2012–26 | 2016–26 | 2022–26 | Old 100+ PA cut |
|---|---|---|---|---|
| ×1 (production) | 18.155 | 18.265 | 17.888 | 16.191 |
| ×2 | 18.146 (−0.05%) | 18.252 (−0.07%) | 17.889 (+0.01%) | 16.174 |
| ×2, 2020 discounted | 18.161 (+0.04%) | 18.274 (+0.05%) | 17.927 (+0.22%) | 16.205 |

By season against production: ×2 −0.120 (2021), −0.042, +0.003, +0.049, −0.066, +0.062 (2026);
discounted −0.091, −0.028, +0.009, +0.078, −0.104, +0.241.

The two ×2 fits differ only in 2020's weight, which the skill check shows leaves skills from 2023
on unchanged, yet 2026 moves 0.18 between them: a single season moves up to about 0.2 from the
tuning landing differently alone. That covers every season above and ×3's 2022 (+0.36). ×1, ×2
and ×3 tie on offense though longer half-lives predict the skills better; the season-level
history the model also sees appears to carry the slow part. **×1 with 2020 at full weight stays;
the half-life search is closed.** Read single-season moves under about 0.2 as noise.

### Phase 2, minor-league pitches: ceiling check, no signal (2026-12-06)

scripts/ceiling_milb_hitter_skills.py, before building anything: do a hitter's minor-league
Statcast skills (Savant's minor-league pitches: Triple-A in full from 2023, a third of 2022;
Florida State League from 2021; no bat tracking) explain the production offense model's error
the next season? Per hitter, season and level, each skill's mean centered on its level and
season and shrunk by the MLB shrink; target the offense residual (centered, PA-weighted),
target seasons 2022–26; each input set by PA-weighted ridge on the other seasons, scored on the
held-out one.

Sample: 1,172 hitter-seasons with 50+ minor-league Statcast PA the season before (726 of them
with under 100 MLB PA), nearly all Triple-A: only 7 Single-A hitters played in MLB the next
season. Correlation of each Triple-A skill with the residual: all within ±0.06 (largest:
zone swing 0.055, whiff −0.045, strikeouts −0.043, xwOBA 0.035). At 0.055 the most a single
skill could remove is 0.3% of that group's squared error, about 0.03% overall.

| Inputs | Minor-league Statcast 50+ PA | ... under 100 MLB PA | Everyone who played |
|---|---|---|---|
| none: production RMSE | 20.74 | 24.23 | 17.89 |
| xwOBA | +0.19% | +0.06% | +0.09% |
| discipline (k, bb, chase, whiff) | +0.33% | +0.15% | +0.15% |
| contact quality (ev, hard, barrel, xwOBA) | +0.55% | +0.48% | +0.25% |
| all fifteen | +0.94% | +0.78% | +0.46% |

Every set makes the held-out error worse, as with minor-league stuff for pitchers
(stuff_models.md): the model's translated minor-league lines (strikeout, walk, home-run rates,
ISO, BABIP, offense per 600) already carry what the pitch-level readings say. Phase 2 not built.

### Quality of pitches faced: ties (2026-12-06)

The quality of pitches a hitter faces varies and persists (season mean of the pitch_value_v2
stuff grade: spread 0.0009 runs per pitch across hitters with 1,000+ pitches, three times its
sampling noise; 0.73 from one season to the next), but before fitting it correlated only +0.015
(stuff) and +0.028 (stuff and location) with the offense model's error the next season.
scripts/eval_hitter_stuff.py, against production (×1, trained on everyone who played):
* **adjusted:** every skill's event value minus a linear expectation from the pitch's stuff grade
  (no location: where pitchers throw partly answers the hitter's own skill), slope per skill
  pooled over seasons (whiffs +2.4 per unit of stuff, exit velocity −52);
* **faced:** production plus hl_stuff_faced, the half-life average of the stuff faced (derived
  half-life about 290 pitches).

| | 2012–26 | 2016–26 | 2022–26 | Old 100+ PA cut |
|---|---|---|---|---|
| Production | 18.155 | 18.265 | 17.888 | 16.191 |
| Adjusted | 18.167 (+0.07%) | 18.282 (+0.09%) | 17.901 (+0.07%) | 16.206 |
| Faced | 18.163 (+0.04%) | 18.276 (+0.06%) | 17.908 (+0.11%) | 16.201 |

Every season within ±0.16 (refit noise). The target is the hitter's unadjusted offense, and a
hitter keeps facing much the same pitching (division, lineup spot, how he is pitched), so the
unadjusted history already predicts it. Not adopted.
