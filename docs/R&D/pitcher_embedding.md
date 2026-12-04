# Pitcher arsenal embeddings (2026-12-02)

## Why

The pitcher models' only "stuff" inputs are eight Statcast measures from three pitch types:
fastball speed (the faster of four-seam and sinker), slider speed, four-seam and sinker spin and
induced vertical break, slider spin and horizontal break (`ml_statcast_features`), each as three
lags, a three-season average, last season minus the season before, and two shrunk averages.
Nothing describes changeups, curveballs, splitters, cutters or sweepers, how often any pitch is
thrown, or how the pitches relate to each other (speed gap between fastball and changeup,
movement separation).

Where it should matter: by prior MLB innings, `ml_il_sim` over-projects pitchers with 1-100 MLB
innings in the last three seasons (rate bias +0.12 WAR per 180, about 27 WAR a season too much
across the league; Steamer is better there on rate and playing time), and under-projects
pitchers 23 and younger (-0.19). Rookies are rated without bias but cover few innings. Results
(strikeouts, walks, home runs) need hundreds of batters to settle; speed and movement settle in
a few outings. For established pitchers the lagged results already carry the signal, which is
why Statcast gave pitchers nothing in the first test ([statcast_rates.md](statcast_rates.md)).

The question: does a fixed-length description of each pitcher's whole arsenal improve the
player-level rate (and innings) holdout, above all for thin-history pitchers?

## Data

Baseball Savant's custom pitcher leaderboard gives, per season and pitcher (every pitcher with
a PA against), for ten pitch types: usage (share of pitches), average speed, spin, horizontal
break and induced vertical break. Pitch types: four-seam (FF), sinker (SI), cutter (FC), slider
(SL), sweeper (ST), slurve (SV), curveball (CU), changeup (CH), splitter (FS), knuckleball (KN).
Also arm angle, from 2020. Release extension is not on this leaderboard.

Share of pitchers with 100+ PA against who have each pitch type:

| Season | FF | SI | FC | SL | ST | CU | CH | FS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2015 | 0.95 | 0.86 | 0.34 | 0.76 | 0.01 | 0.72 | 0.86 | 0.09 |
| 2022 | 0.97 | 0.76 | 0.36 | 0.75 | 0.25 | 0.61 | 0.78 | 0.11 |
| 2026 | 0.96 | 0.82 | 0.50 | 0.72 | 0.49 | 0.56 | 0.70 | 0.19 |

The labels drift: the sweeper went from almost nobody to half the league, partly real (the
pitch spread) and partly relabelling of sliders and curveballs. Tracking changed in 2020
(TrackMan to Hawk-Eye), and spin fell in 2021 with the sticky-substance checks. A representation
keyed to pitch-type labels and raw units inherits all of this.

## Normalization

* **Handedness.** Horizontal break is mirrored for left-handers (throwing hand from
  `stg_mlb__people`), so positive is arm side for everyone.
* **By season.** Speed, spin and breaks are expressed against that season's league distribution
  of the same quantity, so league-wide velocity creep, the 2020 tracking change and the 2021
  spin drop come out. A season t-1 line is normalized against season t-1; nothing from the
  target season is used.
* **Relative to the pitcher's own fastball.** Many pitches are judged by contrast: a changeup's
  speed gap and drop below the fastball, a slider's sweep against the fastball's run. Each
  non-fastball pitch also gets its speed, induced vertical break and horizontal break minus his
  primary fastball's (the four-seam or sinker he throws more).

## Representations

### 1. Pitch groups (fixed, no learning)

Collapse the ten types into three groups: fastballs (FF, SI, FC), breaking balls (SL, ST, SV,
CU, KN) and offspeed (CH, FS). Cutters count as fastballs: most are thrown hard, and the
archetypes below do not need the choice. For each group: its usage share, and the usage-weighted
normalized speed, spin, horizontal and induced vertical break; for breaking and offspeed also
the differences from the primary fastball. Plus arm angle (normalized, from 2020) and the number
of pitch types thrown 5%+ of the time. About 25 numbers, built in dbt.

### 2. Arsenal archetypes (unsupervised)

Every pitch type a pitcher threw in a season is one point: normalized speed, spin, horizontal
break, induced vertical break, and its differences from the primary fastball (zero for that
fastball). A Gaussian mixture with K components (K chosen by BIC from 4-14) is fitted on the points
(pitches thrown 5%+ by pitchers with 50+ PA), with no pitch-type label. A pitcher-season becomes:

* **Mix**: usage-weighted soft membership over the K archetypes (sums to 1), so a sweeper sits
  wherever its speed and movement place it, whatever Savant called it;
* **Shape quality**: for each archetype, the usage-weighted standardized distance of his pitches
  from its centre along speed and movement (faster or more movement than the archetype's typical
  pitch), missing where he throws none.

The mixture uses only pitch physics, never outcomes, and is refitted for every target season on
the seasons before it (`arsenal.by_target`), so no target-season pitch shapes reach the
archetypes. BIC picks smaller mixtures with fewer seasons (6 for 2016, 14 by the 2020s), so
archetype numbers mean different things for different target seasons; each target season's
model sees one mixture.

### 3. Learned stuff model (later, only if 1 or 2 pays off)

A pitch-level model of whiff or run value from the pitch's physics relative to the fastball
(the Stuff+ idea), summed per pitcher. It needs pitch-by-pitch Statcast, about 700,000 pitches a
season. Neural set embeddings (DeepSets, autoencoders) are not tried: about 1,500 pitchers a
season against a target as noisy as FIP runs leaves too little to learn a representation from.

## Over time

Each representation enters the pitcher features the way the current Statcast inputs do:

* last season and the season before (lags 1 and 2), and a three-season average weighted by
  batters faced;
* **change**: last season minus the season before, per dimension; and for the archetype mix one
  number, the distance moved (half the summed absolute change in the mix: 0 unchanged, 1 a
  completely new arsenal), which flags an added pitch or a reshaped one;
* shrunk toward the league average (zero after normalization) by batters faced, as `scs{R}_`.

## Test

The frontier pitcher fits (`bucco fit-ml --targets pitchers`, walk-forward, tuned per target
season) with and without each representation:

| Variant | Inputs added |
| --- | --- |
| frontier | none |
| + groups | representation 1 |
| + archetypes | representation 2 |
| + both | 1 and 2 |

Scored on the player-level holdout, 2016-2026 without 2020, pitchers every variant predicts:
runs per 9 RMSE (centered by season, weighted by innings) and innings RMSE with its WAR-weighted
version; overall and by prior MLB innings in the last three seasons (debut, 1-100, 101-300,
over 300) and by age, with bias. Then team wins (`ml_il_sim`) as a check.

Adopted if the rate improves for the thin-history groups without hurting established
pitchers, and the wins backtest does not get worse.

## Results (2026-12-02)

No gain; not adopted. Player-level holdout, 2016-2026 without 2020, same pitchers for every
variant (`scripts/eval_pitcher_arsenal.py`):

| Runs per 9 RMSE | frontier | + groups | + archetypes | + both |
| --- | --- | --- | --- | --- |
| all (4,648) | 0.786 | 0.785 | 0.789 | 0.786 |
| 0 MLB IP in 4 seasons (517) | 0.937 | 0.938 | 0.937 | 0.938 |
| 1-100 MLB IP (1,376) | 0.845 | 0.843 | 0.847 | 0.845 |
| 101-300 (1,841) | 0.802 | 0.802 | 0.803 | 0.804 |
| over 300 (914) | 0.672 | 0.668 | 0.676 | 0.668 |
| 23 and younger (260) | 0.904 | 0.902 | 0.900 | 0.902 |

| Innings | frontier | + groups | + archetypes | + both |
| --- | --- | --- | --- | --- |
| RMSE | 36.12 | 36.22 | 36.22 | 36.28 |
| WAR-weighted | 0.469 | 0.471 | 0.470 | 0.472 |

Every rate difference is 0.004 or less, the thin-history groups the test was aimed at do not
move, and innings get slightly worse with each. Rate bias by group barely changes (23 and
younger: -0.074 frontier, -0.064 to -0.070 with arsenal inputs). The team-wins check was skipped.

The likely reason: mix and shape against the league say what a pitcher throws, not how well it
plays, and his results plus fastball velocity already carry what matters, even with thin
history. Representation 3 (a learned stuff model on pitch outcomes) is the remaining idea; it
needs pitch-by-pitch data and was not started. The groups and archetype code stays available
(`stuff=` in `pitchers.fit_and_save`), off by default.
