# Decline from peak in raw Statcast skills (2026-12-10)

**Status: built and fitted at the user's request despite the ceiling check; a tie, not
adopted. Wins 9.263 against production 9.289 (better in 8 of 14 seasons, t −0.77). Hitter
offense ties, hitter PA is slightly worse, pitcher rate is slightly worse, and pitcher innings is
slightly better (better in 6 of the 9 seasons the inputs reach). The group stays in the code as
the optional `"peak_decline"` input (off in production).**

Idea (the user's): for the skills that matter most, add each player's peak season, seasons since
that peak, and how far his recent level sits below it. Candidates: bat speed, sprint speed, exit
velocity, pitch velocity, spin.

What the models already see: each measure for the last three seasons, their average, the change
over two seasons and shrunk versions (`features.statcast`). Hitters also get a recency-weighted
half-life estimate of each skill, bat speed and exit velocity among them (`hitter_skills`), and
pitchers late-season stuff (`recent_form`). So a peak inside the last three seasons, and the
recent level, are already inputs. What is new is a peak 3+ seasons back. Bat speed is tracked
only from 2023, so its peak is always inside the window.

Check (`docs/R&D/scripts/peak_decline_ceiling.py`): Savant seasons from 2015 (100+ PA or
batters faced, season-centred), peak = best season before the target, decline = last season
minus peak. Misses are the production model's walk-forward rates minus actual, season-centred,
weighted by playing time (hitters 50+ PA, offense runs per 600; pitchers 15+ IP, runs per 9).
Ceiling = least squares of the miss on decline, seasons since peak, and decline × (peak 3+
seasons ago), in sample.

**Miss explained by decline from peak, target seasons through 2026 without 2020.
Positive correlation: players further below their peak did worse than projected.**

| Measure | Players scored | Peak 3+ seasons ago | Corr | Seasons positive | RMSE change (in sample) |
| --- | --- | --- | --- | --- | --- |
| Bat speed | 1,127 | 0 | +0.04 | 2 of 2 | −0.34% |
| Sprint speed | 3,661 | 1,183 | +0.02 | 6 of 9 | −0.06% |
| Exit velocity | 3,661 | 710 | +0.02 | 7 of 9 | −0.08% |
| Fastball velocity | 3,756 | 931 | +0.06 | **9 of 9** | −0.21% |
| Fastball spin | 3,755 | 698 | +0.01 | 6 of 9 | −0.10% |
| Slider velocity | 2,876 | 530 | +0.05 | 8 of 9 | −0.11% |

The models already capture nearly all of the decline. Every correlation has the expected sign,
so they under-react slightly, but the most a refit could recover is 0.1–0.3%, and less
walk-forward. Bat speed's −0.34% rests on two seasons and on information already in the window.
Fastball velocity is the one consistent lead: real (9 of 9), with a mechanism (arm decline), and
too small to move team pitching.

Reopen if: bat speed gains seasons (its peak then leaves the window, from about 2027 on), or a
pitch-level measure of decline (recent pitches against the peak season) shows a larger
correlation than the season-level one here.

## Built and fitted (2026-12-10)

The user asked to add every measure and to look for other signals (IVB) as well.
`bucco.models.ml.peak_decline` builds four inputs per measure: peak (`pk_`), seasons since peak
(`pks_`), last season minus peak (`pkd1_`) and the mean of the last two seasons minus peak
(`pkd2_`). It covers 11 hitter measures (bat speed, fast-swing rate, squared-up rate, sprint, EV,
hard-hit, barrel, xwOBA, zone contact, whiff, chase) and 18 pitcher measures (fastball, four-seam,
sinker, cutter and slider velocity; four-seam, sinker and slider spin; four-seam and sinker IVB;
slider horizontal break; whiff, K, BB, xwOBA, EV, hard-hit, chase). The group is optional:
`hitters.EXTRA` and `pitchers.EXTRA`, wired into offense, PA, pitcher rate and innings.

Extended screen (`peak_decline_ceiling.py`, all measures): velocities are consistent (fastball
and four-seam 9 of 9 seasons, sinker and slider 8 of 9), each at most about 0.3% in sample. IVB
shows nothing (four-seam corr +0.003, sinker +0.007). Pitcher BB decline has the wrong sign in 8
of 9 seasons (the model over-reacts to walk spikes, so a peak reference pulls the wrong way).

Fit (`docs/R&D/scripts/peak_decline_fit.py`): both families refitted walk-forward with the group
added to production's inputs, saved as `ml_hitters_peak.parquet` and `ml_pitchers_peak.parquet`
(production layout), then the frontier team backtest on them (`pd_peak`).

**Player holdout, peak-decline fit against production, 2012–26 without 2020 (lower is better)**

| Model | Production | Peak fit | Seasons better |
| --- | --- | --- | --- |
| Hitter offense, 100+ PA (runs/600) | 16.191 | 16.181 | 3 of 9 |
| Hitter PA (RMSE) | 145.74 | 146.10 | 4 of 9 |
| Hitter PA (WAR-weighted) | 0.4837 | 0.4845 | |
| Pitcher rate, 30+ IP (runs/9) | 0.7651 | 0.7665 | 3 of 10 |
| Pitcher innings (RMSE) | 37.72 | 37.62 | 6 of 9 |
| Pitcher innings (WAR-weighted) | 0.4440 | 0.4422 | |

Seasons counted are those the inputs reach (Statcast from 2015, so targets from 2017; pitcher
rate differs from 2017, hitter models from 2018). Pitcher innings also moves in 2012–2016, where
the group is empty: that is refit noise (2015 moves 0.78 IP of RMSE with no new information),
the same size as the later gains.

**Team backtest, wins RMSE 2012–2026 without 2020:** production 9.289, peak fit 9.263; better
in 8 of 14 seasons, t −0.77. The gain is in team pitching WAR error (4.670 → 4.644); team
batting ties (6.133 → 6.134).

Effect on playing time. Hitter PA moves a lot without information: from 2018 the standard
deviation of the change is about 20 PA, and a quarter of hitters move more than 25 PA, with no
direction by playing-time band (mean change −0.9 to +1.8 PA). Pitcher innings moves less, by an
s.d. of 4–7 IP from 2017, against 2–8 IP in the seasons with no new inputs. Neither moves PA or IP
for a reason: the moves are a reshuffle of splits.

SHAP of the 2027 models: the new inputs are 1.1% of hitter offense (best rank 49, zone-contact
decline), 3.5% of hitter PA (sprint peak and two-season sprint decline at ranks 35 and 37), 5.3%
of pitcher rate (EV and fastball-velocity peak and decline at ranks 43–56) and 1.1% of pitcher
innings (cutter-velocity decline at rank 32). Plots: `data/cache/derived/peak_decline/`.

Not adopted: a tie on wins with no player-level gain on either own target that survives the
refit-noise check, for 116 more inputs. Reopen conditions above stand.
