# Decline from peak in raw Statcast skills: ceiling check (2026-12-10)

**Status: no room. No measure passes the ceiling check. Fastball velocity is the only
consistent signal (9 of 9 seasons) and is worth at most 0.2% of pitcher rate error in sample.
Not built.**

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
