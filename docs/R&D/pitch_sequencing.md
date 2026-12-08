# Pitch sequencing: stuff, location and sequencing from one model (2026-12-07)

Step 3 of [towards_better_stuff_model.md](towards_better_stuff_model.md), taken further: sequencing
inside the pitch-parts model, a pitcher's value split into stuff, location and sequencing, and a
test of whether the sequencing grade lowers the pitcher rate model's error the next season.

## Mechanism

A batter's timing and expectation come from what he has just seen. The same pitch plays
differently after a pitch that looked like it out of the hand and then went elsewhere (a
tunnel), after a large change of speed or eye level, or after the batter has seen it twice
already. The pitch-parts model grades each pitch alone, so that value is now credited to the
pitch's physics and location, or lost as noise. Two questions:

1. **Noise:** does knowing the setup make each pitch's predicted outcome more accurate, and the
   stuff grade cleaner?
2. **Skill:** do pitchers differ, persistently, in the value their setups add, and does that
   predict next season beyond what the frontier already has?

## Model

`bucco.models.ml.pitch_sequence`, graded with `scripts/build_pitch_sequence.py` (both on the
`pitch-sequencing` branch, archived at the git tag `archive/pitch-sequencing`; not merged). The pitch-parts
model (version 2's inputs: physics, arsenal, location, count; five part models recombined into
expected runs) with 14 setup inputs:

- the previous pitch in the plate appearance (by the same pitcher; none for a first pitch):
  its group (fastball, breaking, offspeed) and whether it is the same type;
- this pitch minus the previous one: speed (mph), arm-side and vertical movement (inches),
  plate side and height (height as a share of the batter's zone);
- distances between the two pitches (inches) at the batter's decision point (0.17 seconds before
  the plate, about 24 feet, from Statcast's trajectory), at the plate and at release; a tunnel is
  a small first distance and a large second one;
- the pitch number in the plate appearance and how many of this type the batter has seen.

Only the pitcher's choices enter, never an earlier outcome: the count remains the only memory of
those. Fitting as pitch parts: season s graded by models fitted on seasons s − 2 to s, out of
fold by pitcher, 400,000 pitches per fold model.

## The decomposition

Each pitch is valued (expected runs saved, count-neutral) four ways:

| Value | Physics | Location | Setup |
|---|---|---|---|
| pitching | his | his | his |
| no_seq | his | his | league (drawn from pitches of the same group and count) |
| stuff | his | league | league (location and setup from the same league pitch) |
| own_order | his | his | his own pitches, randomly paired |

Per pitcher-season, runs saved per 100 pitches:

- **stuff**;
- **location** = no_seq − stuff;
- **sequencing** = pitching − no_seq: his setups against the league's typical setups for that
  pitch. It credits what his arsenal makes possible (a large speed gap) as well as his choices.
- stuff + location + sequencing = pitching.
- **ordering** = pitching − own_order, outside the sum: for own_order the previous pitch is
  replaced by one of his own pitches that season, to a batter on the same side, thrown at the
  previous pitch's count, and the setup is recomputed against it. His arsenal and his pitch mix
  by count stay; only the pairing is random. This is the choice of what to throw when.

Four draws each, as pitch parts. First pitches of a plate appearance have no setup: their
sequencing and ordering are zero.

## Results (2026-12-08)

All 11 seasons 2015–2026 graded (about 12 minutes a season against 7.5 without setups); the
model without setups (`--baseline`) graded for 2022, 2024 and 2025 to compare. Scripts:
`scripts/eval_pitch_sequence.py` (sections 1–4 below) and `scripts/eval_pitch_sequence_inputs.py`
(section 5).

### 1. Pitch level: setups make each pitch's prediction a little more accurate

Change in out-of-fold log loss with the setup inputs, pitches after the first of a plate
appearance (about 525,000 a season):

| | 2022 | 2024 | 2025 |
|---|---|---|---|
| swing | −0.25% | −0.18% | −0.20% |
| whiff given swing | −0.15% | −0.14% | −0.20% |
| called strike given take | −0.82% | −1.13% | −0.94% |
| foul given contact | −0.06% | −0.05% | −0.06% |
| six-way outcome | −0.21% | −0.20% | −0.21% |
| contact quality (RMSE) | +0.01% | +0.00% | −0.00% |

First pitches, which have no setup, are 0.03–0.09% worse on the six-way outcome (the cost of 14
empty inputs); all pitches together, 0.13–0.15% better. The gain is consistent across seasons but
small, and largest on the umpire's call. Part of that may be the umpire's own sequence (umpires
call a strike less often right after calling one) rather than anything the pitcher did.

**The stuff grade does not get cleaner.** Same pitcher-seasons, 2022, 2024 and 2025:

| | without setups | with setups |
|---|---|---|
| stuff, odd against even appearances | 0.901 | 0.896 |
| stuff, 2024 to 2025 | 0.752 | 0.750 |
| location, odd against even appearances | 0.605 | 0.604 |
| location, 2024 to 2025 | 0.586 | 0.578 |
| sd of stuff (runs per 100 pitches) | 0.291 | 0.279 |

About 4% of the spread in stuff moves to sequencing; what remains is no steadier.

### 2. Decomposition: sequencing is about an eighth the size of stuff or location

Runs saved per 100 pitches, pitcher-seasons with 300+ pitches (6,168):

| | pitching | stuff | location | sequencing | ordering |
|---|---|---|---|---|---|
| sd across pitchers (range by season) | 0.33–0.44 | 0.26–0.32 | 0.25–0.34 | 0.032–0.045 | 0.022–0.027 |
| correlation with stuff | +0.65 | | −0.16 | +0.13 | +0.14 |
| correlation with location | +0.64 | −0.16 | | +0.12 | −0.05 |
| correlation with sequencing | +0.28 | +0.13 | +0.12 | | +0.42 |

Sequencing is mostly its own thing: it is not a disguised stuff or location grade. Ordering (his
choice of what to throw when, against his own pitches in random order) is about two-thirds the
size of sequencing and overlaps it (+0.42): part of sequencing is the arsenal's spread, part the
choices.

2026's highest sequencing grades include Cam Schlittler, Daniel Palencia, Justin Lawrence (stuff
+0.49, location −0.99, sequencing +0.08) and Juan Morillo; the lowest include Dylan Dodd, Scott
Blewett, Kirby Yates and Graham Ashcraft (stuff +0.61, sequencing −0.10).

### 3. Stability: sequencing is a real skill

| | pitching | stuff | location | sequencing | ordering |
|---|---|---|---|---|---|
| odd against even appearances, same season (5,973, 150+ pitches each half) | 0.80 | 0.90 | 0.61 | 0.58 | 0.39 |
| season to season (3,862 pairs, 300+ pitches both) | 0.68 | 0.78 | 0.60 | 0.47 | 0.28 |

Sequencing's season-to-season correlation is 0.39–0.54 in every pair of seasons. Its persistent
part is about 0.037 × √0.47 ≈ 0.025 runs per 100 pitches, about 0.04 runs per 9 innings; stuff's is
about 0.26 per 100 pitches.

### 4. Ceiling: almost nothing left in the frontier's error

Last season's grades against the frontier's rate error the next season (30+ IP, 4,648
pitcher-seasons 2016–2026, frontier RMSE 0.7915):

| input | r | t | max RMSE gain | r by season (2016–26) |
|---|---|---|---|---|
| sequencing, last season | +0.020 | +1.4 | −0.02% | from −0.08 to +0.10 |
| sequencing, three seasons | +0.010 | +0.7 | −0.00% | from −0.11 to +0.10 |
| ordering, last season | +0.001 | +0.1 | −0.00% | from −0.06 to +0.04 |
| ordering, three seasons | −0.013 | −0.9 | −0.01% | from −0.08 to +0.07 |
| stuff, last season | +0.031 | +2.1 | −0.05% | from −0.03 to +0.15 |
| location, last season | −0.042 | −2.9 | −0.09% | from −0.14 to +0.04 |

A linear correction on the four sequencing and ordering grades, each season held out, makes RMSE
0.05% worse (0.7915 → 0.7919), better in 4 of 10 seasons. Even a persistent 0.04 runs per 9 that
the frontier knew nothing about would be worth at most about 0.1% of a 0.79 RMSE, and the frontier
already sees part of it through last season's results.

### 5. Rate model: a tie

Production rate fit (production inputs, trained on everyone, refitted here on the same rows), the
same with the four sequencing grades added (plus_seq), and with the pitch-parts grades replaced
by this model's grades (seq_parts). Walk-forward, tuned per season; 2016 identical by
construction (no graded seasons to train on):

| RMSE, runs per 9 | production | plus_seq | seq_parts |
|---|---|---|---|
| 30+ IP, 2016–26 | 0.7916 | 0.7904 (−0.15%) | 0.7919 (+0.05%) |
| everyone, 2016–26 | 1.0153 | 1.0148 (−0.05%) | 1.0159 (+0.06%) |
| relievers | 0.8751 | 0.8726 (−0.28%) | 0.8726 (−0.29%) |
| starters | 0.7455 | 0.7450 (−0.06%) | 0.7476 (+0.28%) |
| 0–100 prior MLB IP | 0.8854 | 0.8841 (−0.14%) | 0.8837 (−0.19%) |
| age 25 and under | 0.8284 | 0.8297 (+0.15%) | 0.8295 (+0.12%) |
| seasons better than production (of 10) | | 5 | 5 |

By season (30+ IP), plus_seq moves −1.46% to +0.33%, seq_parts −0.69% to +1.02%. plus_seq's
−0.15% is nearly all 2022 (−1.46%), where the tuning picked a different leaf size (200 against
production's 100); without 2022 its seasons average about zero. Both are within refit noise.

## Verdict

**Decomposition: done. Forecast: no gain. Not adopted.**

- A pitcher's value now splits into stuff, location and sequencing that add up to his total.
  Sequencing is a real, persistent skill (0.47 season to season), separate from stuff and location,
  but about an eighth their size.
- Setups improve each pitch's prediction slightly (about 0.2% of the six-way log loss), but the
  stuff grade is no steadier for it, so sequencing is not the noise holding the stuff grade back.
- Next-season rate RMSE: a tie both ways, as the ceiling said. Against the adoption criteria: no
  real gain, 60% more grading time, and 14 more inputs per pitch. The production rate model keeps
  the pitch-parts grades.

For research, `bucco.models.ml.pitch_sequence` and its grades (who sequences well, and the setup
inputs as a starting point for a sequence model) are at the git tag `archive/pitch-sequencing`;
only this note was merged. A sequence model over the whole
plate appearance (two or more pitches back, batter's swings, a transformer) could find more
setup value per pitch, but would still have to beat this ceiling: a 1% rate gain would need about
three times more persistent sequencing value than measured here, and none of it already in last
season's results. Better targets for the stuff work are in
[towards_better_stuff_model.md](towards_better_stuff_model.md): stuff in FIP's units and credit
for contact.
