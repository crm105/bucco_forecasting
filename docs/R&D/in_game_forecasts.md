# In-game forecasts: a possible future expansion (noted 2026-12-06)

Not started, and not related to the season forecast. This note keeps ideas that came up while
working on the season models, which matter much more pitch by pitch and plate appearance by
plate appearance than over a season.

## What it would be

A live forecast of one game: win probability, and the chance of each outcome of the next pitch
and plate appearance, from the game state (inning, score, outs, runners, count) and who is
playing (the batter, the pitcher, the bullpen left, the bench, the park, the umpire).

Public win-probability models use the game state and a league-average team. The gain available
to us is the players: our learned projections, and pitch-level models of each matchup.

## Why the season-model findings point here

Several things that wash out over a season do not wash out in one plate appearance:

* **Batter-pitcher interaction.** The same pitch thrown to Aaron Judge and to Jared Triolo has
  different expected outcomes, and it depends on their traits (a riding fastball up against a
  steep swing, a chase pitch against a free swinger). Over a season a pitcher faces a similar
  mix of batters, so a stuff grade can ignore it (pitch value v2's additive batter adjustment
  changed nothing). In a single matchup it is most of the question.
* **Sequencing and the times through the order.** How a pitch plays off the one before it, and
  how a starter fades the third time through. A season grade averages these away.
* **Bullpen and bench use.** Who will pitch the 8th, who pinch-hits, and when. The season model's
  staff optimizer and leverage work (leverage.md) give a starting point for who pitches when.
* **Umpire and catcher.** Framing and the called-strike zone (staff_effect.md: framing is small
  per pitcher over a season, but each called pitch moves the count). The ABS challenge system
  (2026 shows 24% fewer borderline takes) changes this.

## Where deep learning would fit

The season models' inputs are fixed tables, where gradient-boosted trees match neural networks
(stuff_models.md). In-game inputs are not:

* **Sequences:** the pitches of the plate appearance and the game so far, for a sequence model
  (a transformer or recurrent network) of the next pitch's type, location and outcome.
* **Embeddings:** learned vectors for batters and pitchers, so a matchup with no history borrows
  from similar players. The arsenal archetypes (pitcher_embedding.md) are a crude version.

## Building blocks already here

* Pitch-level Statcast since 2015 (data/cache/savant/pitches), with the catcher, umpire, count,
  runners and score on every pitch; minor-league pitches from 2021 (Triple-A in full from 2023).
* The pitch value models (pitch_value.py, pitch_value_v2.py), and pitch-part models if they are
  built (stuff_models.md, "Predict the parts of a pitch's value").
* Learned player projections (batting, pitching, playing time) to start each player's prior, and
  daily injury and roster data.
* delta_run_exp and win expectancy on every pitch for targets.

## Open questions before any work

* Is there a use: a live product, a betting-market comparison, or analysis of managers'
  decisions (did pulling a starter raise the win probability)?
* What to beat: public win probability tables and market odds; a calibration and log-loss test
  against them on held-out seasons.
* Latency and data: a live feed of the game state (MLB Stats API game feed) instead of the
  nightly Savant download.
* Compute: per-pitch models fitted on 8 million pitches, scored in milliseconds per pitch.
