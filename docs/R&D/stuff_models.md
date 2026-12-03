# Stuff models: public Stuff+ first, homebrew only if it pays (2026-12-02)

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

## Step 1: public Stuff+ as a ceiling test

Add FanGraphs Stuff+, Location+ and Pitching+ to the pitcher rate model and score the
player-level holdout as in the arsenal test, with frontier read from cache. Used as a
**ceiling test, not a production input**: the look-ahead below makes it optimistic. If even
optimistic Stuff+ does not move the thin-history groups, a homebrew model will not, and the
pitch-level build is skipped.

### Availability

* On FanGraphs since March 2023 (announcement:
  [blogs.fangraphs.com](https://blogs.fangraphs.com/pitchingbot-and-stuff-pitch-modeling-are-now-on-fangraphs)).
  The models are Stuff+, Location+ and Pitching+ by Eno Sarris and Max Bay, now maintained by
  Sarris and Owen McGrattan, plus Cameron Grove's PitchingBot.
* Leaderboard seasons: **2020 onward, to confirm on extraction**. Neither the announcement nor
  the [primer](https://library.fangraphs.com/pitching/stuff-location-and-pitching-primer)
  states a first season. Hawk-Eye tracking began in 2020.
* MLB only; no minor-league values were found.
* The FanGraphs data endpoint rejects plain scripted requests, so extraction needs a browser
  export or similar. This is a one-off local test, not a recurring extract.

Usable target seasons: 2021-2026 (a target needs at least one prior Stuff+ season), with only
lag 1 for 2021 and lag 2 from 2022. That is a short window. Compare on 2022-26.

### Temporal leakage it creates

1. **The model's weights saw the future.** Stuff+ for a 2021 pitch comes from a model trained
   on pitches from 2021 on, and possibly later. A FanGraphs piece from 2023 says the model was
   trained on 2021-2022; later versions were retrained on more seasons. Its weights encode
   which shapes got good results in the seasons we score against. Within the backtest, a lag-1
   Stuff+ value for target 2023 was learned partly from 2023 outcomes, a direct leak.
2. **Retroactive revision.** When the model is revised, past seasons appear to be recomputed
   (to confirm). The values we download today are not what anyone could have seen at the time.
3. **League scaling.** 100 is the league average for a reference period. If that period
   includes later seasons, every season's scale is set with future data. This is milder, since
   rates are centered by season, but it is still a look-ahead.
4. **Not a leak:** using lagged pitcher-seasons (seasons before the target) as inputs. That part
   follows the same rule as every other feature.

Size of the bias: (1) is the large one. Stuff+ is trained on pitch run value, which is close to
the outcomes our rate target summarizes, in overlapping seasons. A gain from public Stuff+ is
therefore an upper bound. Only a walk-forward homebrew model can say how much survives.

## Step 2 (only if step 1 helps): leaderboard probe and homebrew

* Pitch-type results (whiff rate, run value) against the archetype or pitch-type norm, plus
  command (zone, edge, first-pitch strike rate), from Savant leaderboards. These are cheap and
  free of look-ahead.
* A homebrew stuff model fitted walk-forward on pitch-level Statcast, then applied to Triple-A
  pitches from 2023.

## Results

(To come.)
