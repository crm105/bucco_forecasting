# Towards a better stuff model (plan, 2026-12-07)

Status: plan, nothing built. Follows [stuff_models.md](stuff_models.md) (versions 1 and 2, pitch
parts, recent form) and [pitching_value_beyond_fip.md](pitching_value_beyond_fip.md).

## Aims

1. **A better stuff model in its own right.** Per-pitch predictions closer to what happens, with
   less of the noise that does not belong to the pitcher, and grades that settle in fewer pitches.
2. **A better measure of pitcher talent than FIP, for forecasting.** An estimate of how a
   pitcher's pitches translate into strikeouts, walks and home runs that the rate model can use,
   above all for pitchers with little MLB history.

So far the stuff models measure a real skill (stuff grade r 0.79 from season to season) but tie
the frontier on the forecast. Versions 1 and 2, pitch groups and pitch parts as added inputs all
tied, and minor-league stuff failed its ceiling check. Recent form and pitch parts in place of raw
Statcast were adopted as ties. This note sets out why, where the current model is noisy, and the
work in order, each step with a test and a point to stop.

## FIP, and what "better than FIP" can mean

### What FIP is

The rate model's target and every pitcher's WAR are FIP-based (pitcher_components.md). Against
the league's rate per batter faced, each strikeout is worth +2/9 of a run (0.22), each walk or
hit batter −3/9 (0.33), each home run −13/9 (1.44), and the rest is innings per batter. These
weights are not arbitrary. They are, roughly, the average run value of each event compared with a
ball in play, and changing them changes little. What makes FIP a weak measure of talent is what
it counts:

- **Outcomes, not propensities.** It counts what happened, and those events are rare per batter.
  Marcel's fitted shrinkage was 300 batters faced of league average for strikeout rate, 1,200 for
  walks and 2,400 for home runs: a strikeout rate means something after a few hundred batters,
  a home-run rate takes years.
- **One event per batter, though skill acts on every pitch.** A plate appearance takes about four
  pitches, and each pitch's chance of a whiff or a called strike is evidence. Whiffs per pitch
  repeat at r 0.81 from season to season (pitch parts).
- **Every ball in play counts as average.** Contact quality is a skill too, but small and noisy;
  the FIP target credits it only through home runs.
- **Home runs are mostly luck in one season** and carry the largest weight: three-quarters of the
  target's sampling noise.

### Two jobs: the yardstick and the talent estimate

**The yardstick** is what the forecast predicts and what WAR counts. It stays FIP-based, for
reasons already tested: other measures describe team wins at most 0.15 wins better, the
contact-quality ones worse, and training on expected instead of actual home runs tied
(pitching_value_beyond_fip.md).

**The talent estimate** is what we know about a pitcher before the season. It is not FIP. The
rate model learns it from about 240 inputs: four seasons of FIP's parts with minor-league lines,
contact against, the pitch-parts grades and more. "How a pitcher's stuff translates into
outcomes" belongs here: how far his pitches should move our estimate of his strikeout, walk and
home-run rates, and how that weight falls as his record grows. This note is about the talent
estimate.

### Why better stuff measures show small forecast gains

The yardstick is noisy. On the rate model's own target (30+ IP, 2016–26, calibration.md):

| | MSE | Share |
|---|---|---|
| Total (RMSE 0.791) | 0.626 | 100% |
| Sampling noise of one season of FIP | 0.355 | 57% |
| Excess: estimation error plus real change in talent | 0.270 | 43% |

- A perfect preseason talent estimate would still score about 0.60 RMSE, against 0.79 now. Part
  of the excess is change during the season, which no preseason measure sees.
- The room is in thin history. Pitchers with 0–100 prior MLB IP have an excess of 0.32 against
  0.23 for those with over 300. Closing that gap completely is worth about −2.3% RMSE overall
  (31% of innings × 0.09 MSE). That is the best case for stuff, and earlier versions got none of
  it.
- So a real improvement in the talent estimate shows as a few percent at most on the forecast.
  New measures are also judged on a less noisy yardstick (Step 1).

### Stuff in FIP's units

The grades are runs saved per 100 pitches. The rate model has to learn how they map onto FIP's
parts, from about 3,500 pitcher-seasons, beside strikeout and walk history that already explain
most of it. A more direct route translates each pitcher's pitches into the events FIP counts.

A plate appearance is a walk through the count. Each pitch ends in one of six ways, and each
moves the count or ends the plate appearance:

| Pitch outcome | Count | Ends the plate appearance |
|---|---|---|
| Ball | balls + 1 | walk at four balls |
| Called strike, whiff (foul tips included) | strikes + 1 | strikeout at three strikes |
| Foul | strikes + 1, stays at two strikes | |
| In play | | ball in play |
| Hit batter | | hit batter |

Average a pitcher's predicted outcome probabilities over his pitches in each of the 12 counts and
this is a Markov chain. Its end states give his expected strikeouts, walks plus hit batters and
balls in play per batter faced. A home-run part on contact (the chance of a home run given a ball
in play, from the same exit-speed and launch-angle bins as contact quality) adds home runs per
batter. Together these are FIP's parts per batter faced, estimated from every pitch he threw: a
FIP from expected rather than observed events, with the same weights.

- **Two versions, as now:** his pitches at league locations (stuff) and at his own locations
  (pitching). The gap between them is command.
- **Same units as his actual rates,** so they can be read side by side (stuff that implies a 28%
  strikeout rate against an actual 22%), and the rate model gets them in the units of the FIP
  parts it already uses.
- **Thin counts:** counts with few of his pitches (3–0) use his pitches there shrunk toward his
  overall mix.
- **Check first:** the pitching version should reproduce actual same-season strikeout and walk
  rates on average, and closely across pitchers.

From the parts model this needs all five part probabilities per pitch at actual and league
locations (the pitch files keep only whiffs and called strikes per pitch, at league locations),
hit batters as their own outcome (now counted as balls), and the home-run part.

## Where the current model is noisy

| Source | What the model has now | Why it adds noise | Step |
|---|---|---|---|
| Sequencing within the plate appearance | Each pitch graded alone; the count is the only memory | A batter's timing and expectation come from what he just saw: speed and movement contrast, a pitch that starts like the last one and breaks away, eye level. Today that value is credited to the pitch's physics | 3 |
| Times through the order, pitch count | Absent | Batters have seen the arsenal; fatigue | 3 |
| Batter quality | Pitch-parts targets are raw (version 2 subtracted the batter's average) | A whiff depends on who swings; matters most for relievers, who face fewer and more selected batters | 4 |
| Batter side | Same side is an input; grades use the sides he actually faced | A matchup reliever's grade carries his usage | 4 |
| Game state | Absent | Pitching from the stretch with runners on; approach by inning and score | 4 |
| Five separate models | Each fitted on its own subset (whiffs among swings, and so on), then multiplied | One outcome per pitch is modeled as five; errors in sparse corners compound | 5 |
| Contact as one number | Mean runs of its exit-speed and launch-angle bin | Home runs, FIP's noisiest part, are a tail of contact, not its mean | 2, 5 |
| Fit | 400,000 of about 1.7 million pitches per fold model; settings from version 1, never tuned; never scored per pitch | An underfitted model blurs interactions toward the mean | 1 |
| Location draws | 4 (parts) or 8 random draws per pitch | Monte Carlo noise in stuff, never measured | 1 |
| Pitch labels | Savant's types set the primary fastball, arsenal gaps and draw groups | Label drift. Checked 2026-12-07: sweepers are labeled back to 2015 and rise smoothly (0.1% of pitches in 2015 to 8.3% in 2026), with no break in 2023. Low priority | none |

## The work, in order

### Step 1: yardsticks and the baseline

No model changes; this is the instrument.

- **Pitch level.** Out-of-fold log-loss of each part and of the six-way outcome, contact-quality
  RMSE, and calibration by decile, for the current parts model. None of the stuff models has
  been scored this way.
- **Fit.** The same with 400,000, 800,000 and all fitting pitches and more trees, on one window
  (grading 2024). If more data or trees lower log-loss, that is the baseline before anything
  else is compared.
- **Location draws.** One season graded at 1, 4, 8 and 16 draws with different seeds: the spread
  between draws against the spread between pitchers.
- **Talent level (the reliability yardstick).** Pitcher-seasons binned by batters faced (under 150,
  150–300, 300–600, 600+): how well each measure in season s predicts strikeout, walk plus
  hit-batter and home-run rates and FIP runs in s + 1. Candidates: actual rates, the current
  grades, the stuff-implied rates after Step 2, and blends fitted walk-forward. This shows a
  talent measure's value without the forecast's noise, and answers the question directly: after
  how many batters does a pitcher's record outweigh his stuff?
- **Development loop.** Develop on two or three graded seasons; grade every season (about an hour
  per variant) only to evaluate a finished version.

### Step 2: stuff in FIP's units

- Regrade pitch parts saving every part probability at actual and league locations, with hit
  batters split out and the home-run part added (about an hour).
- Build stuff-implied and pitching-implied strikeouts, walks plus hit batters, home runs and balls
  in play per batter faced, per pitcher-season.
- Check same-season calibration against actual rates.
- Reliability yardstick: below how many batters faced does the stuff-implied strikeout rate beat
  the actual one for predicting next season? The same for walks and home runs.
- Forecast: the implied rates (last season and three seasons, shrunk) in place of the current
  pitch-parts inputs, then beside them.
- **Go on** if the implied rates beat the current grades on the reliability yardstick. Production
  adoption only on the forecast criteria.

### Step 3: sequencing, cheaply

Inputs added to the parts models, all from fields already in the pitch cache (`game_pk`,
`at_bat_number`, `pitch_number`):
- the previous pitch in the plate appearance: its group, speed, movement and location differences,
  and whether it is the same type (missing on first pitches);
- the pitch number in the plate appearance, times through the order, and the pitcher's pitch
  count in the game.

Four checks, each a place to stop:
- **(a) Pitch level:** does log-loss fall? If not, stop.
- **(b) Noise:** are stuff grades from the sequence-aware model steadier (split-half, next season)?
  Part of a pitch's value is its setup, which today is credited to its physics.
- **(c) Skill:** a sequencing grade, value with his actual previous pitches minus value with
  previous pitches drawn from the league at the same count (as locations are drawn now). Does it
  repeat from season to season? Beside it, a direct measure of predictability: the entropy of his
  pitch choice given the count and the previous pitch.
- **(d) Ceiling:** the sequencing grade's correlation with the frontier's rate error the next
  season, turned into the largest possible RMSE gain.

A persistent sequencing grade with a ceiling above refit noise sends Step 6 forward. A pitch-level
gain without a persistent grade still counts, through (b): cleaner stuff.

**Done 2026-12-08: [pitch_sequencing.md](pitch_sequencing.md).** Previous-pitch setups (including
tunnel distances) and the pitch number in the plate appearance. Times through the order, pitch
count in the game and the pitch-choice entropy were not tried.
- (a): log-loss falls 0.2% after the first pitch, 1% on the called strike.
- (b): stuff is no steadier.
- (c): sequencing repeats (0.47 season to season), about an eighth the size of stuff.
- (d): ceiling 0.02%, and the rate refits tie.

Step 6 does not go forward on the forecast criterion.

### Step 4: context in the trees

- **Batter:** his prior-season swing, chase, whiff and contact rates (shrunk, no look-ahead) as
  inputs, graded against the league's batters as locations are now.
- **Side:** grades against same-side and opposite-side batters separately, and a stuff grade at
  the league's mix of sides.
- **Game state:** runners on, inning and score as inputs, graded at league-typical values.
- Each judged at pitch level, then on grade stability; keep what helps.

### Step 5: one model of the pitch outcome

The parts are not five separate outcomes. Each pitch has one outcome of six, and the parts model
factors its probabilities into a chain of conditionals, each fitted on its own subset.

- **(a) One multiclass tree model** over the six outcomes (scikit-learn, no new library). Its
  probabilities are coherent by construction. Compared with the chained parts on log-loss, it
  tests whether modeling the outcomes jointly helps by itself.
- **(b) A multi-task network:** one shared backbone (an MLP to start) with heads for the six-way
  outcome and for contact (exit speed and launch angle jointly, giving contact value and
  home-run chance). The case for it:
  - frequent outcomes (swing or take, on every pitch) shape the shared layers that rare ones
    (home runs, hit batters) rely on;
  - it is smooth across location;
  - it is the natural base for a sequence encoder and batter context.

  It needs PyTorch (not installed); it runs on the M1 (MPS). Same fitting scheme as the trees
  (seasons s − 2 to s, out of fold by pitcher): a model that has seen a pitcher can recognize him
  by his release and shape, and would grade his results rather than his stuff.
- Compared with the best tree model from Steps 1–4 at pitch level first; carried forward only if
  it wins there.

### Step 6 (only if Step 3 finds a persistent skill with room in the forecast): a sequence model

Step 3 found the skill but no room (2026-12-08); this step stays for describing pitchers, not for
the forecast.

A small causal transformer (or recurrent network) over the pitches so far in the plate appearance,
as an encoder in the Step 5 network, in place of the hand-built previous-pitch inputs. The
sequencing grade as in Step 3, with league sequences swapped in.

## How each step is judged

Four levels, in order. A change goes to the next level only if it helps at the one before. Aim 1
is met at levels 1–2; aim 2 needs levels 3–4.

1. **Pitch:** out-of-fold log-loss (outcome), RMSE (contact), calibration.
2. **Grade:** split-half and next-season reliability (300+ pitches both seasons).
3. **Talent:** the reliability yardstick (next-season strikeout, walk and home-run rates and FIP
   runs, by batters faced).
4. **Forecast:** rate RMSE (30+ IP, 2016–26), seasons better, relievers, 0–100 prior MLB IP, age
   25 and under, and the share of the excess (0.270) removed. Team backtest after.

Adoption as usual: is it real (consistent across seasons, with a mechanism), against compute added
to the fast loops. Grading runs once a season, outside `fit-ml`; only the rate refit is in the
fast loop.

## Not planned

- **A Set Transformer over the arsenal** (suggested with the sequence model). Arsenal mix and
  shape failed as pitcher inputs (pitcher_embedding.md), and version 2's arsenal gaps added
  nothing. An arsenal encoder can be added to the Step 5 network later at little cost.
- **Catcher and umpire in called strikes.** Framing is closed in every form for pitcher rates
  (2026-12-06, oracle ceiling 0.3%), and ABS challenges are shrinking it.
- **A new yardstick.** Tested in pitching_value_beyond_fip.md.
- **A fixed location grid in place of draws,** unless Step 1 finds draw noise that matters; the
  trees can use a grid as well as a network can.

## Compute

- **Grading:** pitch parts take about 6 minutes a season, so every graded season (2015–26 without
  2020) is about an hour per variant. Development runs on two or three seasons.
- **Network (Step 5):** a window of about 2 million pitches by about 30 inputs fits in 8 GB. Five
  fold models per graded season, 50 in all; time per fit unknown until one window is tried.

## Open decisions

- **Order of Steps 2 and 3.** Step 2 comes first here because it goes straight at aim 2 and gives
  Step 3 its talent yardstick; Step 3 is cheap enough to run beside it.
- **Adding PyTorch** for Step 5.
- **Adoption on a tie:** if the stuff-implied rates win on the talent yardstick but tie on the
  forecast, whether they replace the current pitch-parts inputs (as recent form was adopted to
  open a path).
