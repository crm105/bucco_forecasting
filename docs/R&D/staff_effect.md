# Staff effect: pitchers do better on better-projected staffs

Status: open research question, worth a deeper study outside the forecast. The forecast work
(staff inputs to the pitcher rate model) is on branch `pitching-compression-sources`.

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
