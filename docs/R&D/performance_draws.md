# Learned PA as a midpoint: uncapped lineups with injury and performance draws (2026-12-10)

**Status: not adopted; production (hitters at their learned PA) unchanged. Removing the cap
ties on wins and moves too many PA to the best-projected hitters. Realistic performance draws
make the forecast clearly worse (9.29 → 9.43, t 3.1). Through the optimizers, every bad draw
goes to a free replacement player, an option real teams do not have.**

Question (the user's): instead of capping each hitter at his learned PA, let the optimizers
treat learned PA and IP as a midpoint, giving more or less as injuries and performance unfold.
Do the allocations come out realistic, and does the forecast improve?

Code: `injury_sim` gains performance draws (`perf`, off by default) and per-draw playing time
(`keep_draws`); `PlayerData(perf_draws=..., keep_draws=...)`. Scripts:
`docs/R&D/scripts/perf_draws_calibrate.py`, `perf_draws_run.py`, `perf_draws_score.py`.
Caches: `data/cache/derived/player_projections/pd_*.pkl`, `data/cache/derived/ablations/pd_*`.

## Performance draws

In each draw, a player's season rate misses his projection by a persistent part plus sampling
noise that shrinks with playing time. Both are fitted on the frontier's own misses, 2012–26
without 2020, season-centred:

**Spread of actual minus projected rate: var = tau² + s² / playing time**

| | tau (persistent) | Noise at 600 PA / 180 IP | Fit |
| --- | --- | --- | --- |
| Hitters, offense runs per 600 | 10.4 | 9.4 | within 0.6 runs/600 in all six playing-time bins |
| Pitchers, runs per 9 | 0.33 | 0.48 | within 0.06 in all six bins |

Teams act on k × the drawn miss (what they see of it in season); WAR accrues at the full drawn
rate. k was chosen so that simulated playing time responds to performance as real playing time
does. Real target: the slope of (actual − learned playing time) on the season's rate miss, among
players with learned ≥ 100 PA or 20 IP and actual ≥ 50 PA or 15 IP.

**Calibration on 2016, 2019, 2023, 2025 (slope: PA per run/600, IP per run/9)**

| k | Hitters | Pitchers |
| --- | --- | --- |
| 0 | 0.0 | −0.1 |
| 0.25 | 1.3 | 2.7 |
| 0.5 | 2.4 | 4.3 |
| 1 | 4.2 | 5.5 |
| Real seasons | **3.3** | **10.6** |

Kept: k = 0.75 for hitters and 1 for pitchers. Even with full knowledge, the staff optimizer
reaches only half of real teams' response: its fatigue curve is too stiff.

## Results

Variants, all with team batting from the lineup optimizer, the same projections and the same
injury seeds: `pd_capped` (the old frontier: each hitter capped at his drawn learned PA;
reproduces 9.303), `pd_uncapped` (no cap, injury draws only) and `pd_perf` (no cap, injury and
performance draws). Pitchers had no learned-IP cap to begin with, so `pd_capped` and
`pd_uncapped` pitch identically.

**Wins backtest, 2012–2026 without 2020. Negative t is better than production.**

| | Wins RMSE | MAE | 80% cover | Seasons better | t |
| --- | --- | --- | --- | --- | --- |
| Production (learned PA) | **9.289** | **7.40** | 79% | | |
| Capped optimizer | 9.303 | 7.42 | 79% | 6 of 14 | +0.5 |
| Uncapped | 9.30 | 7.41 | 80% | 6 of 14 | +0.4 |
| Uncapped + performance draws | 9.43 | 7.55 | 77% | 3 of 14 | **+3.1** |

**Player and team error, RMSE. PA error in WAR counts each PA missed at the player's projected
rate.**

| | Hitter PA | Hitter PA in WAR | Pitcher IP | Team batting WAR | Team pitching WAR |
| --- | --- | --- | --- | --- | --- |
| Production | **79.4** | 0.235 | **21.5** | **6.13** | **4.67** |
| Capped optimizer | 81.1 | 0.233 | **21.5** | 6.17 | **4.67** |
| Uncapped | 83.5 | **0.231** | **21.5** | 6.15 | **4.67** |
| Uncapped + performance | 82.2 | (0.292) | 21.9 | 6.28 | 4.75 |

With performance draws, a player's mean rate over the draws is weighted toward the draws in
which he played more, so its "in WAR" figures are not comparable; raw PA and IP are.

### How PA are allocated

**Mean PA per rostered hitter (0 if none), by projected WAR per 600**

| Projected WAR/600 | Learned | Actual | Capped | Uncapped | + performance |
| --- | --- | --- | --- | --- | --- |
| below 0 | 146 | 130 | 24 | 20 | 63 |
| 0–1 | 198 | 193 | 164 | 151 | 138 |
| 1–2 | 270 | 271 | 262 | 278 | 256 |
| 2–3 | 390 | 400 | 385 | 442 | 423 |
| 3+ | 512 | 521 | 508 | 566 | 560 |

Uncapped, the optimizer gives the best-projected hitters 45 PA a season more than they get.
Team totals to listed hitters do match reality (5,586 against 5,583 per team; capped 5,195).
This is the projection selection effect: the highest projections run hot, so
leaning on them overshoots. It still cuts hitters projected below replacement to 20 PA (real
130).

**Spread of PA minus learned: sd (10th / 50th / 90th percentile), rostered hitters, by learned
PA**

| Learned PA | Actual | Capped | Uncapped | + performance |
| --- | --- | --- | --- | --- |
| 0–100 | 105 (−80 / −32 / +157) | 29 | 34 | 49 (−84 / −16 / +43) |
| 100–250 | 146 | 72 | 85 | 118 |
| 250–400 | 167 | 113 | 137 | 193 |
| 400–550 | 152 (−232 / +29 / +171) | 137 | 163 | 208 (−341 / +80 / +220) |
| 550+ | 122 | 134 | 143 | 161 |

Performance draws bring the middle of the roster close to the real spread, but they get both
ends wrong:
* **Regulars swing too far.** A bad draw costs a regular more than it does in reality (10th
  percentile −341 against −232). Real teams stay with an established hitter longer than an
  optimizer that sees a free replacement-level option.
* **Fringe players get no upside.** Hitters with under 100 learned PA reach +43 at the 90th
  percentile, against +157 in reality. The relative fatigue curve prices extra PA by the ratio
  to the player's own learned PA, so a 60-PA player cannot absorb 300 PA however well he hits.
  In reality those are the call-ups who win a job.

**Pitching.** With performance draws, listed pitchers throw 1,039 IP per team against 1,285
in reality (learned 1,293; without the draws 1,165). The downside of a bad draw goes to the
free replacement placeholder, while the upside is capped by fatigue and the 220/100-IP caps.
IP error rises (21.5 → 21.9) and team pitching error with it.

## Why the forecast gets worse

Both optimizers can hand any player's time to an unlimited replacement-level player at 0 WAR.
With performance draws this becomes an option that only pays off: a team keeps a good draw and
discards a bad one. Teams with many uncertain players gain the most, regardless of how good
their actual fill-ins are. Real teams can't do this: their fill-ins are themselves uncertain,
and they are slow to bench established players. The 2027 forecast moves 0.8 wins per team on
average (at most 2.2). Pirates 80.4, against production's 79.8.

## What would make the draws realistic (not done)

1. **Fill-ins as a pool with its own draws.** Replace the free replacement player with the
   organization's depth: rated by the learned off-roster rates and drawn like everyone else.
   This removes the one-sided option.
2. **Fatigue anchored on a role, not on the player's own learned PA.** Then a fringe player who
   draws well can take a regular's time.
3. **A stickiness term**: a cost to moving PA or IP away from the Opening Day plan, fitted to
   the real response (the hitter bottom fifth, the pitcher slope of 10.6).

Even then the gain is uncertain. The ceiling check before this test found that learned playing
time misses barely correlate with quality against teammates (hitters +0.05, pitchers −0.07).
