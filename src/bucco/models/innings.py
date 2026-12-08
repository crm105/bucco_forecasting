"""The starting penalty: runs per inning a pitcher loses by starting rather than relieving,
fitted for every target season on earlier seasons (used by the staff optimizer).

The baseline-innings line that used to live here was retired with the Marcel models (see the
git tag `pre-cleanup`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PEAK_AGE = 27.0             # ages are centered here


def fit_start_penalty(history: pd.DataFrame, runs: str, before: int) -> float:
    """Runs per inning a pitcher loses by starting rather than relieving, from seasons before
    `before` (player_pitching_seasons: season, mlbam_id, age, games, gs, bf, outs, `runs`).

    Delta method, as for the age curves: for each pitcher with seasons s - 1 and s, the change
    in `runs` per batter faced against the change in his share of games started, with age and
    age squared as controls, weighted by the harmonic mean of the two seasons' batters faced.
    The slope (per unit of start share) is turned into runs per inning with the league's batters
    faced per inning. On 2012-2026 it is about 0.03 (0.27 runs per 9): fewer strikeouts and
    more home runs as a starter. Relievers moved to the rotation are usually the ones who were
    pitching well, so this is likely a little low. Fewer than 100 pairs: 0."""
    h = history[(history["season"] < before) & (history["bf"] > 0) & (history["games"] > 0)]
    h = h.assign(share=h["gs"] / h["games"], rate=h[runs] / h["bf"])
    cols = ["mlbam_id", "season", "age", "share", "rate", "bf"]
    pairs = h[cols].merge(h[cols].assign(season=h["season"] + 1), on=["mlbam_id", "season"],
                          suffixes=("", "_prev"))
    pairs = pairs[pairs["age"].between(20, 40)]
    if len(pairs) < 100:
        return 0.0
    a = pairs["age"].astype(float) - PEAK_AGE
    x = np.c_[np.ones(len(pairs)), pairs["share"] - pairs["share_prev"], a, a ** 2]
    y = (pairs["rate"] - pairs["rate_prev"]).to_numpy()
    w = np.sqrt(2.0 / (1.0 / pairs["bf"] + 1.0 / pairs["bf_prev"])).to_numpy()
    coef, *_ = np.linalg.lstsq(x * w[:, None], y * w, rcond=None)
    bf_per_ip = float(h["bf"].sum() / (h["outs"].sum() / 3.0))
    return max(0.0, -float(coef[1]) * bf_per_ip)


def start_penalties(history: pd.DataFrame, runs: str, seasons) -> dict[int, float]:
    """One starting penalty per target season, each fitted only on seasons before it."""
    return {int(t): fit_start_penalty(history, runs, int(t)) for t in sorted(set(seasons))}
