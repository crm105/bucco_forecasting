"""Recent form in stuff: an optional pitcher input (docs/R&D/stuff_models.md).

From each graded pitch of pitch_value v2 (out of fold, PITCHES_OUT), per pitcher-season: the
stuff grade (runs saved per 100 pitches) weighted toward his last pitches (half-life HALF_LIFE
pitches) minus his full-season stuff grade, each shrunk to league average (0) by SHRINK pitches
(the recency-weighted one by the same share of its weight). Positive: his stuff was better late
in the season than over all of it. With his pitches graded (rf_n).

Inputs for target season t come from the last season before t with grades (2020 has none), so
nothing after the season before is used: a forecast for t needs season t-1 graded
(`bucco grade-pitches`). HALF_LIFE 250 was the best window across targets for
starters and relievers alike (scripts/scan_recent_windows.py, at the git tag `pre-cleanup`).
"""

from __future__ import annotations

import pandas as pd

HALF_LIFE = 250.0
SHRINK = 300.0
FEATURES = ["rf_stuff_hl250", "rf_n"]


def season_form(p: pd.DataFrame) -> pd.DataFrame:
    """mlbam_id, rf_stuff_hl250, rf_n from one season's graded pitches."""
    p = p.sort_values(["mlbam_id", "game_date", "game_pk", "at_bat_number", "pitch_number"])
    g = p.groupby("mlbam_id")
    n = g.size()
    k = g.cumcount(ascending=False)
    w = 0.5 ** (k / HALF_LIFE)
    den = w.groupby(p["mlbam_id"]).sum()
    recent = (p["stuff"] * w).groupby(p["mlbam_id"]).sum() * 100 / (den + SHRINK * den / n)
    full = g["stuff"].sum() * 100 / (n + SHRINK)
    return pd.DataFrame({"rf_stuff_hl250": recent - full, "rf_n": n}).reset_index()


def features() -> pd.DataFrame:
    """season (the target), mlbam_id and FEATURES."""
    from bucco.models.ml import pitch_value_v2 as v2

    files = sorted(v2.PITCHES_OUT.glob("season=*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"no per-pitch grades in {v2.PITCHES_OUT}: run "
            "`bucco grade-pitches`")
    rows = []
    for f in files:
        s = int(f.stem.split("=")[1])
        if s == 2020:                           # shortened: 2021 reads 2019
            continue
        p = pd.read_parquet(f, columns=["season", "mlbam_id", "game_date", "game_pk",
                                        "at_bat_number", "pitch_number", "stuff"])
        rows.append(season_form(p).assign(season=s + 1 + (s + 1 == 2020)))
    return pd.concat(rows, ignore_index=True)[["season", "mlbam_id", *FEATURES]]
