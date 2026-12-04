"""Is pitch value descriptive, predictive, and additive? (docs/R&D/stuff_models.md)

Nested IP-weighted least squares on runs per 9 (FIP-based runs above average; each season
centered), pooled over target seasons 2016-2026 without 2020, pitchers with 30+ IP:

1. same season: this season's grades (joint value, stuff and location parts; then also by
   pitch group) against this season's runs per 9;
2. next season: last season's grades against this season's runs per 9, beside last season's
   runs per 9, alone and together (pitchers with 30+ IP both seasons);
3. on top of the frontier: the frontier's cached walk-forward prediction (not refitted),
   alone and with last season's grades (the three-season shrunk inputs).

R-squared is in-sample (a few parameters on thousands of rows) and, to check, out of sample:
fitted on half the pitchers, scored on the other half, 50 random splits.

    uv run python scripts/eval_pitch_value_premise.py [--version 1|2]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR
from bucco.models.ml import pitch_value as pv
from bucco.models.ml import pitch_value_v2 as pv2
from bucco.models.ml import pitchers
from bucco.models.ml.core import SHORTENED

EXPERIMENT = CACHE_DIR / "derived" / "arsenal_experiment"
TARGETS = [t for t in range(2016, 2027) if t not in SHORTENED]
PARTS = ["pv_rv100", "pv_stuff_rv100", "pv_location_rv100"]
GROUPED = [f"pv_{g}_{p}rv100" for g in pv.PITCH_GROUPS for p in ("", "stuff_", "location_")]
SPLITS = 50


def center(x: pd.DataFrame, cols, w) -> pd.DataFrame:
    """Each column minus its IP-weighted season mean; missing grades become 0 (average)."""
    x = x.copy()
    for c in cols:
        ok = x[c].notna()
        mean = (x[c].where(ok, 0) * w).groupby(x["season"]).transform("sum") \
            / (w * ok).groupby(x["season"]).transform("sum")
        x[c] = (x[c] - mean).fillna(0.0)
    return x


def r2(x: pd.DataFrame, cols: list[str], rng) -> tuple[float, float]:
    """In-sample and mean out-of-sample (half of the pitchers) weighted R-squared."""
    w, y, a = x["vol"].to_numpy(), x["y"].to_numpy(), x[cols].to_numpy()

    def fit(m):
        sw = np.sqrt(w[m])
        return np.linalg.lstsq(a[m] * sw[:, None], y[m] * sw, rcond=None)[0]

    def score(m, b):
        return 1 - np.average((y[m] - a[m] @ b) ** 2, weights=w[m]) / np.average(
            y[m] ** 2, weights=w[m])

    full = np.ones(len(x), bool)
    ids = x["mlbam_id"].unique()
    outs = []
    for _ in range(SPLITS):
        half = np.isin(x["mlbam_id"], rng.choice(ids, len(ids) // 2, replace=False))
        outs.append(score(~half, fit(half)))
    return score(full, fit(full)), float(np.mean(outs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, default=1, choices=[1, 2])
    args = ap.parse_args()
    grades = (pv2 if args.version == 2 else pv).load_grades()
    grades = grades[grades["pv_n"] >= 100]
    rows = pd.read_parquet(EXPERIMENT / "frontier_rate_rows.parquet")
    rows = rows[(rows["vol"] >= pitchers.MIN_RATE_IP) & rows["y"].notna()][
        ["season", "mlbam_id", "y", "vol"]]
    pred = pd.read_parquet(EXPERIMENT / "frontier_rate.parquet").rename(
        columns={"ml_runs9": "frontier"})
    rng = np.random.default_rng(0)
    out = []

    # 1. same season
    same = rows[rows["season"].isin(TARGETS)].merge(grades, on=["season", "mlbam_id"])
    same = center(same, ["y", *PARTS, *GROUPED], same["vol"])
    for name, cols in {"joint value": ["pv_rv100"], "stuff part": ["pv_stuff_rv100"],
                       "location part": ["pv_location_rv100"], "stuff + location": PARTS[1:],
                       "all nine group grades": GROUPED}.items():
        out.append(("1. same season", name, len(same), *r2(same, cols, rng)))

    # 2. next season, beside last season's results
    prev = rows.assign(season=rows["season"] + 1).rename(columns={"y": "y_prev",
                                                                  "vol": "vol_prev"})
    lag = grades.assign(season=grades["season"] + 1)
    nxt = (rows[rows["season"].isin(TARGETS)].merge(prev, on=["season", "mlbam_id"])
           .merge(lag, on=["season", "mlbam_id"]))
    nxt = center(nxt, ["y", "y_prev", *PARTS], nxt["vol"])
    for name, cols in {"last season's runs/9": ["y_prev"],
                       "last season's grades": PARTS[1:],
                       "runs/9 + grades": ["y_prev", *PARTS[1:]]}.items():
        out.append(("2. next season (30+ IP both)", name, len(nxt), *r2(nxt, cols, rng)))

    # 3. on top of the frontier
    feats = pv.features(grades)[["season", "mlbam_id", "pvsts_rv100", "pvlocs_rv100",
                                 "pvavg_n"]]
    fr = (rows[rows["season"].isin(TARGETS)].merge(pred, on=["season", "mlbam_id"])
          .merge(feats, on=["season", "mlbam_id"], how="left"))
    fr = center(fr, ["y", "frontier", "pvsts_rv100", "pvlocs_rv100"], fr["vol"])
    for name, cols in {"grades alone (3-season shrunk)": ["pvsts_rv100", "pvlocs_rv100"],
                       "frontier": ["frontier"],
                       "frontier + grades": ["frontier", "pvsts_rv100", "pvlocs_rv100"]}.items():
        out.append(("3. on top of the frontier", name, len(fr), *r2(fr, cols, rng)))

    table = pd.DataFrame(out, columns=["question", "predictors", "pitcher-seasons",
                                       "R2 in sample", "R2 held out"]).set_index(
        ["question", "predictors"])
    print(f"Pitch value version {args.version}; runs per 9 (FIP-based, centered by season), "
          f"IP-weighted, targets {TARGETS[0]}-{TARGETS[-1]} without 2020")
    print(table.to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
