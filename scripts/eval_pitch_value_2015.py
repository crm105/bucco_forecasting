"""Does 2015 pitch value explain what the frontier got wrong about 2016? (docs/R&D/stuff_models.md)

Grades 2015 pitchers with the homebrew joint pitch-value model (physics, location and count;
fitted on 2015, out of fold by pitcher; cached), then, on the frontier's cached walk-forward
runs-per-9 predictions for 2016 (from scripts/eval_pitcher_arsenal.py; not refitted), checks
each grade (the joint value, and its stuff and location parts):

* descriptive: its correlation with 2015 runs per 9;
* predictive: its IP-weighted correlation with the frontier's 2016 error (actual minus
  predicted, centered), and the RMSE of the frontier plus b x grade, b fitted on half the
  pitchers and scored on the other half (200 random splits), overall and by prior MLB innings.
  Pitchers without a 2015 grade keep the frontier prediction.

    uv run python scripts/eval_pitch_value_2015.py [--rebuild]
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR
from bucco.models.ml import pitch_value as pv
from bucco.models.ml import pitchers

EXPERIMENT = CACHE_DIR / "derived" / "arsenal_experiment"
GRADES = {"pitching": "pv_rv100", "stuff part": "pv_stuff_rv100",
          "location part": "pv_location_rv100"}
MIN_PITCHES = 100
SPLITS = 200


def wcorr(a, b, w) -> float:
    a, b = a - np.average(a, weights=w), b - np.average(b, weights=w)
    return float(np.average(a * b, weights=w)
                 / np.sqrt(np.average(a * a, weights=w) * np.average(b * b, weights=w)))


def rmse(e, w) -> float:
    return float(np.sqrt(np.average(e ** 2, weights=w)))


def experience(x: pd.DataFrame) -> np.ndarray:
    prior3 = x[["y1_mlb_ip", "y2_mlb_ip", "y3_mlb_ip"]].fillna(0.0).sum(axis=1)
    return np.select([x["tot4_mlb_ip"].fillna(0) <= 0, prior3 <= 100, prior3 <= 300],
                     ["0 MLB IP", "1-100", "101-300"], "over 300")


def split_rmse(x: pd.DataFrame, col: str) -> pd.DataFrame:
    """Frontier and frontier + b x grade on held-out halves, by experience (mean of splits)."""
    w, e, has = x["vol"], x["e"], x[col].notna()
    s = (x[col] - np.average(x.loc[has, col], weights=w[has])).where(has, 0.0)
    groups = ["all", *sorted(x["experience"].unique())]
    base, plus = {k: [] for k in groups}, {k: [] for k in groups}
    rng = np.random.default_rng(0)
    for _ in range(SPLITS):
        half = rng.random(len(x)) < 0.5
        f = half & has
        b = np.sum(w[f] * s[f] * e[f]) / np.sum(w[f] * s[f] ** 2)
        for k in groups:
            m = ~half if k == "all" else ~half & (x["experience"] == k)
            base[k].append(rmse(e[m], w[m]))
            plus[k].append(rmse(e[m] - b * s[m], w[m]))
    return pd.DataFrame({
        "pitchers": [len(x) if k == "all" else int((x["experience"] == k).sum()) for k in groups],
        "graded": [int(has.sum()) if k == "all" else int((has & (x["experience"] == k)).sum())
                   for k in groups],
        "frontier": [np.mean(base[k]) for k in groups],
        "+ grade": [np.mean(plus[k]) for k in groups],
        "change": [np.mean(np.subtract(plus[k], base[k])) for k in groups]}, index=groups)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    path = pv.OUT_DIR / "season=2015.parquet"
    g = pv.build(2015) if args.rebuild or not path.exists() else pd.read_parquet(path)
    g = g[g["pv_n"] >= MIN_PITCHES]
    fmt = {"float_format": lambda v: f"{v:.3f}"}
    print(f"2015 pitchers graded ({MIN_PITCHES}+ pitches): {len(g)}")
    print(g[list(GRADES.values())].describe().loc[["std", "min", "max"]].to_string(**fmt))

    rows = pd.read_parquet(EXPERIMENT / "frontier_rate_rows.parquet")
    rows = rows[(rows["vol"] >= pitchers.MIN_RATE_IP) & rows["y"].notna()]
    r15 = rows[rows["season"] == 2015].merge(g, on=["season", "mlbam_id"])
    pred = pd.read_parquet(EXPERIMENT / "frontier_rate.parquet").rename(
        columns={"ml_runs9": "pred"})
    x = rows[rows["season"] == 2016].merge(pred, on=["season", "mlbam_id"])
    x = x.merge(g.drop(columns="season"), on="mlbam_id", how="left")
    w = x["vol"]
    x["e"] = ((x["y"] - np.average(x["y"], weights=w))
              - (x["pred"] - np.average(x["pred"], weights=w)))
    x["experience"] = experience(x)

    print(f"\nIP-weighted correlations (the target is runs above average, so positive = better grade, better result); "
          f"2015: {len(r15)} pitchers with 30+ IP; 2016: {len(x)} pitchers, "
          f"{x['pv_rv100'].notna().sum()} with a 2015 grade")
    has = x["pv_rv100"].notna()
    print(pd.DataFrame({
        "with 2015 runs/9": {n: wcorr(r15[c], r15["y"], r15["vol"]) for n, c in GRADES.items()},
        "with frontier 2016 error": {n: wcorr(x.loc[has, c], x.loc[has, "e"], w[has])
                                     for n, c in GRADES.items()},
    }).to_string(**fmt))
    for n, c in GRADES.items():
        print(f"\nRuns per 9 RMSE, 2016, frontier + b x {n} (held-out halves):")
        print(split_rmse(x, c).to_string(**fmt))


if __name__ == "__main__":
    main()
