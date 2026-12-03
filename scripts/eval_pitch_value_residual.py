"""Does pitch value explain what the frontier got wrong? (docs/R&D/stuff_models.md)

For each target season, the pitch-value inputs (bucco.models.ml.pitch_value.features, from the
saved grades of the seasons before it; scripts/build_pitch_value.py) against the frontier's
cached walk-forward runs-per-9 predictions (from scripts/eval_pitcher_arsenal.py; not
refitted), for the joint value and its stuff and location parts:

* its IP-weighted correlation with the frontier's error (actual minus
  predicted, centered), and the RMSE of the frontier plus b x grade, b fitted on half the
  pitchers and scored on the other half (200 random splits), overall and by prior MLB innings.
  Pitchers with under MIN_PITCHES graded pitches keep the frontier prediction.

    uv run python scripts/eval_pitch_value_residual.py [--targets 2016 2017] [--input s] [--version 2]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR
from bucco.models.ml import pitch_value as pv
from bucco.models.ml import pitch_value_v2 as pv2
from bucco.models.ml import pitchers

EXPERIMENT = CACHE_DIR / "derived" / "arsenal_experiment"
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
    ap.add_argument("--targets", type=int, nargs="*", default=[2016, 2017])
    ap.add_argument("--input", default="s", choices=["1", "avg", "s"],
                    help="last season, three-season average, or shrunk average")
    ap.add_argument("--version", type=int, default=1, choices=[1, 2])
    args = ap.parse_args()
    fmt = {"float_format": lambda v: f"{v:.3f}"}
    grades = (pv2 if args.version == 2 else pv).load_grades()
    feats = pv.features(grades)
    cols = {n: f"{p}{args.input}_rv100" for n, p in
            {"pitching": "pv", "stuff part": "pvst", "location part": "pvloc"}.items()}
    rows = pd.read_parquet(EXPERIMENT / "frontier_rate_rows.parquet")
    rows = rows[(rows["vol"] >= pitchers.MIN_RATE_IP) & rows["y"].notna()]
    pred = pd.read_parquet(EXPERIMENT / "frontier_rate.parquet").rename(
        columns={"ml_runs9": "pred"})
    for t in args.targets:
        x = rows[rows["season"] == t].merge(pred, on=["season", "mlbam_id"])
        x = x.merge(feats, on=["season", "mlbam_id"], how="left")
        x.loc[x["pvavg_n"].fillna(0) < MIN_PITCHES, list(cols.values())] = np.nan
        w = x["vol"]
        x["e"] = ((x["y"] - np.average(x["y"], weights=w))
                  - (x["pred"] - np.average(x["pred"], weights=w)))
        x["experience"] = experience(x)
        has = x[cols["pitching"]].notna()
        print(f"\n=== Target {t}: {len(x)} pitchers (30+ IP), {has.sum()} graded "
              f"(seasons {sorted(grades.loc[grades['season'] < t, 'season'].unique())}), "
              f"input {args.input}_ ===")
        print("IP-weighted correlation with the frontier's error (positive = better grade, "
              "beat the projection): " + ", ".join(
                  f"{n} {wcorr(x.loc[has, c], x.loc[has, 'e'], w[has]):+.3f}"
                  for n, c in cols.items()))
        for n, c in cols.items():
            print(f"\nRuns per 9 RMSE, frontier + b x {n} (held-out halves):")
            print(split_rmse(x, c).to_string(**fmt))


if __name__ == "__main__":
    main()
