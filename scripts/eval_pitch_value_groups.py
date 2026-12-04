"""Pitch-value grades by pitch group against the frontier's error (docs/R&D/stuff_models.md).

For each target season, and pooled: the frontier's cached runs-per-9 error (actual minus
predicted, centered, IP-weighted; scripts/eval_pitcher_arsenal.py, not refitted) against
sets of pitch-value inputs (bucco.models.ml.pitch_value.features): one overall grade, or the
fastball, breaking and offspeed grades together, for the joint value and its stuff and
location parts. Weights are fitted by weighted least squares on half the pitchers and scored
on the other half (200 random splits; within each target season); a missing grade counts as
league average (0). Reported: change in RMSE from the frontier, overall and by prior MLB IP.

    uv run python scripts/eval_pitch_value_groups.py [--targets 2016 2017 2018 2019]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from eval_pitch_value_residual import EXPERIMENT, MIN_PITCHES, experience

from bucco.models.ml import pitch_value as pv
from bucco.models.ml import pitchers

SPLITS = 200
SETS = {f"{label} {kind}": cols
        for label, p in (("pitching", "pv"), ("stuff", "pvst"), ("location", "pvloc"))
        for kind, cols in (("overall", [f"{p}s_rv100"]),
                           ("by group", [f"{p}{g}s_rv100" for g in pv.PITCH_GROUPS]))}
SETS["all nine group grades"] = [f"{p}{g}s_rv100" for p in pv.GROUP_PARTS
                                 for g in pv.PITCH_GROUPS]


def target_rows(t: int, feats: pd.DataFrame) -> pd.DataFrame:
    rows = pd.read_parquet(EXPERIMENT / "frontier_rate_rows.parquet")
    rows = rows[(rows["season"] == t) & (rows["vol"] >= pitchers.MIN_RATE_IP) & rows["y"].notna()]
    pred = pd.read_parquet(EXPERIMENT / "frontier_rate.parquet").rename(
        columns={"ml_runs9": "pred"})
    x = rows.merge(pred, on=["season", "mlbam_id"]).merge(feats, on=["season", "mlbam_id"],
                                                         how="left")
    w = x["vol"]
    x["e"] = ((x["y"] - np.average(x["y"], weights=w))
              - (x["pred"] - np.average(x["pred"], weights=w)))
    x["experience"] = experience(x)
    thin = x["pvavg_n"].fillna(0) < MIN_PITCHES
    for cols in SETS.values():
        for c in cols:
            v = x[c].where(~thin)
            ok = v.notna()
            x[c] = (v - np.average(v[ok], weights=w[ok])).where(ok, 0.0)
    return x


def changes(x: pd.DataFrame, cols: list[str], rng) -> dict[str, float]:
    """Mean change in held-out RMSE, overall and by experience."""
    w, e = x["vol"].to_numpy(), x["e"].to_numpy()
    a = x[cols].to_numpy()
    groups = ["all", *sorted(x["experience"].unique())]
    out = {k: [] for k in groups}
    for _ in range(SPLITS):
        half = rng.random(len(x)) < 0.5
        sw = np.sqrt(w[half])
        b = np.linalg.lstsq(a[half] * sw[:, None], e[half] * sw, rcond=None)[0]
        r0, r1 = e, e - a @ b
        for k in groups:
            m = ~half if k == "all" else ~half & (x["experience"] == k).to_numpy()
            out[k].append(np.sqrt(np.average(r1[m] ** 2, weights=w[m]))
                          - np.sqrt(np.average(r0[m] ** 2, weights=w[m])))
    return {k: float(np.mean(v)) for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=int, nargs="*", default=[2016, 2017, 2018, 2019])
    args = ap.parse_args()
    feats = pv.features(pv.load_grades())
    xs = {t: target_rows(t, feats) for t in args.targets}
    rng = np.random.default_rng(0)
    table = {}
    for name, cols in SETS.items():
        per = {t: changes(x, cols, rng) for t, x in xs.items()}
        row = {f"{t}": per[t]["all"] for t in args.targets}
        for k in ("all", "1-100", "101-300", "over 300"):
            row[f"mean {k}"] = float(np.mean([per[t].get(k, np.nan) for t in args.targets]))
        table[name] = row
    base = {t: float(np.sqrt(np.average(x["e"] ** 2, weights=x["vol"]))) for t, x in xs.items()}
    print("Frontier runs per 9 RMSE: " + ", ".join(f"{t} {v:.3f}" for t, v in base.items()))
    print("Change in held-out RMSE when added (negative = better); by target season, then the "
          "mean over seasons overall and by prior MLB IP:")
    print(pd.DataFrame(table).T.to_string(float_format=lambda v: f"{v:+.4f}"))


if __name__ == "__main__":
    main()
