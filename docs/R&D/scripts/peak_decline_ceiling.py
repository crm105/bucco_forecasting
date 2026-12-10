"""Ceiling check: do peak-relative Statcast features explain the frontier's rate misses?

For each measure and target season t, from Savant seasons 2015..t-1 (qualified: PA or batters
faced >= MIN_PA, measure present), centred on each season's PA-weighted league mean:
  peak       best season value (max; for nothing here is lower better)
  since      seasons from the peak season to t-1 (0: last season was the peak)
  decline    last qualified season minus peak (<= 0)
Misses: the frontier's walk-forward rates (cached per-player projections, rostered players) minus
actual, season-centred, weighted by actual playing time (hitters 50+ PA: offense runs per 600;
pitchers 15+ IP: runs above average per 9; positive miss = did better than projected).
Ceiling: weighted least squares of the miss on (decline, since, decline x [since >= 3]); RMSE
before and after, in sample (an upper bound on what a refit could gain).
"""
import pickle

import numpy as np

from bucco.config import DUCKDB_PATH
from bucco.evaluate import projection_report as pr
from bucco.models.ml import peak_decline as pdl

PROJ = DUCKDB_PATH.parent / "cache" / "derived" / "player_projections" / "abl_no_lineup.pkl"
PART = {"batter": ("batting", 600.0, 50.0), "pitcher": ("pitching", 9.0, 15.0)}


def wls_rmse(y, X, w):
    X = np.c_[np.ones(len(y)), X]
    sw = np.sqrt(w)
    beta = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    return float(np.sqrt(np.average((y - X @ beta) ** 2, weights=w))), beta


def main():
    with open(PROJ, "rb") as f:
        proj = pickle.load(f)
    actual = pr.load_actual()
    for kind in pdl.MEASURES:
        part, unit, min_pt = PART[kind]
        a = actual[actual["part"] == part].groupby(["season", "mlbam_id"], as_index=False)[
            ["playing_time", "runs"]].sum()
        p = proj[part]
        p = p[p["rostered"] & p["runs_rate"].notna()].merge(a, on=["season", "mlbam_id"])
        p = p[(p["playing_time"] >= min_pt) & (p["season"] != 2020)].copy()
        p["miss"] = (p["runs"] / p["playing_time"] - p["runs_rate"]) * unit
        wm = p["miss"] * p["playing_time"]
        p["miss"] -= (wm.groupby(p["season"]).transform("sum")
                      / p.groupby("season")["playing_time"].transform("sum"))
        print(f"\n{part}: miss RMSE (weighted) on all scored players "
              f"{np.sqrt(np.average(p['miss'] ** 2, weights=p['playing_time'])):.3f}")
        feats = pdl.features(kind, sorted(p["season"].unique()))
        for label in pdl.MEASURES[kind]:
            f = feats.rename(columns={f"pks_{label}": "since", f"pkd1_{label}": "decline"})
            x = p.merge(f[["season", "mlbam_id", "since", "decline"]].dropna(),
                        on=["season", "mlbam_id"])
            w = x["playing_time"].to_numpy()
            y = x["miss"].to_numpy()
            base = float(np.sqrt(np.average(y ** 2, weights=w)))
            far = (x["since"] >= 3).to_numpy(dtype=float)
            fit, _ = wls_rmse(y, np.c_[x["decline"], x["since"], x["decline"] * far], w)
            r = np.corrcoef(x["decline"], y)[0, 1]
            per = x.groupby("season").apply(
                lambda g: np.corrcoef(g["decline"], g["miss"])[0, 1], include_groups=False)
            print(f"  {label:14s} n {len(x):5d} (peak 3+ seasons ago: {int(far.sum()):4d}) "
                  f"corr(decline, miss) {r:+.3f}, seasons positive {int((per > 0).sum())} of "
                  f"{per.notna().sum()}; RMSE {base:.3f} -> {fit:.3f} "
                  f"({100 * (fit / base - 1):+.2f}%, in sample)")


if __name__ == "__main__":
    main()
