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

import duckdb
import numpy as np
import pandas as pd

from bucco.config import DUCKDB_PATH
from bucco.evaluate import projection_report as pr

PROJ = DUCKDB_PATH.parent / "cache" / "derived" / "player_projections" / "abl_no_lineup.pkl"
MIN_PA = 100
MEASURES = {"batter": {"bat speed": "avg_swing_speed", "sprint speed": "sprint_speed",
                       "exit velocity": "exit_velocity_avg"},
            "pitcher": {"fastball velo": "coalesce(ff_speed, si_speed)",
                        "fastball spin": "coalesce(ff_avg_spin, si_avg_spin)",
                        "slider velo": "sl_speed"}}
PART = {"batter": ("batting", 600.0, 50.0), "pitcher": ("pitching", 9.0, 15.0)}


def seasons_table(kind, expr):
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        s = con.execute(f"select season, mlbam_id, pa, {expr} as v from "
                        "staging.stg_savant__players where player_type = ? and pa >= ? "
                        "and season <> 2020", [kind, MIN_PA]).df()   # 2020 noted below
    s = s.dropna(subset=["v"])
    lg = s.groupby("season").apply(lambda g: np.average(g["v"], weights=g["pa"]),
                                   include_groups=False)
    s["v"] = s["v"] - s["season"].map(lg)
    return s


def features(s, targets):
    rows = []
    for t in targets:
        h = s[s["season"] < t]
        if h.empty:
            continue
        peak = h.loc[h.groupby("mlbam_id")["v"].idxmax(), ["mlbam_id", "season", "v"]]
        last = h.loc[h.groupby("mlbam_id")["season"].idxmax(), ["mlbam_id", "season", "v"]]
        x = peak.merge(last, on="mlbam_id", suffixes=("_peak", "_last"))
        x = x.assign(season=t, since=(t - 1) - x["season_peak"],
                     decline=x["v_last"] - x["v_peak"], stale=(t - 1) - x["season_last"])
        rows.append(x[x["stale"] <= 1])               # seen in one of the last two seasons
    return pd.concat(rows, ignore_index=True)


def wls_rmse(y, X, w):
    X = np.c_[np.ones(len(y)), X]
    sw = np.sqrt(w)
    beta = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    return float(np.sqrt(np.average((y - X @ beta) ** 2, weights=w))), beta


def main():
    with open(PROJ, "rb") as f:
        proj = pickle.load(f)
    actual = pr.load_actual()
    for kind, measures in MEASURES.items():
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
        for label, expr in measures.items():
            f = features(seasons_table(kind, expr), sorted(p["season"].unique()))
            x = p.merge(f[["season", "mlbam_id", "since", "decline"]], on=["season", "mlbam_id"])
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
