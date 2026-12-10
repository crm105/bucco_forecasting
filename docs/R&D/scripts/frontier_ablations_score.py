"""Score the frontier ablations (frontier_ablations.py) against the rerun frontier.

Wins: RMSE / MAE / 80% cover over 2012-2026 without 2020, seasons better, paired t on per-season
MSE differences. Players: projection_report.player_table (playing time raw and in WAR) and team
WAR by part. 2027: mean absolute move in wins vs the frontier, Pirates.
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from bucco.config import DUCKDB_PATH
from bucco.evaluate import backtest, metrics
from bucco.evaluate import projection_report as pr
from bucco.models.player_inputs import preseason_rosters

OUT = DUCKDB_PATH.parent / "cache" / "derived" / "ablations"
PROJ = DUCKDB_PATH.parent / "cache" / "derived" / "player_projections"
MODELS = ["abl_frontier", "abl_no_sim", "abl_no_lineup", "abl_no_depth"]
PIT = 134


def main() -> None:
    have = [m for m in MODELS if (OUT / f"{m}.parquet").exists()]
    res = pd.concat([pd.read_parquet(OUT / f"{m}.parquet") for m in have])
    res = res[(res["season"] >= 2012) & ~res["season"].isin(metrics.SHORTENED_SEASONS)]
    prod = backtest.load_results(models=["ml_il_sim_depth"])
    prod = prod[(prod["season"] >= 2012) & ~prod["season"].isin(metrics.SHORTENED_SEASONS)]
    print("production backtest RMSE", round(metrics.score(prod)["rmse"], 4))

    err = (res["pred_win_pct"] - res["actual_win_pct"]) * 162
    mse = (err ** 2).groupby([res["model"], res["season"]]).mean().unstack("model")
    rows = {}
    for m in have:
        s = metrics.score(res[res["model"] == m])
        row = {"wins RMSE": s["rmse"], "MAE": s["mae"], "80% cover": s["cover_80"]}
        if m != "abl_frontier":
            d = mse[m] - mse["abl_frontier"]
            row |= {"seasons better": f"{int((d < 0).sum())} of {len(d)}",
                    "t (MSE diff)": d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))}
        rows[m] = row
    print("\nWins backtest, 2012-2026 without 2020")
    print(pd.DataFrame(rows).T.to_string(float_format=lambda x: f"{x:.3f}"))
    print("\nPer-season RMSE")
    print(np.sqrt(mse).round(2).to_string())

    actual = pr.load_actual()
    pop = pr.population(actual, preseason_rosters("mlb_org"))
    seasons = sorted(set(res["season"]))
    for m in have:
        with open(PROJ / f"{m}.pkl", "rb") as f:
            proj = pickle.load(f)
        proj = {k: v for k, v in proj.items() if isinstance(v, pd.DataFrame)}
        print(f"\n== {m}")
        print(pr.player_table(proj, actual, pop).to_string(float_format=lambda x: f"{x:.3f}"))
        print(pr.decomposition(proj, actual, seasons).to_string(float_format=lambda x: f"{x:.3f}"))

    fc = {m: pd.read_parquet(OUT / f"{m}_2027.parquet").set_index("team_id")
          for m in have if (OUT / f"{m}_2027.parquet").exists()}
    if "abl_frontier" in fc:
        base = fc["abl_frontier"]["pred_win_pct"] * 162
        print("\n2027: mean |move| vs frontier (wins), max, Pirates")
        for m, f in fc.items():
            w = f["pred_win_pct"] * 162
            d = (w - base).abs()
            print(f"{m:16s} {d.mean():.2f} {d.max():.2f}  PIT {w.loc[PIT]:.1f}")
    pa = OUT / "abl_no_lineup_team_pa.parquet"
    if pa.exists():
        t = pd.read_parquet(pa)
        print("\nno_lineup: team PA from listed batters (budget 6,240)")
        print(t.groupby("season")["pa"].describe()[["mean", "min", "max"]].round(0).to_string())
        print("team-seasons over 6,240:", int((t["pa"] > 6240).sum()), "of", len(t))


if __name__ == "__main__":
    main()
