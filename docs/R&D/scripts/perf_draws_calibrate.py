"""Calibrate the performance draws' knowledge share k (docs/R&D/performance_draws.md).

For each k, the frontier's draws with no batter cap, lineups by the optimizer, and performance
draws, on a few seasons; the slope of (drawn playing time - learned) on the drawn rate miss,
among players with learned >= 100 PA / 20 IP and drawn >= 50 PA / 15 IP, against the same slope
in real seasons (3.33 PA per run/600, 10.6 IP per run/9).
Run: uv run python "docs/R&D/scripts/perf_draws_calibrate.py" 2016 2019 2023 2025
"""
import sys

import numpy as np
import pandas as pd

from bucco.models.ml.projections import load_ml_data
from bucco.models.player_inputs import IL_SIMS

KS = [0.0, 0.25, 0.5, 1.0]
UNIT = {"batting": (600.0, 100.0, 50.0), "pitching": (9.0, 20.0, 15.0)}


def slopes(data, seasons) -> dict:
    learned = pd.concat([
        data.batters[["season", "mlbam_id", "pa"]].rename(columns={"pa": "learned"})
        .assign(part="batting"),
        data.pitchers[["season", "mlbam_id", "ip"]].rename(columns={"ip": "learned"})
        .assign(part="pitching")]).drop_duplicates(["season", "part", "mlbam_id"])
    out = {}
    draws = pd.concat([data.sim_draws[s] for s in seasons]).merge(
        learned, on=["season", "part", "mlbam_id"])
    for part, (unit, min_l, min_d) in UNIT.items():
        x = draws[(draws["part"] == part) & (draws["learned"] >= min_l) & (draws["pt"] >= min_d)]
        miss = x["perf"] * unit
        dpt = x["pt"] - x["learned"]
        slope = np.polyfit(miss, dpt, 1)[0] if miss.std() > 0 else np.nan
        q = pd.qcut(miss.rank(method="first"), 5, labels=False)
        out[part] = (slope, dpt.groupby(q).mean().round(1).tolist(),
                     float(np.corrcoef(miss, dpt)[0, 1]) if miss.std() > 0 else np.nan)
    return out


def main(seasons):
    for k in KS:
        data = load_ml_data(IL_SIMS)
        data.sim_cap = None
        data.batting_pa = "optimized"
        data.perf_draws = {"k_bat": k, "k_pit": k}
        data.keep_draws = True
        for s in seasons:
            data.team_war(s)
        for part, (slope, quint, corr) in slopes(data, seasons).items():
            print(f"k {k:.2f} {part}: slope {slope:.2f}, corr {corr:.3f}, "
                  f"PT miss by performance fifth {quint}", flush=True)


if __name__ == "__main__":
    main([int(s) for s in sys.argv[1:]])
