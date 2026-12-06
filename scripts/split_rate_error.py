"""Where is the pitcher rate model's improvable error? (docs/R&D/calibration.md)

The frontier rate model's squared error (production walk-forward predictions, runs per 9,
centered by season, innings-weighted, 30+ IP, 2016-26 without 2020) splits into:
* sampling noise: the chance variation of a FIP-based runs per 9 over his batters faced even with
  his talent known, from the league's strikeout, walk plus hit-batter and home-run rates per
  batter faced that season (multinomial: variance per batter 169 p_hr + 9 p_bb + 4 p_k - m^2,
  times batters faced per inning, over innings). It leaves out the target's other part (outs per
  batter), so it understates the noise a little;
* the rest: talent-estimation error plus real change in talent between seasons (aging, injury,
  new pitches, role changes). This is the part any model work can reduce.

By group (each its own rows, the season centering from all 30+ IP rows): pitcher-seasons, mean
squared error, noise, excess (MSE minus noise) and bias (actual minus predicted, runs per 9;
positive: better than projected). The groups with the largest excess per inning are where
injury, aging and role work would pay.

    uv run python scripts/split_rate_error.py
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from bucco.config import DUCKDB_PATH
from bucco.models.ml import pitchers as mlp

MIN_IP = 30.0


def main() -> None:
    rate, _ = mlp.frames()
    x = rate[rate["y"].notna() & (rate["vol"] >= MIN_IP) & (rate["season"] >= 2016)
             & (rate["season"] <= 2026) & (rate["season"] != 2020)].merge(
        mlp.load_rate_all(), on=["season", "mlbam_id"])
    w = x["vol"]
    for c in ("y", "ml_runs9"):
        x[c] = x[c] - (x[c] * w).groupby(x["season"]).transform("sum") \
            / w.groupby(x["season"]).transform("sum")
    x["e"] = x["y"] - x["ml_runs9"]
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        lg = con.sql("select season, sum(so) / sum(bf) as k, sum(bb + coalesce(hbp, 0)) / sum(bf) "
                     "as bb, sum(hr) / sum(bf) as hr, sum(bf) / sum(outs / 3) as bf_ip "
                     "from marts.player_pitching_seasons group by 1").df()
    x = x.merge(lg, on="season")
    m = 13 * x["hr"] + 3 * x["bb"] - 2 * x["k"]
    per_bf = 169 * x["hr"] + 9 * x["bb"] + 4 * x["k"] - m ** 2
    x["noise"] = per_bf * x["bf_ip"] / x["vol"]

    prior = x[["y1_mlb_ip", "y2_mlb_ip", "y3_mlb_ip"]].fillna(0.0).sum(axis=1)
    sp = x["avg3_gs_share"].fillna(0.0) >= mlp.SP_SHARE
    velo = x["sc1_fb_speed"] - x["sc2_fb_speed"]
    il1 = x["y1_il_days"].fillna(0.0)
    groups = {
        "all": x["season"] > 0,
        "starters": sp, "relievers": ~sp,
        "age 25 and under": x["age"] <= 25, "26-29": x["age"].between(26, 29),
        "30-33": x["age"].between(30, 33), "34 and over": x["age"] >= 34,
        "0-100 prior MLB IP": prior <= 100, "101-300": prior.between(100.01, 300),
        "over 300": prior > 300,
        "no IL days last season": il1 == 0, "1-59 IL days": il1.between(1, 59),
        "60+ IL days last season": il1 >= 60,
        "120+ IL days last season": il1 >= 120,
        "fastball down 1+ mph (last vs two back)": velo <= -1,
        "fastball within 1 mph": velo.abs() < 1, "fastball up 1+ mph": velo >= 1,
        "no Statcast fastball change": velo.isna(),
    }
    rows = {}
    tot_ip = w.sum()
    for name, g in groups.items():
        s = x[g]
        ws = s["vol"]
        mse = np.average(s["e"] ** 2, weights=ws)
        noise = np.average(s["noise"], weights=ws)
        rows[name] = {"pitcher-seasons": len(s), "IP share": ws.sum() / tot_ip, "RMSE": np.sqrt(mse),
                      "MSE": mse, "noise": noise, "excess": mse - noise,
                      "excess share": (mse - noise) / mse,
                      "bias": np.average(s["e"], weights=ws),
                      "excess x IP share": (mse - noise) * ws.sum() / tot_ip}
    t = pd.DataFrame(rows).T
    pd.set_option("display.width", 200)
    print("Frontier rate error, 2016-26 without 2020, 30+ IP (runs per 9; innings-weighted):")
    print(t.to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
