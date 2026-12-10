"""Do backtest residuals (actual - forecast wins) rise with roster depth the model may miss?

Depth measures per team-season, from the frontier's Opening Day projections (no look-ahead),
each centered by season:
  bench_bat  mean WAR/600 of rostered hitters ranked 10-14 by projected PA
  rot_depth  mean WAR/150 IP of rostered pitchers ranked 6-8 by projected starts
  pen_depth  mean WAR/60 IP of rostered relievers ranked 8-12 by projected innings
  org_hit    mean WAR/600 (off-roster rates) of the organization's 10 best depth hitters
  org_pit    the same for depth pitchers, per 60 IP (what depth_credit's q measures)
  n40_bat    rostered hitters projected above replacement (WAR/600 > 0.5) beyond the top 9
"""
import sys

import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm

from bucco.config import DUCKDB_PATH
from bucco.models.ml.projections import load_ml_data

MODEL = sys.argv[1] if len(sys.argv) > 1 else "ml_il_sim_depth"


def ranked_mean(g, sort_col, val, lo, hi):
    g = g.sort_values(sort_col, ascending=False)
    part = g.iloc[lo - 1:hi]
    return part[val].mean() if len(part) else np.nan


def main():
    d = load_ml_data(0)
    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    org = con.sql("select season, team_id, mlbam_id, player_type from marts.organization_depth").df()
    res = con.sql(f"select season, team_id, (actual_win_pct - pred_win_pct) * 162 as resid, "
                  f"pred_win_pct * 162 as pred from evaluate.backtest_results "
                  f"where model = '{MODEL}' and season <> 2020").df()

    b = d.batters[d.batters["pa"] > 0].copy()
    b["r600"] = b["war"] / b["pa"] * 600
    p = d.pitchers[d.pitchers["ip"] > 0].copy()
    p["r150"] = p["war"] / p["ip"] * 150
    p["r60"] = p["war"] / p["ip"] * 60

    rows = []
    for (s, t), g in b.groupby(["season", "team_id"]):
        g = g.sort_values("pa", ascending=False)
        rows.append({"season": s, "team_id": t,
                     "bench_bat": g["r600"].iloc[9:14].mean(),
                     "n40_bat": int((g["r600"].iloc[9:] > 0.5).sum())})
    m = pd.DataFrame(rows)
    rows = []
    for (s, t), g in p.groupby(["season", "team_id"]):
        rot = g.sort_values("gs", ascending=False)
        pen = g[g["start_share"] < 0.5].sort_values("ip", ascending=False)
        rows.append({"season": s, "team_id": t, "rot_depth": rot["r150"].iloc[5:8].mean(),
                     "pen_depth": pen["r60"].iloc[7:12].mean()})
    m = m.merge(pd.DataFrame(rows), on=["season", "team_id"])

    for kind, rates, scale, col in (("batter", d.rates["batting"], 600, "org_hit"),
                                    ("pitcher", d.rates["pitching"], 60, "org_pit")):
        pool = org[org["player_type"] == kind].merge(
            rates.drop_duplicates(["season", "mlbam_id"])[["season", "mlbam_id", "rate"]],
            on=["season", "mlbam_id"])
        top = (pool.sort_values("rate", ascending=False).groupby(["season", "team_id"])
               .head(10).groupby(["season", "team_id"])["rate"].mean() * scale)
        m = m.merge(top.rename(col).reset_index(), on=["season", "team_id"], how="left")

    x = res.merge(m, on=["season", "team_id"])
    cols = ["bench_bat", "n40_bat", "rot_depth", "pen_depth", "org_hit", "org_pit"]
    for c in cols + ["pred"]:
        x[c] = x[c] - x.groupby("season")[c].transform("mean")
    print(f"{MODEL}: {len(x)} team-seasons, residual RMSE {np.sqrt((x['resid'] ** 2).mean()):.3f}")
    print("\nOne measure at a time (wins of residual per sd of the measure; season-clustered t):")
    out = []
    for c in cols:
        print(c, "missing", int(x[c].isna().sum())) if x[c].isna().any() else None
        z = ((x[c] - x[c].mean()) / x[c].std()).fillna(0)
        fit = sm.OLS(x["resid"], sm.add_constant(z)).fit(
            cov_type="cluster", cov_kwds={"groups": x["season"]})
        by = x.assign(z=z).groupby("season").apply(
            lambda g: np.polyfit(g["z"], g["resid"], 1)[0] if g["z"].std() > 0 else np.nan)
        out.append({"measure": c, "wins per sd": fit.params.iloc[1], "t": fit.tvalues.iloc[1],
                    "seasons +": f"{int((by > 0).sum())} of {by.notna().sum()}",
                    "corr with forecast": np.corrcoef(x[c].fillna(0), x["pred"])[0, 1]})
    print(pd.DataFrame(out).round(3).to_string(index=False))

    z = x[cols].apply(lambda c: (c - c.mean()) / c.std()).fillna(0)
    fit = sm.OLS(x["resid"], sm.add_constant(z)).fit(cov_type="cluster",
                                                      cov_kwds={"groups": x["season"]})
    print("\nAll together:")
    print(pd.DataFrame({"wins per sd": fit.params, "t": fit.tvalues}).round(3).to_string())
    print(f"in-sample ceiling: RMSE {np.sqrt((x['resid'] ** 2).mean()):.3f} -> "
          f"{np.sqrt((fit.resid ** 2).mean()):.3f} (joint F p = {fit.f_pvalue:.3f})")
    x.to_parquet("/private/tmp/claude-501/s/056509297388/scratchpad/depth_resid.parquet")


if __name__ == "__main__":
    main()
