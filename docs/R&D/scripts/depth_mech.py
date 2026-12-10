import duckdb, numpy as np, pandas as pd, statsmodels.api as sm
from bucco.config import DUCKDB_PATH
from bucco.models.player_inputs import preseason_rosters
S = "/private/tmp/claude-501/s/056509297388/scratchpad"
x = pd.read_parquet(f"{S}/depth_resid.parquet")
con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
pts = con.sql("select * from marts.player_team_seasons").df()
print(pts["part"].unique())
ros = preseason_rosters("mlb")
ros = ros[ros["player_type"] == "batter"][["season", "mlbam_id", "team_id"]].assign(on40=True)
bat = pts[pts["part"] == "batting"].merge(ros, on=["season", "mlbam_id", "team_id"], how="left")
bat["on40"] = bat["on40"].fillna(False).astype(bool)
g = bat.groupby(["season", "team_id", "on40"])[["playing_time", "war"]].sum().unstack("on40")
g.columns = [f"{a}_{'on40' if b else 'off40'}" for a, b in g.columns]
g = g.fillna(0.0).reset_index()
y = x.merge(g, on=["season", "team_id"])
print("non-40-man hitters: mean PA per team", round(y["playing_time_off40"].mean()),
      " mean WAR", round(y["war_off40"].mean(), 2), " sd WAR", round(y["war_off40"].std(), 2))
for c in ["war_off40", "war_on40", "playing_time_off40"]:
    y[c + "_c"] = y[c] - y.groupby("season")[c].transform("mean")
z = (y["org_hit"] - y["org_hit"].mean()) / y["org_hit"].std()
ok = z.notna()
for c in ["war_off40_c", "war_on40_c", "playing_time_off40_c", "resid"]:
    f = sm.OLS(y.loc[ok, c], sm.add_constant(z[ok])).fit(cov_type="cluster",
                                                        cov_kwds={"groups": y.loc[ok, "season"]})
    print(f"{c:22s} per sd of org_hit: {f.params.iloc[1]:+.3f}  t {f.tvalues.iloc[1]:+.2f}")
# residual controlling for off-40 WAR actually received: does org_hit still predict?
f = sm.OLS(y.loc[ok, "resid"], sm.add_constant(pd.DataFrame({"org": z[ok],
           "off40": y.loc[ok, "war_off40_c"]}))).fit(cov_type="cluster",
           cov_kwds={"groups": y.loc[ok, "season"]})
print(f.params.round(3).to_dict(), f.tvalues.round(2).to_dict())
for n in (5, 10, 20):
    pass
