import duckdb, numpy as np, pandas as pd, statsmodels.api as sm
from bucco.config import DUCKDB_PATH
from bucco.models.ml.projections import load_ml_data

def main():
    S = "/private/tmp/claude-501/s/056509297388/scratchpad"
    x = pd.read_parquet(f"{S}/depth_resid.parquet")[["season", "team_id", "resid", "org_hit", "org_pit", "pred"]]
    d = load_ml_data(0)
    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    org = con.sql("select season, team_id, mlbam_id, player_type from marts.organization_depth").df()
    pool = org[org.player_type == "batter"].merge(
        d.rates["batting"].drop_duplicates(["season", "mlbam_id"])[["season", "mlbam_id", "rate"]],
        on=["season", "mlbam_id"]).sort_values("rate", ascending=False)
    print("org hitters with rates per team-season:", pool.groupby(["season", "team_id"]).size().describe().round(0).to_dict())
    def test(v, name):
        y = x.merge(v.rename("m").reset_index(), on=["season", "team_id"])
        y["m"] -= y.groupby("season")["m"].transform("mean")
        y = y.dropna(subset=["m"])
        z = (y["m"] - y["m"].mean()) / y["m"].std()
        f = sm.OLS(y["resid"], sm.add_constant(z)).fit(cov_type="cluster", cov_kwds={"groups": y["season"]})
        by = y.assign(z=z).groupby("season").apply(lambda g: np.polyfit(g.z, g.resid, 1)[0])
        print(f"{name:28s} {f.params.iloc[1]:+.2f} wins/sd  t {f.tvalues.iloc[1]:+.2f}  seasons + {(by > 0).sum()}/{len(by)}")
    g = pool.groupby(["season", "team_id"])
    for n in (3, 5, 10, 20, 40):
        test(g.head(n).groupby(["season", "team_id"])["rate"].mean() * 600, f"org_hit top {n}")
    # first half vs second half of seasons
    for lo, hi in ((2012, 2018), (2019, 2026)):
        v = g.head(10).groupby(["season", "team_id"])["rate"].mean() * 600
        v = v[(v.index.get_level_values(0) >= lo) & (v.index.get_level_values(0) <= hi)]
        test(v, f"org_hit top 10, {lo}-{hi}")
    y = x.dropna(subset=["org_hit", "org_pit"])
    print("corr org_hit, org_pit:", round(np.corrcoef(y.org_hit, y.org_pit)[0, 1], 2),
          " corr org_hit, forecast:", round(np.corrcoef(y.org_hit, y.pred)[0, 1], 2))

if __name__ == "__main__":
    main()
