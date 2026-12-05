"""Split the WAR-per-inning error into its runs part and its replacement (role) part, and see
which carries the strikeout signal and the starter/reliever miscalibration."""
import pickle

import duckdb
import numpy as np

from bucco.config import CACHE_DIR, DUCKDB_PATH

with open(CACHE_DIR / "derived/player_projections/ml_il_sim_depth.frontier.pkl", "rb") as f:
    p = pickle.load(f)["pitching"]
with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
    a = con.sql("""select s.season, s.mlbam_id, sum(s.ip) ip, sum(s.pitching_runs_neutral) runs,
        sum(s.replacement_runs) rep, sum(s.gs)/sum(s.games) gs_act, max(l.runs_per_win) rpw,
        max(l.sp_replacement_runs_per_ip) sp, max(l.rp_replacement_runs_per_ip) rp
        from marts.player_pitching_seasons s join marts.league_seasons l using (season)
        group by 1,2""").df()
    prior = con.sql("select season, mlbam_id, sum(so)/sum(bf) k from marts.player_pitching_seasons "
                    "where bf > 0 group by 1,2").df()
prior["season"] = prior["season"].map(lambda s: s + 1 + (s + 1 == 2020))
x = p.merge(a, on=["season", "mlbam_id"]).merge(prior, on=["season", "mlbam_id"], how="left")
x = x[(x["ip"] >= 30) & (x["season"] >= 2016)].copy()
u = 150
x["rep_proj"] = (x["rate"] * x["rpw"] - x["runs_rate"]) / x["rpw"] * u      # WAR per 150 from role
x["rep_act"] = x["rep"] / x["ip"] / x["rpw"] * u
x["runs_proj"] = x["runs_rate"] / x["rpw"] * u
x["runs_act"] = x["runs"] / x["ip"] / x["rpw"] * u
x["gs_proj"] = (x["rep_proj"] / u * x["rpw"] - x["rp"]) / (x["sp"] - x["rp"])
w = x["ip"].to_numpy()
def c(col):
    v = x[col]; return v - (v * x["ip"]).groupby(x["season"]).transform("sum") / x["ip"].groupby(x["season"]).transform("sum")
for col in ("rep_proj", "rep_act", "runs_proj", "runs_act", "k", "gs_proj", "gs_act"):
    x[col + "_c"] = c(col)
def fit(y, cols, d):
    X = np.column_stack([np.ones(len(d)), *[d[c] for c in cols]]); W = d["ip"].to_numpy(); W = W / W.sum()
    A = X.T @ (X * W[:, None]); b = np.linalg.solve(A, X.T @ (d[y].to_numpy() * W))
    r = d[y].to_numpy() - X @ b; s2 = (W * r**2).sum() * len(d) / (len(d) - X.shape[1])
    return b, np.sqrt(np.diag(np.linalg.inv(A)) * s2 / len(d))
x["e_runs"] = x["runs_act_c"] - x["runs_proj_c"]
x["e_rep"] = x["rep_act_c"] - x["rep_proj_c"]
x["e_war"] = x["e_runs"] + x["e_rep"]
d = x.dropna(subset=["k_c"])
print(f"{len(d)} pitcher-seasons 2016-26, 30+ IP; WAR per 150 IP")
print(f"sd of error: runs part {np.sqrt(np.average(d.e_runs**2, weights=d.ip)):.3f}, role part {np.sqrt(np.average(d.e_rep**2, weights=d.ip)):.3f}")
for e in ("e_war", "e_runs", "e_rep"):
    b, se = fit(e, ["runs_proj_c", "k_c"], d)
    print(f"  {e}: strikeout rate one sd -> {b[2]*d.k_c.std():+.3f} (t {b[2]/se[2]:+.1f})")
b, se = fit("gs_act_c", ["gs_proj_c", "k_c"], d)
print(f"actual start share on projected {b[1]:.2f}; strikeout rate one sd -> {b[2]*d.k_c.std():+.3f} start share (t {b[2]/se[2]:+.1f})")
for name, m in (("starters", d.gs_proj >= .5), ("relievers", d.gs_proj < .5)):
    s = d[m].copy()
    for tot, pr in (("WAR", ("runs_act_c", "rep_act_c", "runs_proj_c", "rep_proj_c")), ("runs", ("runs_act_c", None, "runs_proj_c", None))):
        s["ya"] = s[pr[0]] + (s[pr[1]] if pr[1] else 0); s["yp"] = s[pr[2]] + (s[pr[3]] if pr[3] else 0)
        b, se = fit("ya", ["yp"], s)
        print(f"  {name} {tot}: slope {b[1]:.2f} (t vs 1 {(b[1]-1)/se[1]:+.1f})")
