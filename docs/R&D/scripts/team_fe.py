import numpy as np, pandas as pd, statsmodels.api as sm
S = "/private/tmp/claude-501/s/056509297388/scratchpad"
x = pd.read_parquet(f"{S}/depth_resid.parquet")[["season", "team_id", "resid", "org_hit"]]
y = pd.read_parquet(f"{S}/org_mech.parquet")
y["od_old"] = y["bat_od_rate_old"] + y["pit_od_rate_old"]
x = x.merge(y[["season", "team_id", "od_old"]], on=["season", "team_id"], how="left")
x = x.sort_values(["team_id", "season"])
x["z"] = (x["org_hit"] - x["org_hit"].mean()) / x["org_hit"].std()
g = x.groupby("team_id")
# walk-forward team effect: mean of the team's earlier misses (any number of seasons)
x["fe_resid"] = g["resid"].transform(lambda s: s.shift(1).expanding().mean())
x["fe_resid3"] = g["resid"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
x["fe_od_old"] = g["od_old"].transform(lambda s: s.shift(1).expanding().mean())
x["lag_z"] = g["z"].shift(1)

def fit(d, cols):
    d = d.dropna(subset=cols + ["resid"])
    f = sm.OLS(d["resid"], sm.add_constant(d[cols])).fit(cov_type="cluster", cov_kwds={"groups": d["season"]})
    return ", ".join(f"{c} {f.params[c]:+.2f} (t {f.tvalues[c]:+.1f})" for c in cols) + f"  n={len(d)}"

print("Team effect = mean of the team's earlier misses (walk-forward); wins per win of past miss")
for cols in (["fe_resid"], ["fe_resid3"], ["fe_od_old"], ["z"], ["z", "fe_resid"], ["lag_z"], ["z", "lag_z"]):
    print("  ", fit(x, cols))
# same restricted to 2019-26, where org_hit is strong
r = x[x["season"] >= 2019]
print("2019-26 only:")
for cols in (["fe_resid"], ["fe_resid3"], ["z"], ["lag_z"]):
    print("  ", fit(r, cols))
# in-sample team dummies: how much of the residual variance is team identity at all?
d = x.dropna(subset=["resid"])
dummies = pd.get_dummies(d["team_id"], prefix="t", drop_first=True, dtype=float)
f = sm.OLS(d["resid"], sm.add_constant(dummies)).fit()
print(f"in-sample team dummies: R2 {f.rsquared:.3f}, adj R2 {f.rsquared_adj:+.3f}, F p {f.f_pvalue:.2f}")
# permutation: org_hit's t against t's of random team-level series? shuffle org_hit within season
rng = np.random.default_rng(0)
ts = []
dd = x.dropna(subset=["z"])
for _ in range(2000):
    zz = dd.groupby("season")["z"].transform(lambda s: s.sample(frac=1, random_state=int(rng.integers(1e9))).to_numpy())
    f = sm.OLS(dd["resid"], sm.add_constant(zz)).fit()
    ts.append(f.tvalues.iloc[1])
f0 = sm.OLS(dd["resid"], sm.add_constant(dd["z"])).fit()
print(f"permutation (shuffle within season): plain t {f0.tvalues.iloc[1]:.2f}, share of |t| >= it: {np.mean(np.abs(ts) >= abs(f0.tvalues.iloc[1])):.3f}")
