import duckdb, numpy as np, pandas as pd
from bucco.config import DUCKDB_PATH
from bucco.models.schedule import schedule_adjusted
S = "/private/tmp/claude-501/s/056509297388/scratchpad"
con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
lg = con.sql("select season, runs_per_win from marts.league_seasons where not is_shortened_season "
             "order by season").df().set_index("season")["runs_per_win"]
ts = con.sql("select season, team_id, win_pct from marts.team_seasons").df()
mu = con.sql("select season, team_id, opponent_id, games from marts.team_matchups").df()

# 1. stability: last full season's rpw as a guess of this season's
s = lg[lg.index >= 2006]
prev = s.shift(1).dropna(); cur = s.loc[prev.index]
mean_before = pd.Series({y: s[s.index < y].mean() for y in prev.index})
print("seasons", prev.index.min(), "-", prev.index.max(), " sd of rpw", round(s.std(), 3),
      " sd of year-to-year change", round((cur - prev).std(), 3))
print("RMS error as a guess of this season's rpw: last season", round(np.sqrt(((cur - prev) ** 2).mean()), 3),
      " mean of all earlier seasons", round(np.sqrt(((cur - mean_before) ** 2).mean()), 3),
      " corr(last, this)", round(np.corrcoef(prev, cur)[0, 1], 2))

# 2. walk-forward line with three divisors of the same runs
d = pd.read_parquet(f"{S}/team_runs.parquet").merge(ts, on=["season", "team_id"])
d["runs"] = d["war"] * d["rpw"]                       # runs, all WAR terms (prior rpw undone)
d["runs_c"] = d["runs"] - d.groupby("season")["runs"].transform("mean")
d["actual_rpw"] = d["season"].map(lg)
d["x_prior"] = d["runs_c"] / d["rpw"]                 # = production WAR line
d["x_const"] = d["runs_c"]                            # runs line
d["x_oracle"] = d["runs_c"] / d["actual_rpw"]         # target season's own rpw (not knowable)
out = {}
for v in ["x_prior", "x_const", "x_oracle"]:
    errs = []
    for y in sorted(d["season"].unique()):
        tr, te = d[d["season"] < y], d[d["season"] == y]
        if tr["season"].nunique() < 2:
            continue
        b, a = np.polyfit(tr[v], tr["win_pct"], 1)
        neutral = pd.Series(a + b * te[v].to_numpy(), index=te["team_id"].to_numpy())
        adj = schedule_adjusted(neutral, mu[mu["season"] == y])
        errs.append(pd.DataFrame({"season": y, "e": (te["team_id"].map(adj) - te["win_pct"]) * 162}))
    out[v] = pd.concat(errs)
for v, e in out.items():
    by = (e.groupby("season")["e"].apply(lambda x: (x ** 2).mean())
          - out["x_prior"].groupby("season")["e"].apply(lambda x: (x ** 2).mean()))
    t = by.mean() / (by.std() / np.sqrt(len(by))) if by.std() > 0 else float("nan")
    print(f"{v:9s} RMSE {np.sqrt((e['e'] ** 2).mean()):.3f}  better {int((by < 0).sum())}/{len(by)}  t {t:+.1f}")
