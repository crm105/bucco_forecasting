import duckdb
import numpy as np
import pandas as pd

c = duckdb.connect("data/bucco.duckdb", read_only=True)
h = c.sql("""select f.season, f.mlbam_id, f.fielding_runs as runs, f.outs_total as outs, f.outs_c as outs_2,
                    coalesce(b.pa,0) as pa, b.last_team_id as team
             from staging.stg_savant__fielding f
             left join marts.player_batting_seasons b using (season, mlbam_id)
             where coalesce(b.is_pitcher,false) = false""").df()
h = h[h.outs_2 < 0.5 * h.outs]                       # non-catchers (catchers: framing per pitch)
h["opa"] = h.outs / h.pa.where(h.pa > 0)
W = (3, 2, 1)
def hist(col, k):
    parts = [h.assign(season=h.season + i, r=w * h.runs, d=w * h[col]) for i, w in enumerate(W, 1)]
    t = pd.concat(parts).groupby(["season", "mlbam_id"], as_index=False)[["r", "d"]].sum()
    return t.assign(rate=t.r / (t.d + k))[["season", "mlbam_id", "rate"]]
tgt = h[(h.season >= 2017) & (h.season != 2020) & (h.outs > 0)]
def score(col, k):
    m = tgt.merge(hist(col, k), on=["season", "mlbam_id"], how="left").fillna({"rate": 0})
    m["pred"] = m.rate * m[col]
    return m
res = {}
for k in (500, 1000, 2000):
    res[("PA", k)] = score("pa", k)
for k in (3000, 6000, 10000, 15000):
    res[("outs", k)] = score("outs", k)
def rmse(m, mask=None):
    m = m if mask is None else m[mask(m)]
    return np.sqrt(((m.runs - m.pred) ** 2).mean())
rows = []
for (b, k), m in res.items():
    team = m.groupby(["season", "team"]).apply(lambda g: (g.runs.sum() - g.pred.sum()), include_groups=False)
    rows.append({"base": b, "ballast": k, "all": rmse(m), "n": len(m),
                 "regulars": rmse(m, lambda x: x.pa >= 400),
                 "def_subs": rmse(m, lambda x: x.opa > 1.5 * x.opa.median()),
                 "dh_heavy": rmse(m, lambda x: x.opa < 0.5 * x.opa.median()),
                 "team_rmse": np.sqrt((team ** 2).mean())})
print(pd.DataFrame(rows).round(3).to_string(index=False))
m = res[("PA", 1000)]
med = m.opa.median()
print("\nmedian outs per PA", round(med, 2))
for name, mask in {"def subs (outs/PA > 1.5x median)": m.opa > 1.5 * med,
                   "DH-heavy (outs/PA < 0.5x median)": m.opa < 0.5 * med}.items():
    g = m[mask]
    print(f"{name}: {len(g)} player-seasons, share of all fielding |runs| {g.runs.abs().sum() / m.runs.abs().sum():.1%}, share of outs {g.outs.sum() / m.outs.sum():.1%}")
