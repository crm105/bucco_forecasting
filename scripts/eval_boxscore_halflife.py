"""Ceiling check (docs/R&D/ml_without_marcel.md, 2026-12-06): per-stat event half-life + shrink over box-score history vs the existing
fixed blends (equal or 5/4/3, shrunk 200/600/1200 PA). Each candidate is linearly calibrated
(PA-weighted OLS) on targets 2005-2016, scored on 2017-2026 (2020 excluded) by PA-weighted
RMSE of next season's stat.

    uv run python scripts/eval_boxscore_halflife.py
"""
import duckdb
import numpy as np
import pandas as pd

from bucco.config import DUCKDB_PATH

STATS = ["off600", "off600_mle", "k", "bbr", "hrr", "sbr", "iso", "babip"]
c = duckdb.connect(str(DUCKDB_PATH), read_only=True)
f = c.execute("select * from marts.ml_batter_features").df()
s = c.execute("select * from marts.ml_batter_shrunk").df()
d = f.merge(s, on=["season", "mlbam_id"], how="left")
nxt = f[["season", "mlbam_id", "y1_pa"] + [f"y1_{x}" for x in STATS]].copy()
nxt["season"] -= 1          # row t+1's y1 = season t's actual
nxt.columns = ["season", "mlbam_id", "t_pa"] + [f"t_{x}" for x in STATS]
d = d.merge(nxt, on=["season", "mlbam_id"])
d = d[(d["t_pa"] > 0) & (d["season"] != 2020) & (d["season"] >= 2005) & (d["season"] <= 2026)]
d = d[sum(d[f"y{k}_pa"].fillna(0) for k in (1, 2, 3, 4)) > 0]
train, test = d["season"] <= 2016, d["season"] >= 2017

def score(x, y, w):
    x = x.fillna(0.0)
    X = np.c_[np.ones(len(x)), x]
    b = np.linalg.lstsq(X[train] * np.sqrt(w[train])[:, None], y[train] * np.sqrt(w[train]), rcond=None)[0]
    e = y - X @ b
    return np.sqrt(np.average(e[test] ** 2, weights=w[test])), np.sqrt(np.average(e[train] ** 2, weights=w[train]))

def hl(stat, h, k):
    num = den = 0.0
    after = 0.0
    for i in (1, 2, 3, 4):
        pa = d[f"y{i}_pa"].fillna(0.0)
        v = d[f"y{i}_{stat}"]
        pa = pa.where(v.notna(), 0.0)
        w = 0.5 ** ((after + pa / 2) / h)
        num = num + (w * pa * v.fillna(0.0))
        den = den + w * pa
        after = after + d[f"y{i}_pa"].fillna(0.0)
    return num / (den + k)

rows = []
for st in STATS:
    y, w = d[f"t_{st}"].to_numpy(), d["t_pa"].to_numpy()
    ok = ~np.isnan(y)
    y, w = np.nan_to_num(y), np.where(ok, w, 0.0)
    ex = {c_: score(d[c_], y, w) for c_ in d.columns if c_.startswith("s") and c_.endswith(f"_{st}")
          and c_[1:].split("_")[0][:-1].isdigit()}
    best_ex = min(ex, key=lambda c_: ex[c_][1])          # chosen on train
    grid = {(h, k): score(hl(st, h, k), y, w) for h in (150, 300, 600, 1000, 1500, 2500, 4000, 1e9)
            for k in (0, 100, 200, 400, 800, 1600)}
    best_hl = min(grid, key=lambda g: grid[g][1])
    rows.append({"stat": st, "best existing": best_ex, "existing test": ex[best_ex][0],
                 "half-life PA": best_hl[0], "shrink PA": best_hl[1], "half-life test": grid[best_hl][0],
                 "change": grid[best_hl][0] / ex[best_ex][0] - 1,
                 "best existing on test": min(v[0] for v in ex.values())})
r = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(f"rows: train {train.sum()}, test {test.sum()}")
print(r.round(4).to_string(index=False, formatters={"change": "{:+.2%}".format}))
