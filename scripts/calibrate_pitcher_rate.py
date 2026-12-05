"""Calibration of pitcher rate predictions (runs saved per 9: -pred) per variant: slope by role,
and K/BB residual t, from arsenal_experiment caches. Usage: scripts/calibrate_pitcher_rate.py frontier parts ..."""
import sys

import duckdb
import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR, DUCKDB_PATH

EXP = CACHE_DIR / "derived" / "arsenal_experiment"
rows = pd.read_parquet(EXP / "frontier_rate_rows.parquet")
rows = rows[(rows["vol"] >= 30) & rows["y"].notna() & (rows["season"] >= 2016) & (rows["season"] != 2020)]
with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
    pit = con.sql("select season, mlbam_id, sum(so)/sum(bf) k, sum(bb)/sum(bf) bb, sum(gs)/sum(games) gs "
                  "from marts.player_pitching_seasons where bf > 0 group by 1,2").df()
pit["season"] = pit["season"].map(lambda s: s + 1 + (s + 1 == 2020))
def c(d, col):
    m = (d[col] * d["vol"]).groupby(d["season"]).transform("sum") / d["vol"].groupby(d["season"]).transform("sum")
    return d[col] - m
def ols(y, X, w):
    X = np.column_stack([np.ones(len(y)), *X]); W = w / w.sum()
    A = X.T @ (X * W[:, None]); b = np.linalg.solve(A, X.T @ (y * W))
    r = y - X @ b; s2 = (W * r**2).sum() * len(y) / (len(y) - X.shape[1])
    return b, np.sqrt(np.diag(np.linalg.inv(A)) * s2 / len(y))
for v in sys.argv[1:]:
    d = rows.merge(pd.read_parquet(EXP / f"{v}_rate.parquet"), on=["season", "mlbam_id"]).merge(pit, on=["season", "mlbam_id"], how="left")
    d["y"], d["p"] = -c(d, "y"), -c(d, "ml_runs9")
    out = [v]
    for name, m in (("all", d["gs"].notna() | True), ("starters", d["gs"] >= 0.5), ("relievers", d["gs"] < 0.5)):
        s = d[m]; b, se = ols(s["y"].to_numpy(), [s["p"].to_numpy()], s["vol"].to_numpy())
        out.append(f"{name} {b[1]:.2f} ({(b[1]-1)/se[1]:+.1f})")
    s = d.dropna(subset=["k", "bb"]).copy()
    s["e"] = s["y"] - s["p"]; s["k"] = c(s, "k"); s["bb"] = c(s, "bb")
    b, se = ols(s["e"].to_numpy(), [s["p"].to_numpy(), s["k"].to_numpy(), s["bb"].to_numpy()], s["vol"].to_numpy())
    out.append(f"K t {b[2]/se[2]:+.1f}, BB t {b[3]/se[3]:+.1f}")
    print(" | ".join(out))
