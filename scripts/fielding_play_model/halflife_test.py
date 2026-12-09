"""Step 1 (validity) and step 2 (recency ceiling) for a fielding half-life.

plays.parquet from fielding_plays.py: game_date, season, mlbam_id, pos, credit, opp.
Savant season fielding: data/cache/savant/fielding/season=*.parquet.
"""

import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR

PITCHES_DIR = CACHE_DIR / "savant" / "pitches"
PLAYS_PATH = CACHE_DIR / "derived" / "fielding_plays.parquet"     # written by plays.py

PLAYS, SAVANT = PLAYS_PATH, CACHE_DIR / "savant" / "fielding"
RUNS_PER_OUT = 0.8                    # rough run value of turning a hit into an out

pl = pd.read_parquet(PLAYS)
pl["game_date"] = pd.to_datetime(pl["game_date"])
sv = pd.concat(pd.read_parquet(f) for f in sorted(SAVANT.glob("season=*.parquet")))
sv = sv[sv["outs_2"] < 0.5 * sv["outs_total"]]        # non-catchers

# ---- step 1: validity --------------------------------------------------------------
ps = pl.groupby(["season", "mlbam_id"], as_index=False)[["credit", "opp"]].sum()
ps["hb_runs"] = RUNS_PER_OUT * ps["credit"]
v = ps.merge(sv, on=["season", "mlbam_id"])
v = v[v["outs_total"] >= 1500]                       # roughly regulars
print("STEP 1: homebrew season runs vs Savant, non-catchers with 1,500+ outs on the field "
      f"({len(v):,} player-seasons)")
for c in ["range_runs", "inf_of_runs", "total_runs"]:
    print(f"  corr with Savant {c:<12} {v['hb_runs'].corr(v[c]):.2f}")
print("  by season (range):", v.groupby("season").apply(
    lambda g: round(g["hb_runs"].corr(g["range_runs"]), 2), include_groups=False).to_dict())
print(f"  sd homebrew {v['hb_runs'].std():.1f} runs, Savant range {v['range_runs'].std():.1f}")

# year-to-year reliability of each measure (same players, consecutive seasons, per opp)
def yty(df, col, n):
    a = df[["season", "mlbam_id", col, n]].copy()
    b = a.assign(season=a["season"] - 1)
    m = a.merge(b, on=["season", "mlbam_id"], suffixes=("", "_next"))
    m = m[(m[n] > 200) & (m[n + "_next"] > 200)]
    return (m[col] / m[n]).corr(m[col + "_next"] / m[n + "_next"]), len(m)
r, n = yty(ps, "credit", "opp")
print(f"  year-to-year corr of rate: homebrew {r:.2f} (n={n})")
sv2 = sv.assign(fo=sv["outs_total"])
r, n = yty(sv2, "range_runs", "fo")
print(f"  year-to-year corr of rate: Savant range {r:.2f} (n={n})")

# ---- step 2: does recency inside a season matter? --------------------------------
# Season-day index: days since that season's first play, so the offseason gap counts 0.
first = pl.groupby("season")["game_date"].transform("min")
pl["sday"] = (pl["game_date"] - first).dt.days
SEASON_LEN = 186.0
pl["t"] = pl["season"] * SEASON_LEN + pl["sday"]
mid = pl.groupby("season")["sday"].transform("median")
pl["half"] = np.where(pl["sday"] <= mid, 1, 2)

target = ps.rename(columns={"credit": "y_credit", "opp": "y_opp"})[
    ["season", "mlbam_id", "y_credit", "y_opp"]]
target = target[(target["y_opp"] >= 150) & (target["season"] >= 2019)]   # 3 seasons of history


def score(pred: pd.DataFrame) -> pd.Series:
    """Weighted RMSE of next-season credit per opportunity, by target season set."""
    m = target.merge(pred, on=["season", "mlbam_id"], how="left").fillna({"pred": 0.0})
    m = m[m["season"] != 2020]
    err = (m["y_credit"] / m["y_opp"] - m["pred"]) ** 2
    out = {}
    for name, seasons in {"fit 2019-22": range(2019, 2023), "test 2023-26": range(2023, 2027)}.items():
        s = m["season"].isin(seasons)
        out[name] = 100 * np.sqrt(np.average(err[s], weights=m.loc[s, "y_opp"]))
    return pd.Series(out)


def season_weights(w, k):
    parts = []
    for lag, wt in enumerate(w, 1):
        parts.append(ps.assign(season=ps["season"] + lag, c=wt * ps["credit"], o=wt * ps["opp"]))
    t = pd.concat(parts).groupby(["season", "mlbam_id"], as_index=False)[["c", "o"]].sum()
    return t.assign(pred=t["c"] / (t["o"] + k))[["season", "mlbam_id", "pred"]]


def half_life(h, k):
    """Every play in the three seasons before, weighted 0.5 ** (age / h) in season-days."""
    rows = []
    for tgt in sorted(target["season"].unique()):
        x = pl[(pl["season"] < tgt) & (pl["season"] >= tgt - 3)]
        age = tgt * SEASON_LEN - x["t"]
        w = 0.5 ** (age / h)
        g = x.assign(c=w * x["credit"], o=w * x["opp"]).groupby("mlbam_id")[["c", "o"]].sum()
        rows.append(g.assign(season=tgt).reset_index())
    t = pd.concat(rows)
    return t.assign(pred=t["c"] / (t["o"] + k))[["season", "mlbam_id", "pred"]]


def halves(ratio, k):
    """Last season split in halves: second half weighted `ratio` x first; seasons before at 3:2:1."""
    by = pl.groupby(["season", "mlbam_id", "half"], as_index=False)[["credit", "opp"]].sum()
    parts = []
    for lag, wt in enumerate((3.0, 2.0, 1.0), 1):
        x = by.assign(season=by["season"] + lag)
        hw = np.where((lag == 1) & (x["half"] == 2), ratio, 1.0) * wt
        parts.append(x.assign(c=hw * x["credit"], o=hw * x["opp"]))
    t = pd.concat(parts).groupby(["season", "mlbam_id"], as_index=False)[["c", "o"]].sum()
    return t.assign(pred=t["c"] / (t["o"] + k))[["season", "mlbam_id", "pred"]]


print("\nSTEP 2: next season's homebrew credit per 100 opportunities, RMSE (lower is better)")
print("  baseline: predict zero  ", score(target[["season", "mlbam_id"]].assign(pred=0.0)).round(3).to_dict())
res = []
for k in (100, 200, 400, 800, 1600):
    for w in [(1, 1, 1), (3, 2, 1), (5, 3, 1), (1, 0, 0)]:
        res.append(("season " + ":".join(map(str, w)), k, *score(season_weights(w, k))))
    for h in (60, 120, 186, 300, 500, 1000):
        res.append((f"half-life {h} days", k, *score(half_life(h, k))))
    for ratio in (0.5, 1.0, 1.5, 2.0, 3.0):
        res.append((f"halves H2 x{ratio}", k, *score(halves(ratio, k))))
r = pd.DataFrame(res, columns=["predictor", "ballast", "fit", "test"])
best = r.loc[r.groupby("predictor")["fit"].idxmin()].sort_values("fit")
print(best.round(4).to_string(index=False))
