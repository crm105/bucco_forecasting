"""Double plays: credit beyond the first out, split between starter and pivot.

    uv run python scripts/fielding_play_model/dp_pivot.py

Opportunities: ground balls (no bunts) with a runner on first and fewer than two outs, fielded
by first, second, third or short, that became an out (field out, force out, fielder's choice
out, double play). The play measure credits the first out only. A cross-fitted classifier gives
each opportunity's chance of a double play from exit velocity, launch angle, spray, batter
side, the batter's sprint speed, who fielded it, outs, runners on second and third, infield
alignment and season. e = double play - expected; worth v runs, v = the season's mean RE24 gap
between a double play and another out from that base-out state (re24.py). The starter is the
fielder who handled the ball; the pivot is the second baseman when third or short started it,
the shortstop when first or second did. The pivot's share alpha comes from the true
(split-half) variance of e per opportunity in each role. Writes
data/cache/derived/fielding_plays_v4rd.parquet: v4r plus adjustment rows (adj, in outs).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.model_selection import KFold

from bucco.config import CACHE_DIR

DERIVED = CACHE_DIR / "derived"
OUTS = ["field_out", "force_out", "fielders_choice_out", "grounded_into_double_play",
        "double_play"]
rows = []
for s in range(2016, 2027):
    d = pd.read_parquet(CACHE_DIR / "savant" / "pitches" / f"season={s}.parquet",
                        columns=["type", "events", "des", "bb_type", "hit_location", "game_pk",
                                 "at_bat_number", "batter", "stand", "launch_speed",
                                 "launch_angle", "hc_x", "hc_y", "on_1b", "on_2b", "on_3b",
                                 "outs_when_up", "if_fielding_alignment", "fielder_3",
                                 "fielder_4", "fielder_5", "fielder_6"])
    d = d[(d["type"] == "X") & (d["bb_type"] == "ground_ball") & d["on_1b"].notna()
          & (d["outs_when_up"] < 2) & d["hit_location"].isin([3, 4, 5, 6])
          & d["events"].isin(OUTS) & ~d["des"].str.contains("bunt", case=False, na=False)]
    rows.append(d.assign(season=s))
d = pd.concat(rows, ignore_index=True).dropna(subset=["launch_speed", "launch_angle"])
speed = pd.concat(pd.read_parquet(CACHE_DIR / "savant" / "players" / f"season={s}.parquet",
                                  columns=["season", "mlbam_id", "player_type", "sprint_speed"])
                  for s in range(2016, 2027))
speed = speed[speed["player_type"] == "batter"].groupby(["season", "mlbam_id"], as_index=False)[
    "sprint_speed"].mean().rename(columns={"mlbam_id": "batter"})
d = d.merge(speed, on=["season", "batter"], how="left")
re = pd.read_parquet(DERIVED / "re24_pa.parquet",
                     columns=["game_pk", "at_bat_number", "outs", "bases", "re24"])
d = d.merge(re, on=["game_pk", "at_bat_number"], how="left")
d["dp"] = d["events"].isin(["grounded_into_double_play", "double_play"]).astype(int)
print(f"opportunities {len(d):,}; double-play rate {d['dp'].mean():.1%}", flush=True)

# value of a double play over another out, by season and base-out state
g = d.groupby(["season", "outs", "bases", "dp"])["re24"].mean().unstack("dp")
v = (g[0] - g[1]).rename("v")
d = d.merge(v.reset_index(), on=["season", "outs", "bases"], how="left")
print(f"value of a double play over another out: mean {d['v'].mean():.3f} runs", flush=True)

d["spray"] = np.degrees(np.arctan2(d["hc_x"] - 125.42, 198.27 - d["hc_y"]))
d["lefty"] = (d["stand"] == "L").astype(int)
d["r2"] = d["on_2b"].notna().astype(int)
d["r3"] = d["on_3b"].notna().astype(int)
d["align"] = d["if_fielding_alignment"].astype("category").cat.codes.astype(float)
d.loc[d["align"] < 0, "align"] = np.nan
FEATS = ["launch_speed", "launch_angle", "spray", "lefty", "sprint_speed", "hit_location",
         "outs_when_up", "r2", "r3", "align", "season"]
cat = [f in ("hit_location", "align") for f in FEATS]
X = d[FEATS].astype(float).to_numpy()
p = np.zeros(len(d))
for tr, te in KFold(3, shuffle=True, random_state=0).split(d):
    m = HGB(max_iter=500, min_samples_leaf=200, learning_rate=0.05, early_stopping=True,
            categorical_features=cat, random_state=0).fit(X[tr], d["dp"].to_numpy()[tr])
    p[te] = m.predict_proba(X[te])[:, 1]
d["e"] = d["dp"] - p
d["runs"] = d["v"] * d["e"]
ll = -np.mean(d["dp"] * np.log(p) + (1 - d["dp"]) * np.log(1 - p))
base = d["dp"].mean()
ll0 = -np.mean(d["dp"] * np.log(base) + (1 - d["dp"]) * np.log(1 - base))
print(f"log loss {ll:.4f} (base rate {ll0:.4f})", flush=True)

d["starter"] = np.select([d["hit_location"] == k for k in (3, 4, 5, 6)],
                         [d[f"fielder_{k}"] for k in (3, 4, 5, 6)])
d["pivot"] = np.where(d["hit_location"].isin([5, 6]), d["fielder_4"], d["fielder_6"])
d["pivot_pos"] = np.where(d["hit_location"].isin([5, 6]), 4, 6)
d["half"] = d["game_pk"] % 2


def true_var(role, min_half=20):
    h = d.groupby(["season", role, "half"]).agg(r=("runs", "sum"), n=("runs", "size")) \
        .unstack("half")
    h.columns = ["r0", "r1", "n0", "n1"]
    h = h[(h["n0"] >= min_half) & (h["n1"] >= min_half)]
    a, b = h["r0"] / h["n0"], h["r1"] / h["n1"]
    return float(np.cov(a, b)[0, 1]), a.corr(b), len(h)


vs, rs, ns = true_var("starter")
vp, rp, npv = true_var("pivot")
alpha = max(vp, 0.0) / (max(vs, 0.0) + max(vp, 0.0))
print(f"starter: split-half r {rs:.3f} (n {ns}), true variance {vs:.2e}")
print(f"pivot:   split-half r {rp:.3f} (n {npv}), true variance {vp:.2e}")
print(f"alpha (pivot's share) {alpha:.3f}")
tot = d.groupby(["season", "starter"])["runs"].sum()
n_starts = d.groupby(["season", "starter"]).size()
print(f"double-play runs per starter-season (60+ chances): sd {tot[n_starts >= 60].std():.2f}")

adj = []
for role, pos, share in (("starter", d["hit_location"], 1 - alpha),
                         ("pivot", d["pivot_pos"], alpha)):
    a = d.assign(mlbam_id=d[role], pos=pos).groupby(
        ["season", "mlbam_id", "pos", "half"], as_index=False).agg(
        runs=("runs", "sum"), game_pk=("game_pk", "first"))
    a["adj"] = share * a["runs"] / 0.8
    adj.append(a.drop(columns=["runs", "half"]))
adj = pd.concat(adj, ignore_index=True).dropna(subset=["mlbam_id"])
adj["mlbam_id"] = adj["mlbam_id"].astype("int64")
adj["pos"] = adj["pos"].astype(int)
v4r = pd.read_parquet(DERIVED / "fielding_plays_v4r.parquet")
add = adj.assign(made=0.0, out=0, q_park=0.0, pout_park=0.0, opp=0.0)
pd.concat([v4r, add], ignore_index=True).to_parquet(DERIVED / "fielding_plays_v4rd.parquet")
print(f"written {DERIVED / 'fielding_plays_v4rd.parquet'} (+{len(add):,} adjustment rows)")
