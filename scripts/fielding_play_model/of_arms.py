"""Outfield arms: runs beyond the out, valued by RE24, credited to the outfielder.

    uv run python scripts/fielding_play_model/of_arms.py [weight]

Redo of advance.py with our own RE24 run values (re24.py) in place of Statcast's
delta_run_exp, which misprices baserunner outcomes, and only for balls fielded by an outfielder
(hit_location 7-9; infield double plays have their own credit, dp_pivot.py). A cross-fitted
gradient-boosted regressor predicts each ball's RE24 from the ball (exit velocity, launch angle,
spray, hit distance, batter side, outfield alignment, season), the batter's sprint speed,
runners and outs, the ballpark and what happened (out by 7, 8 or 9, single, double, triple,
error). The residual is runners held, thrown out, or advancing on the throw or a tag-up beyond
expectation; its negative (runs saved) goes to the outfielder who handled the ball.
Prints the arm credit's split-half reliability and its same-season agreement with Statcast's
arm runs, then writes data/cache/derived/fielding_plays_v4rda.parquet: v4rd plus adjustment
rows (adj, in outs; weight x runs / 0.8). Weight 0.5 by default: the arm credit is noisier
than Statcast's or DRS's arm runs (their slopes on it 0.38 and 0.53), and half weight gave the
best reliability and agreement with both (fielding_play_model.md).
"""
import sys

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR
from sklearn.model_selection import KFold

from bucco.config import CACHE_DIR, DUCKDB_PATH

DERIVED = CACHE_DIR / "derived"
WEIGHT = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
OUTS = {"field_out", "force_out", "double_play", "sac_fly", "fielders_choice_out",
        "fielders_choice", "sac_fly_double_play", "triple_play"}
HIT_CLS = {"single": 10, "double": 11, "triple": 12, "field_error": 13}
COLS = ["game_pk", "at_bat_number", "inning_topbot", "batter", "events", "des", "stand",
        "hit_location", "hc_x", "hc_y", "launch_speed", "launch_angle", "hit_distance_sc",
        "of_fielding_alignment", "type", "on_1b", "on_2b", "on_3b", "outs_when_up",
        "fielder_7", "fielder_8", "fielder_9"]
SEASONS = range(2016, 2027)

frames = []
for season in SEASONS:
    d = pd.read_parquet(CACHE_DIR / "savant" / "pitches" / f"season={season}.parquet",
                        columns=COLS)
    d = d[(d["type"] == "X") & d["events"].isin(OUTS | set(HIT_CLS))
          & d["hit_location"].isin([7, 8, 9])]
    d = d[~d["des"].str.contains("bunt", case=False, na=False)]
    d = d.dropna(subset=["launch_speed", "launch_angle", "hc_x", "hc_y"])
    frames.append(d.assign(season=season))
d = pd.concat(frames, ignore_index=True)
speed = pd.concat(pd.read_parquet(CACHE_DIR / "savant" / "players" / f"season={s}.parquet",
                                  columns=["season", "mlbam_id", "player_type", "sprint_speed"])
                  for s in SEASONS)
speed = speed[speed["player_type"] == "batter"].groupby(["season", "mlbam_id"], as_index=False)[
    "sprint_speed"].mean().rename(columns={"mlbam_id": "batter"})
d = d.merge(speed, on=["season", "batter"], how="left")
sched = pd.concat(pd.read_parquet(CACHE_DIR / "mlb_api" / "schedules" / f"season={s}.parquet",
                                  columns=["game_pk", "venue_id"])
                  for s in SEASONS).drop_duplicates("game_pk")
d = d.merge(sched, on="game_pk", how="left")
re = pd.read_parquet(DERIVED / "re24_pa.parquet", columns=["game_pk", "at_bat_number", "re24"])
d = d.merge(re, on=["game_pk", "at_bat_number"], how="left").dropna(subset=["re24"])
d = d.reset_index(drop=True)

d["out"] = d["events"].isin(OUTS).astype(int)
d["cls"] = np.where(d["out"] == 1, d["hit_location"].astype(int),
                    d["events"].map(HIT_CLS).fillna(0).astype(int))
d["spray"] = np.degrees(np.arctan2(d["hc_x"] - 125.42, 198.27 - d["hc_y"]))
d["lefty"] = (d["stand"] == "L").astype(int)
for c in ("on_1b", "on_2b", "on_3b"):
    d["r" + c[3]] = d[c].notna().astype(int)
d["runners"] = d["r1"] + d["r2"] + d["r3"]
d["outs"] = d["outs_when_up"].astype(float)
for c in ("of_fielding_alignment", "venue_id"):
    d[c + "_code"] = d[c].astype("category").cat.codes.astype(float)
    d.loc[d[c + "_code"] < 0, c + "_code"] = np.nan
FEATS = ["launch_speed", "launch_angle", "spray", "hit_distance_sc", "lefty",
         "of_fielding_alignment_code", "season", "sprint_speed", "r1", "r2", "r3", "outs",
         "venue_id_code", "cls"]
cat = [f in ("of_fielding_alignment_code", "venue_id_code", "cls") for f in FEATS]
X = d[FEATS].astype(float).to_numpy()
y = d["re24"].to_numpy()
pred = np.zeros(len(d))
for tr, te in KFold(3, shuffle=True, random_state=0).split(d):
    m = HGBR(max_iter=500, min_samples_leaf=200, learning_rate=0.05, early_stopping=True,
             categorical_features=cat, random_state=0).fit(X[tr], y[tr])
    pred[te] = m.predict(X[te])
    print(f"  fold done ({m.n_iter_} iterations)", flush=True)
d["runs"] = pred - y                                  # runs saved beyond expectation
print(f"{len(d):,} outfield balls; R^2 {1 - d['runs'].var() / y.var():.3f}; residual sd "
      f"{d['runs'].std():.3f} runs; with runners on {d['runs'][d['runners'] > 0].std():.3f}, "
      f"bases empty {d['runs'][d['runners'] == 0].std():.3f}", flush=True)

d["fielder"] = np.select([d["hit_location"] == k for k in (7, 8, 9)],
                         [d[f"fielder_{k}"] for k in (7, 8, 9)])
d["half"] = d["game_pk"] % 2
# split-half: player-season arm runs per ball, odd vs even games
h = d.groupby(["season", "fielder", "half"]).agg(r=("runs", "sum"), n=("runs", "size")) \
    .unstack("half")
h.columns = ["r0", "r1", "n0", "n1"]
h = h[(h["n0"] >= 40) & (h["n1"] >= 40)]
r = h["r0"].corr(h["r1"])
rate_cov = np.cov(h["r0"] / h["n0"], h["r1"] / h["n1"])[0, 1]
print(f"split-half r (totals) {r:.3f} -> full season {2 * r / (1 + r):.3f}; n {len(h)}; "
      f"true sd per ball {np.sqrt(max(rate_cov, 0)):.4f} runs")

tot = d.groupby(["season", "fielder"]).agg(arm=("runs", "sum"), n=("runs", "size")).reset_index()
tot = tot.rename(columns={"fielder": "mlbam_id"})
with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
    sc = con.sql("select season, mlbam_id, arm_runs from staging.stg_savant__fielding").df()
v = tot[tot["n"] >= 150].merge(sc, on=["season", "mlbam_id"])
print(f"arm runs per player-season (150+ balls): sd {v['arm'].std():.2f}, Statcast arm sd "
      f"{v['arm_runs'].std():.2f}; same-season r with Statcast arm runs "
      f"{v['arm'].corr(v['arm_runs']):.3f} (n {len(v)})")
nxt = tot[tot["n"] >= 150].assign(season=lambda x: x["season"] - 1)
yy = tot[tot["n"] >= 150].merge(nxt, on=["season", "mlbam_id"], suffixes=("", "_next"))
print(f"year to year r {yy['arm'].corr(yy['arm_next']):.3f} (n {len(yy)})")

a = d.assign(mlbam_id=d["fielder"], pos=d["hit_location"]).groupby(
    ["season", "mlbam_id", "pos", "half"], as_index=False).agg(
    runs=("runs", "sum"), game_pk=("game_pk", "first"))
a["adj"] = WEIGHT * a["runs"] / 0.8
a = a.drop(columns=["runs", "half"]).dropna(subset=["mlbam_id"])
a["mlbam_id"] = a["mlbam_id"].astype("int64")
a["pos"] = a["pos"].astype(int)
v4rd = pd.read_parquet(DERIVED / "fielding_plays_v4rd.parquet")
add = a.assign(made=0.0, out=0, q_park=0.0, pout_park=0.0, opp=0.0)
name = "fielding_plays_v4rda.parquet" if WEIGHT == 0.5 else \
    f"fielding_plays_v4rda_w{WEIGHT:g}.parquet"
pd.concat([v4rd, add], ignore_index=True).to_parquet(DERIVED / name)
print(f"written {DERIVED / name} (+{len(add):,} adjustment rows)")
