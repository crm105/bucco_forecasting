"""Play-level fielding, v4/v5: plays_v2.py's model with the ballpark (q_park) plus Statcast's
projected distance (hit_distance_sc). v4: air balls only (fly balls, line drives, popups;
missing for ground balls). v5 (argument `all`): ground balls too, where it is the first bounce
(follows launch angle, stays inside 150 feet). Same balls, classes and folds as v2.

    uv run python scripts/fielding_play_model/plays_v4.py [all | noalign]

Writes data/cache/derived/fielding_plays_v4.parquet (v5 with `all`; with `noalign`, v4 without
the infield and outfield alignment labels, fielding_plays_v4_noalign.parquet, to measure what
they add) with v2's columns, except pout_nopark;
q_nopark is v2's, carried over by ball and position (missing where v2 dropped the row).
"""
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.model_selection import KFold

from bucco.config import CACHE_DIR

PITCHES_DIR = CACHE_DIR / "savant" / "pitches"
MAX_ITER = 500
ALL_BALLS = len(sys.argv) > 1 and sys.argv[1] == "all"
NO_ALIGN = len(sys.argv) > 1 and sys.argv[1] == "noalign"
OUT = CACHE_DIR / "derived" / ("fielding_plays_v4_noalign.parquet" if NO_ALIGN
                               else f"fielding_plays_v{5 if ALL_BALLS else 4}.parquet")
OUTS = {"field_out", "force_out", "grounded_into_double_play", "double_play", "sac_fly",
        "fielders_choice_out", "fielders_choice", "sac_fly_double_play", "triple_play"}
NOT_OUTS = {"single", "double", "triple", "field_error"}
COLS = ["game_pk", "game_date", "inning_topbot", "home_team", "away_team", "batter", "events",
        "des", "stand", "hit_location", "hc_x", "hc_y", "launch_speed", "launch_angle",
        "if_fielding_alignment", "of_fielding_alignment", "type", "on_1b", "on_2b", "on_3b",
        "outs_when_up", "bb_type", "hit_distance_sc", *[f"fielder_{k}" for k in range(2, 10)]]
SEASONS = range(2016, 2027)

frames = []
for season in SEASONS:
    d = pd.read_parquet(PITCHES_DIR / f"season={season}.parquet", columns=COLS)
    d = d[(d["type"] == "X") & d["events"].isin(OUTS | NOT_OUTS)]
    d = d[~d["des"].str.contains("bunt", case=False, na=False)]
    d = d.dropna(subset=["launch_speed", "launch_angle", "hc_x", "hc_y"])
    d["season"] = season
    frames.append(d)
d = pd.concat(frames, ignore_index=True)

speed = pd.concat(pd.read_parquet(CACHE_DIR / "savant" / "players" / f"season={s}.parquet",
                                  columns=["season", "mlbam_id", "player_type", "sprint_speed"])
                  for s in SEASONS)
speed = speed[speed["player_type"] == "batter"].groupby(["season", "mlbam_id"], as_index=False)[
    "sprint_speed"].mean().rename(columns={"mlbam_id": "batter"})
d = d.merge(speed, on=["season", "batter"], how="left")
sched = pd.concat(pd.read_parquet(CACHE_DIR / "mlb_api" / "schedules" / f"season={s}.parquet",
                                  columns=["game_pk", "venue_id", "home_team_id", "away_team_id"])
                  for s in SEASONS).drop_duplicates("game_pk")
d = d.merge(sched, on="game_pk", how="left")
print(f"{len(d):,} balls; sprint speed missing {d['sprint_speed'].isna().mean():.1%}, "
      f"venue missing {d['venue_id'].isna().mean():.1%}", flush=True)

d["out"] = d["events"].isin(OUTS).astype(int)
d = d[(d["out"] == 0) | d["hit_location"].between(1, 9)].reset_index(drop=True)
d["cls"] = np.where(d["out"] == 1, d["hit_location"].fillna(0).astype(int), 0)
x, y = d["hc_x"] - 125.42, 198.27 - d["hc_y"]
d["spray"] = np.degrees(np.arctan2(x, y))
d["lefty"] = (d["stand"] == "L").astype(int)
for c in ("on_1b", "on_2b", "on_3b"):
    d["r" + c[3]] = d[c].notna().astype(int)
d["outs"] = d["outs_when_up"].astype(float)
d["dist_air"] = d["hit_distance_sc"] if ALL_BALLS \
    else d["hit_distance_sc"].where(d["bb_type"] != "ground_ball")
for c in ("if_fielding_alignment", "of_fielding_alignment", "venue_id"):
    d[c + "_code"] = d[c].astype("category").cat.codes      # -1 for missing
BASE = ["launch_speed", "launch_angle", "spray", "lefty", "if_fielding_alignment_code",
        "of_fielding_alignment_code", "season", "sprint_speed", "r1", "r2", "r3", "outs"]
if NO_ALIGN:
    BASE = [f for f in BASE if "alignment" not in f]
SPECS = {"q_park": [*BASE, "venue_id_code", "dist_air"]}
CATEGORICAL = {"if_fielding_alignment_code", "of_fielding_alignment_code", "venue_id_code"}

kf = KFold(3, shuffle=True, random_state=0)
q = {}
for name, feats in SPECS.items():
    q[name] = np.zeros((len(d), 10))
    cat = [f in CATEGORICAL for f in feats]
    X = d[feats].astype(float).to_numpy()
    for c, is_cat in zip(range(len(feats)), cat, strict=True):
        if is_cat:
            X[X[:, c] < 0, c] = np.nan
    for tr, te in kf.split(d):
        m = HGB(max_iter=MAX_ITER, min_samples_leaf=200, learning_rate=0.05, early_stopping=True,
                categorical_features=cat, random_state=0).fit(X[tr], d["cls"].to_numpy()[tr])
        pr = m.predict_proba(X[te])
        for ci, cls in enumerate(m.classes_):
            q[name][te, int(cls)] = pr[:, ci]
        print(f"  {name}: fold done ({m.n_iter_} iterations)", flush=True)
    true = q[name][np.arange(len(d)), d["cls"].to_numpy()]
    print(f"{name}: log loss {-np.mean(np.log(np.clip(true, 1e-12, 1))):.4f}", flush=True)

home = (d["inning_topbot"] == "Top").to_numpy()
team_id = np.where(home, d["home_team_id"], d["away_team_id"])
v2 = pd.read_parquet(CACHE_DIR / "derived" / "fielding_plays_v2.parquet",
                     columns=["ball", "pos", "q_nopark"]).set_index(["ball", "pos"])["q_nopark"]
pout = 1.0 - q["q_park"][:, 0]
rows = []
for j in range(3, 10):
    rows.append(pd.DataFrame({
        "ball": d.index, "game_date": d["game_date"], "season": d["season"],
        "game_pk": d["game_pk"], "home": home, "team_id": team_id, "venue_id": d["venue_id"],
        "mlbam_id": d[f"fielder_{j}"], "pos": j, "made": (d["cls"] == j).astype(float),
        "out": d["out"], "q_park": q["q_park"][:, j],
        "q_nopark": v2.reindex(pd.MultiIndex.from_arrays([d.index, np.full(len(d), j)])
                               ).to_numpy(),
        "pout_park": pout,
        "opp": q["q_park"][:, j] / np.clip(pout, 1e-6, 1)}))
plays = pd.concat(rows, ignore_index=True)
plays = plays[(plays["opp"] > 0.02) | (plays["made"] == 1)].dropna(subset=["mlbam_id"])
plays["mlbam_id"] = plays["mlbam_id"].astype("int64")
OUT.parent.mkdir(parents=True, exist_ok=True)
plays.to_parquet(OUT)
print(f"{len(plays):,} fielder-plays written to {OUT}", flush=True)
