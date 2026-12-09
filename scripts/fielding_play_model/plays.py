"""Play-level fielding credit from Statcast pitch data (homebrew outs above expected).

For each ball in play (no HR, no bunts), 2016-2026, one 10-class model (cross-fitted):
  classes: out started by position 1..9 (hit_location, the first fielder), or no out
  q_j = P(class j | exit velo, launch angle, spray, batter side, alignment, season)
  credit_j = 1[j started the out] - q_j     (sums to out - P(out); mean zero)
  opp_j    = q_j / P(out): his share of the ball
Credited to the fielder at position j (fielder_3..fielder_9), positions 3-9 only.
Writes plays.parquet: game_date, season, mlbam_id, pos, credit, resp (r_j * p... opportunity).
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.model_selection import KFold

from bucco.config import CACHE_DIR

PITCHES_DIR = CACHE_DIR / "savant" / "pitches"
PLAYS_PATH = CACHE_DIR / "derived" / "fielding_plays.parquet"     # written by plays.py

ROOT, OUT = PITCHES_DIR, PLAYS_PATH
OUTS = {"field_out", "force_out", "grounded_into_double_play", "double_play", "sac_fly",
        "fielders_choice_out", "fielders_choice", "sac_fly_double_play", "triple_play"}
NOT_OUTS = {"single", "double", "triple", "field_error"}
COLS = ["game_date", "inning_topbot", "events", "des", "stand", "hit_location", "hc_x", "hc_y", "launch_speed",
        "launch_angle", "if_fielding_alignment", "of_fielding_alignment", "type", "bb_type",
        *[f"fielder_{k}" for k in range(2, 10)]]

frames = []
for season in range(2016, 2027):
    d = pd.read_parquet(ROOT / f"season={season}.parquet", columns=COLS)
    d = d[(d["type"] == "X") & d["events"].isin(OUTS | NOT_OUTS)]
    d = d[~d["des"].str.contains("bunt", case=False, na=False)]
    d = d.dropna(subset=["launch_speed", "launch_angle", "hc_x", "hc_y"])
    d["season"] = season
    frames.append(d)
d = pd.concat(frames, ignore_index=True)
d["out"] = d["events"].isin(OUTS).astype(int)
x, y = d["hc_x"] - 125.42, 198.27 - d["hc_y"]
d["spray"] = np.degrees(np.arctan2(x, y))
d["lefty"] = (d["stand"] == "L").astype(int)
for c in ["if_fielding_alignment", "of_fielding_alignment"]:
    d[c] = d[c].astype("category").cat.codes
# NOTE: hc_x/hc_y is where the ball was fielded/landed, partly an outcome; spray angle is the
# standard input; distance is left out of p (it would leak whether the fielder got there).
FEATS = ["launch_speed", "launch_angle", "spray", "lefty", "if_fielding_alignment",
         "of_fielding_alignment", "season"]
print(f"{len(d):,} balls in play; out rate {d['out'].mean():.3f}", flush=True)

# outs with no recorded first fielder cannot be labelled; drop them (about 5% of outs)
d = d[(d["out"] == 0) | d["hit_location"].between(1, 9)].reset_index(drop=True)
d["cls"] = np.where(d["out"] == 1, d["hit_location"].fillna(0).astype(int), 0)
print(f"{len(d):,} balls kept; class shares", d["cls"].value_counts(normalize=True).round(3)
      .sort_index().to_dict(), flush=True)

q = np.zeros((len(d), 10))                         # column 0: no out; j: out started by j
kf = KFold(3, shuffle=True, random_state=0)
for tr, te in kf.split(d):
    # lr 0.15 diverged (held-out logloss 18); 0.05 with early stopping is calibrated
    m = HGB(max_iter=500, min_samples_leaf=200, learning_rate=0.05,
            early_stopping=True).fit(d.iloc[tr][FEATS], d.iloc[tr]["cls"])
    pr = m.predict_proba(d.iloc[te][FEATS])
    for ci, cls in enumerate(m.classes_):
        q[te, int(cls)] = pr[:, ci]
    print("  fold done", flush=True)
ll = -np.mean(np.log(np.clip(q[np.arange(len(d)), d["cls"].to_numpy()], 1e-9, 1)))
pout = 1.0 - q[:, 0]
print(f"logloss {ll:.4f}; mean P(out) {pout.mean():.3f} vs actual {d['out'].mean():.3f}",
      flush=True)
rows = []
for j in range(3, 10):
    made = (d["cls"] == j).astype(float)
    rows.append(pd.DataFrame({"game_date": d["game_date"], "season": d["season"],
                              "home": (d["inning_topbot"] == "Top").to_numpy(),
                              "mlbam_id": d[f"fielder_{j}"], "pos": j,
                              "credit": made - q[:, j], "opp": q[:, j] / np.clip(pout, 1e-6, 1)}))
plays = pd.concat(rows, ignore_index=True)
plays = plays[plays["opp"] > 0.02].dropna(subset=["mlbam_id"])   # balls he could plausibly get
plays["mlbam_id"] = plays["mlbam_id"].astype("int64")
plays.to_parquet(OUT)
print(f"{len(plays):,} fielder-plays written", flush=True)
