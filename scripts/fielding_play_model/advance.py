"""Play-level fielding: runs beyond the out (arms, double plays, holding runners).

    uv run python scripts/fielding_play_model/advance.py

Same balls and row order as plays_v2.py (ball ids match). A cross-fitted gradient-boosted
regressor predicts each ball's Statcast delta_run_exp from the ball (exit velocity, launch
angle, spray, batter side, alignment, season), the batter's sprint speed, runners and outs, the
ballpark and what happened (out started by position 1-9, single, double, triple, error). The
residual is what the defence did beyond turning the ball into an out or not: extra bases taken
or held, runners thrown out, double plays turned, sacrifice flies. Its negative (runs saved) is
credited to the fielder who handled the ball (hit_location, positions 3-9), on hits and outs.
Writes data/cache/derived/fielding_advance.parquet: ball, season, home (his team at home),
mlbam_id, pos, adv_runs (runs saved beyond expectation).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR
from sklearn.model_selection import KFold

from bucco.config import CACHE_DIR

PITCHES_DIR = CACHE_DIR / "savant" / "pitches"
OUT = CACHE_DIR / "derived" / "fielding_advance.parquet"
OUTS = {"field_out", "force_out", "grounded_into_double_play", "double_play", "sac_fly",
        "fielders_choice_out", "fielders_choice", "sac_fly_double_play", "triple_play"}
NOT_OUTS = {"single", "double", "triple", "field_error"}
COLS = ["game_pk", "game_date", "inning_topbot", "home_team", "away_team", "batter", "events",
        "des", "stand", "hit_location", "hc_x", "hc_y", "launch_speed", "launch_angle",
        "if_fielding_alignment", "of_fielding_alignment", "type", "on_1b", "on_2b", "on_3b",
        "outs_when_up", "delta_run_exp", *[f"fielder_{k}" for k in range(2, 10)]]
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
HIT_CLS = {"single": 10, "double": 11, "triple": 12, "field_error": 13}
d["cls"] = np.where(d["out"] == 1, d["hit_location"].fillna(0).astype(int),
                    d["events"].map(HIT_CLS).fillna(0).astype(int))
x, y = d["hc_x"] - 125.42, 198.27 - d["hc_y"]
d["spray"] = np.degrees(np.arctan2(x, y))
d["lefty"] = (d["stand"] == "L").astype(int)
for c in ("on_1b", "on_2b", "on_3b"):
    d["r" + c[3]] = d[c].notna().astype(int)
d["outs"] = d["outs_when_up"].astype(float)
for c in ("if_fielding_alignment", "of_fielding_alignment", "venue_id"):
    d[c + "_code"] = d[c].astype("category").cat.codes      # -1 for missing
FEATS = ["launch_speed", "launch_angle", "spray", "lefty", "if_fielding_alignment_code",
         "of_fielding_alignment_code", "season", "sprint_speed", "r1", "r2", "r3", "outs",
         "venue_id_code", "cls"]
CATEGORICAL = {"if_fielding_alignment_code", "of_fielding_alignment_code", "venue_id_code", "cls"}
d = d.dropna(subset=["delta_run_exp"])
X = d[FEATS].astype(float).to_numpy()
cat = [f in CATEGORICAL for f in FEATS]
for c, is_cat in enumerate(cat):
    if is_cat:
        X[X[:, c] < 0, c] = np.nan
y = d["delta_run_exp"].to_numpy()
pred = np.zeros(len(d))
for tr, te in KFold(3, shuffle=True, random_state=0).split(d):
    m = HGBR(max_iter=500, min_samples_leaf=200, learning_rate=0.05, early_stopping=True,
             categorical_features=cat, random_state=0).fit(X[tr], y[tr])
    pred[te] = m.predict(X[te])
    print(f"  fold done ({m.n_iter_} iterations)", flush=True)
resid = y - pred
r2 = 1 - resid.var() / y.var()
print(f"R^2 {r2:.3f}; residual sd {resid.std():.3f} runs; by outcome class:", flush=True)
print(pd.DataFrame({"cls": d["cls"], "r": resid}).groupby("cls")["r"].agg(
    ["mean", "std", "count"]).round(3).to_string(), flush=True)

pos = d["hit_location"]
keep = pos.between(3, 9).to_numpy()
fielder = np.full(len(d), np.nan)
for j in range(3, 10):
    sel = (pos == j).to_numpy()
    fielder[sel] = d.loc[sel, f"fielder_{j}"].to_numpy()
out = pd.DataFrame({"ball": d.index, "season": d["season"],
                    "home": (d["inning_topbot"] == "Top").to_numpy(), "mlbam_id": fielder,
                    "pos": pos, "adv_runs": -resid})[keep].dropna(subset=["mlbam_id"])
out["mlbam_id"] = out["mlbam_id"].astype("int64")
out["pos"] = out["pos"].astype(int)
OUT.parent.mkdir(parents=True, exist_ok=True)
out.to_parquet(OUT)
print(f"{len(out):,} fielded balls written to {OUT}", flush=True)
