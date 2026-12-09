"""Play-level fielding, v3: run values. Same inputs and folds as plays_v2.py, but "no out" is split
into single, double, triple and reached on error, so each ball has an expected run value.

Classes: out started by position 1-9, then 10 single, 11 double, 12 triple, 13 error. Each class
is worth its season mean Statcast delta_run_exp on these balls (rv). Two cross-fitted
classifiers on the same folds:
  q_nopark: exit velocity, launch angle, spray, batter side, alignment, season, plus the batter's
            sprint speed that season, runners on first/second/third and outs
  q_park:   the same plus the ballpark (venue from the schedule, per game)
ev = sum over classes of P(class) * rv(class), the ball's expected run value (per model).
Team runs saved on a ball = ev - rv(actual). Credit (scoreboard.py, load_v3): on an out the
fielder who started it gets all of it and teammates 0; on a hit each fielder gets his share of
the expected out, q[j] / P(out), of it. Every fielder averages zero.

    uv run python scripts/fielding_play_model/plays_v3.py

Writes data/cache/derived/fielding_plays_v3.parquet, one row per fielder and ball he had a
plausible share of (q_park[j] / P(out) > 0.02) or started the out: ball (row id), game_date,
season, game_pk, home (his team is at home), team_id (fielding team), venue_id, mlbam_id, pos,
made, out, event (out/single/double/triple/error), q_park, q_nopark, pout_park, pout_nopark,
ev_park, ev_nopark, rv (run value of what happened), opp.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.model_selection import KFold

from bucco.config import CACHE_DIR

PITCHES_DIR = CACHE_DIR / "savant" / "pitches"
MAX_ITER = 500
OUT = CACHE_DIR / "derived" / "fielding_plays_v3.parquet"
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
d["event"] = np.where(d["out"] == 1, "out", d["events"].replace({"field_error": "error"}))
d["rv_cls"] = np.where(d["out"] == 1, 0, d["cls"])         # all outs share one run value
rv = d.groupby(["season", "rv_cls"])["delta_run_exp"].mean()
print(rv.unstack().round(3).to_string(), flush=True)
d["rv"] = rv.reindex(pd.MultiIndex.from_arrays([d["season"], d["rv_cls"]])).to_numpy()
NC = 14
x, y = d["hc_x"] - 125.42, 198.27 - d["hc_y"]
d["spray"] = np.degrees(np.arctan2(x, y))
d["lefty"] = (d["stand"] == "L").astype(int)
for c in ("on_1b", "on_2b", "on_3b"):
    d["r" + c[3]] = d[c].notna().astype(int)
d["outs"] = d["outs_when_up"].astype(float)
for c in ("if_fielding_alignment", "of_fielding_alignment", "venue_id"):
    d[c + "_code"] = d[c].astype("category").cat.codes      # -1 for missing
BASE = ["launch_speed", "launch_angle", "spray", "lefty", "if_fielding_alignment_code",
        "of_fielding_alignment_code", "season", "sprint_speed", "r1", "r2", "r3", "outs"]
SPECS = {"q_nopark": BASE, "q_park": [*BASE, "venue_id_code"]}
CATEGORICAL = {"if_fielding_alignment_code", "of_fielding_alignment_code", "venue_id_code"}

kf = KFold(3, shuffle=True, random_state=0)
q = {}
for name, feats in SPECS.items():
    q[name] = np.zeros((len(d), NC))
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
rv_by_season = rv.unstack()                                  # season x rv_cls (0, 10..13)
ev = {}
for name in SPECS:
    rvm = np.zeros((len(d), NC))
    for c in range(NC):
        rvm[:, c] = d["season"].map(rv_by_season[0 if c < 10 else c]).to_numpy()
    ev[name] = (q[name] * rvm).sum(axis=1)
pout = q["q_park"][:, 1:10].sum(axis=1)
rows = []
for j in range(3, 10):
    rows.append(pd.DataFrame({
        "ball": d.index, "game_date": d["game_date"], "season": d["season"],
        "game_pk": d["game_pk"], "home": home, "team_id": team_id, "venue_id": d["venue_id"],
        "mlbam_id": d[f"fielder_{j}"], "pos": j, "made": (d["cls"] == j).astype(float),
        "out": d["out"], "q_park": q["q_park"][:, j], "q_nopark": q["q_nopark"][:, j],
        "pout_park": pout, "pout_nopark": q["q_nopark"][:, 1:10].sum(axis=1), "event": d["event"],
        "ev_park": ev["q_park"], "ev_nopark": ev["q_nopark"], "rv": d["rv"],
        "opp": q["q_park"][:, j] / np.clip(pout, 1e-6, 1)}))
plays = pd.concat(rows, ignore_index=True)
plays = plays[(plays["opp"] > 0.02) | (plays["made"] == 1)].dropna(subset=["mlbam_id"])
plays["mlbam_id"] = plays["mlbam_id"].astype("int64")
OUT.parent.mkdir(parents=True, exist_ok=True)
plays.to_parquet(OUT)
print(f"{len(plays):,} fielder-plays written to {OUT}", flush=True)
