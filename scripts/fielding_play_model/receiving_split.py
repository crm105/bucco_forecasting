"""Split credit on infield throws between thrower and first baseman (fielding_play_model.md).

    uv run python scripts/fielding_play_model/receiving_split.py

Throws as receiving.py: ground balls (no bunts) fielded by the second baseman, third baseman or
shortstop that became a ground out or double play, or reached on a throwing or missed-catch
error; expected error rate by season, fielding position and exit-velocity band. On each throw
e = expected - actual error (in outs). The play measure already gives all of e to the
fielders who handled the ball; this moves a share alpha of it from the thrower to the first
baseman on the field, so team totals are unchanged.

alpha = receiver true variance / (receiver + thrower true variance), each the split-half
covariance (odd vs even games) of player-season e per throw, in its role.

Writes data/cache/derived/fielding_plays_v4r.parquet: fielding_plays_v4.parquet plus one
adjustment row per player-season-role (opp, made, out, q_park, pout_park 0; adj in outs; game
halves kept apart via a representative game_pk of that parity), so the reliability and
projection scripts read it like any plays file with credit + adj.
"""
import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR

DERIVED = CACHE_DIR / "derived"
rows = []
for s in range(2016, 2027):
    d = pd.read_parquet(CACHE_DIR / "savant" / "pitches" / f"season={s}.parquet",
                        columns=["type", "events", "des", "bb_type", "hit_location",
                                 "launch_speed", "game_pk", "fielder_3", "fielder_4",
                                 "fielder_5", "fielder_6"])
    d = d[(d["type"] == "X") & (d["bb_type"] == "ground_ball")
          & d["hit_location"].isin([4, 5, 6])
          & ~d["des"].str.contains("bunt", case=False, na=False)]
    err = (d["events"] == "field_error") & d["des"].str.contains(
        "throwing error|missed catch error", case=False, na=False)
    ok = d["events"].isin(["field_out", "grounded_into_double_play", "double_play"])
    d = d[err | ok].assign(err=err[err | ok].astype(float), season=s)
    rows.append(d)
t = pd.concat(rows).dropna(subset=["fielder_3"])
t["ev"] = pd.cut(t["launch_speed"], [0, 80, 95, 105, 200]).astype(str)
t["e"] = t.groupby(["season", "hit_location", "ev"])["err"].transform("mean") - t["err"]
t["thrower"] = np.select([t["hit_location"] == k for k in (4, 5, 6)],
                         [t[f"fielder_{k}"] for k in (4, 5, 6)])
t["receiver"] = t["fielder_3"]
t["half"] = t["game_pk"] % 2
print(f"throws {len(t):,}")


def true_var(role, min_half=100):
    h = t.groupby(["season", role, "half"]).agg(e=("e", "sum"), n=("e", "size")).unstack("half")
    h.columns = ["e0", "e1", "n0", "n1"]
    h = h[(h["n0"] >= min_half) & (h["n1"] >= min_half)]
    a, b = h["e0"] / h["n0"], h["e1"] / h["n1"]
    return float(np.cov(a, b)[0, 1]), a.corr(b), len(h)


vr, rr, nr = true_var("receiver")
vt, rt, nt = true_var("thrower")
alpha = vr / (vr + vt)
print(f"receiver: split-half r {rr:.3f} (n {nr}), true variance {vr:.2e}")
print(f"thrower:  split-half r {rt:.3f} (n {nt}), true variance {vt:.2e}")
print(f"alpha (first baseman's share of each throw's error-vs-expected) {alpha:.3f}")

adj = []
for role, pos_of, sign in (("receiver", None, 1.0), ("thrower", "hit_location", -1.0)):
    g = t.assign(mlbam_id=t[role], pos=3 if pos_of is None else t[pos_of]) \
        .groupby(["season", "mlbam_id", "pos", "half"], as_index=False).agg(
            adj=("e", "sum"), game_pk=("game_pk", "first"))
    g["adj"] = sign * alpha * g["adj"]
    adj.append(g)
adj = pd.concat(adj, ignore_index=True)
adj["mlbam_id"] = adj["mlbam_id"].astype("int64")
adj["pos"] = adj["pos"].astype(int)
print(f"adjustment rows {len(adj):,}; total adj {adj['adj'].sum():.3f} outs (zero-sum by "
      "construction)")

p = pd.read_parquet(DERIVED / "fielding_plays_v4.parquet")
p["adj"] = 0.0
add = adj.drop(columns="half").assign(made=0.0, out=0, q_park=0.0, pout_park=0.0, opp=0.0)
out = pd.concat([p, add], ignore_index=True)
out.to_parquet(DERIVED / "fielding_plays_v4r.parquet")
print(f"written {DERIVED / 'fielding_plays_v4r.parquet'}")
