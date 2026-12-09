"""Joint (ridge) estimate of fielders' skill, in place of summing per-ball leftovers.

    uv run python scripts/fielding_play_model/joint.py [lambda ...]

The outs credit splits each ball's surprise y = out - P(out) (model with the ballpark and
distance, plays_v4.py) among its fielders by rule: all to whoever started an out, by expected
share q[j] on a hit. Here every fielder's skill is fitted at once: y_b = sum_j w_bj theta_j + e,
w_bj = his share of the expected out on the ball (opp), theta_j a player's per-chance effect
for the season (pooled over positions), ridge penalty lambda (in chances: a player with n
chances is shrunk about n / (n + lambda)). Fitted separately on each season's odd and even
games, so the halves are independent for reliability.py. His credit at a position = theta x his
chances there. Writes, per lambda (default 400):
  fielding_plays_v4j<lambda>.parquet   the joint outs credit, one row per player-season-position-
                                       half (adj in outs, opp his chances, made/out/q 0)
  fielding_plays_v4j<lambda>rd.parquet the same plus v4rd's receiving and double-play rows
"""
import sys

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import lsqr

from bucco.config import CACHE_DIR

DERIVED = CACHE_DIR / "derived"
LAMBDAS = [float(x) for x in sys.argv[1:]] or [400.0]
p = pd.read_parquet(DERIVED / "fielding_plays_v4.parquet",
                    columns=["ball", "season", "game_pk", "mlbam_id", "pos", "out",
                             "pout_park", "opp"])
p["half"] = p["game_pk"] % 2
adj_rows = pd.read_parquet(DERIVED / "fielding_plays_v4rd.parquet")
adj_rows = adj_rows[adj_rows["adj"].fillna(0) != 0]

for lam in LAMBDAS:
    out = []
    for (season, half), x in p.groupby(["season", "half"]):
        balls, bi = np.unique(x["ball"].to_numpy(), return_inverse=True)
        players, pj = np.unique(x["mlbam_id"].to_numpy(), return_inverse=True)
        A = csr_matrix((x["opp"].to_numpy(), (bi, pj)), shape=(len(balls), len(players)))
        yb = x.groupby("ball")[["out", "pout_park"]].first().reindex(balls)
        y = (yb["out"] - yb["pout_park"]).to_numpy()
        theta = lsqr(A, y, damp=np.sqrt(lam), atol=1e-10, btol=1e-10, iter_lim=5000)[0]
        g = x.groupby(["mlbam_id", "pos"], as_index=False).agg(
            opp=("opp", "sum"), game_pk=("game_pk", "first"))
        g["adj"] = g["mlbam_id"].map(dict(zip(players, theta, strict=True))) * g["opp"]
        out.append(g.assign(season=season))
    j = pd.concat(out, ignore_index=True).assign(made=0.0, out=0, q_park=0.0, pout_park=0.0)
    tag = f"v4j{int(lam)}"
    j.to_parquet(DERIVED / f"fielding_plays_{tag}.parquet")
    pd.concat([j, adj_rows], ignore_index=True).to_parquet(
        DERIVED / f"fielding_plays_{tag}rd.parquet")
    print(f"lambda {lam:.0f}: {len(j):,} rows; credit sd per player-season "
          f"{0.8 * j.groupby(['season', 'mlbam_id'])['adj'].sum().std():.2f} runs; "
          f"written {tag} and {tag}rd", flush=True)
