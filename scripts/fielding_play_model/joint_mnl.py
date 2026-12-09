"""Joint estimate of fielders' skill that keeps who made the play (fielding_play_model.md).

    uv run python scripts/fielding_play_model/joint_mnl.py [tau ...]

For each ball the ball model (plays_v4.py, ballpark and distance) gives q_c, the chance that the
fielder at position c starts an out, for the fielders on the ball (positions 3-9 with a
plausible share, or who made the out); everything else (no out, pitcher, catcher) is one rest
class, r = 1 - sum q_c. Each fielder's skill theta (log-odds, per season, pooled over
positions) shifts his class: P(c) = q_c e^theta / (r + sum q_k e^theta_k). A good shortstop thus
takes chance from the third baseman beside him rather than counting against him. Fitted by
maximum likelihood with a normal prior theta ~ N(0, tau^2), on each season's odd and even
games separately (independent halves for reliability.py). Credit at a position = sum over his
balls of (q e^theta / (1 - q + q e^theta) - q): outs he adds over an average fielder there, with
average teammates. Writes fielding_plays_v4m<tau x 100>.parquet per tau (default 0.15), one
row per player-season-position-half (adj in outs, opp his chances).
"""
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from bucco.config import CACHE_DIR

DERIVED = CACHE_DIR / "derived"
TAUS = [float(x) for x in sys.argv[1:]] or [0.15]
p = pd.read_parquet(DERIVED / "fielding_plays_v4.parquet",
                    columns=["ball", "season", "game_pk", "mlbam_id", "pos", "made", "q_park",
                             "opp"])
p = p[p["q_park"] > 0].sort_values("ball").reset_index(drop=True)
p["half"] = p["game_pk"] % 2


def fit(x, tau):
    balls, bi = np.unique(x["ball"].to_numpy(), return_inverse=True)
    players, pj = np.unique(x["mlbam_id"].to_numpy(), return_inverse=True)
    q = x["q_park"].to_numpy()
    made = x["made"].to_numpy()
    nb = len(balls)
    rest = np.clip(1.0 - np.bincount(bi, weights=q, minlength=nb), 1e-6, None)
    rest_won = 1.0 - np.bincount(bi, weights=made, minlength=nb)   # 1 if no listed fielder
    lam = 1.0 / tau ** 2

    def f(theta):
        e = q * np.exp(theta[pj])
        s = rest + np.bincount(bi, weights=e, minlength=nb)
        ll = np.sum(made * (np.log(q) + theta[pj])) + np.sum(rest_won * np.log(rest)) \
            - np.sum(np.log(s))
        prob = e / s[bi]
        grad = np.bincount(pj, weights=made - prob, minlength=len(players))
        return -(ll - 0.5 * lam * theta @ theta), -(grad - lam * theta)

    res = minimize(f, np.zeros(len(players)), jac=True, method="L-BFGS-B",
                   options={"maxiter": 500})
    return dict(zip(players, res.x, strict=True)), res.success


for tau in TAUS:
    out = []
    for (season, half), x in p.groupby(["season", "half"]):
        th, ok = fit(x, tau)
        t = x["mlbam_id"].map(th).to_numpy()
        q = x["q_park"].to_numpy()
        gain = q * np.exp(t) / (1 - q + q * np.exp(t)) - q
        g = x.assign(adj=gain).groupby(["mlbam_id", "pos"], as_index=False).agg(
            adj=("adj", "sum"), opp=("opp", "sum"), game_pk=("game_pk", "first"))
        out.append(g.assign(season=season))
        if not ok:
            print(f"  {season} half {half}: optimizer did not converge", flush=True)
    j = pd.concat(out, ignore_index=True).assign(made=0.0, out=0, q_park=0.0, pout_park=0.0)
    tag = f"v4m{round(100 * tau)}"
    j.to_parquet(DERIVED / f"fielding_plays_{tag}.parquet")
    print(f"tau {tau}: credit sd per player-season "
          f"{0.8 * j.groupby(['season', 'mlbam_id'])['adj'].sum().std():.2f} runs; "
          f"written {tag}", flush=True)
