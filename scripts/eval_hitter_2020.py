"""Hitter skills: how informative 2020's events are (docs/R&D/statcast_rates.md, 2026-12-06).

2020 reliability per skill and the skill check with 2020's events discounted.

Reliability: for a season m sandwiched between a and b (players with MIN_EVENTS-ish in all
three), D = x_m - (x_a + x_b)/2 on season-centered means. E[D^2] = noise_m + noise_ab/4 + drift.
Normal sandwiches (middles 2016-18, 2022-25) give drift = mean(D^2 - r/n_m - (r/n_a + r/n_b)/4).
For 2020: excess = mean(D^2 - (r/n_a + r/n_b)/4 - drift) is its actual noise; the discount
d = mean(r/n_m) / excess (each 2020 event worth d events). Bootstrap over players.

Then the skill check: next-season skill error (2021-23 targets) with 2020's events weighted
full, by the derived discount, by the pooled one, or dropped, at 1x and 2x half-lives.

    uv run python scripts/eval_hitter_2020.py
"""

import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR
from bucco.models.ml import hitter_skills as hs

CACHE = CACHE_DIR / "derived" / "hitter_skill_games.parquet"
g = pd.read_parquet(CACHE) if CACHE.exists() else hs.games()
if not CACHE.exists():
    g.to_parquet(CACHE)
seasons = g.groupby(["season", "mlbam_id"]).sum(numeric_only=True).reset_index()
rng = np.random.default_rng(0)
MIN_N = {"normal": hs.MIN_EVENTS, 2020: 20}

def centered_means(k):
    s = seasons[["season", "mlbam_id", f"n_{k}", f"s_{k}", f"q_{k}"]].copy()
    s = s[s[f"n_{k}"] > 0]
    lg = s.groupby("season")[f"s_{k}"].sum() / s.groupby("season")[f"n_{k}"].sum()
    s["m"] = s[f"s_{k}"] / s[f"n_{k}"] - s["season"].map(lg)
    return s.rename(columns={f"n_{k}": "n"})

def sandwich(s, mid, r):
    a, m, b = (s[s["season"] == y].set_index("mlbam_id") for y in (mid - 1, mid, mid + 1))
    j = m[["m", "n"]].join(a[["m", "n"]].add_suffix("_a"), how="inner").join(
        b[["m", "n"]].add_suffix("_b"), how="inner")
    lo = MIN_N[2020] if mid == 2020 else MIN_N["normal"]
    j = j[(j["n"] >= lo) & (j["n_a"] >= hs.MIN_EVENTS) & (j["n_b"] >= hs.MIN_EVENTS)]
    D2 = (j["m"] - (j["m_a"] + j["m_b"]) / 2) ** 2
    return pd.DataFrame({"D2": D2, "nm": r / j["n"], "nab": (r / j["n_a"] + r / j["n_b"]) / 4})

rows = []
for k in hs.SKILLS:
    s = centered_means(k)
    if not (s["season"] == 2020).any():
        continue
    d_ = s[(s["season"] != 2020)]
    r = float(((d_[f"q_{k}"] - d_[f"s_{k}"] ** 2 / d_["n"])[d_["n"] >= 2]).sum()
              / (d_["n"][d_["n"] >= 2] - 1).sum())
    normal = pd.concat([sandwich(s, y, r) for y in (2016, 2017, 2018, 2022, 2023, 2024, 2025)])
    c20 = sandwich(s, 2020, r)
    est = []
    for _ in range(300):
        nb = normal.sample(len(normal), replace=True, random_state=rng.integers(1e9))
        cb = c20.sample(len(c20), replace=True, random_state=rng.integers(1e9))
        drift = (nb["D2"] - nb["nm"] - nb["nab"]).mean()
        exc = (cb["D2"] - cb["nab"]).mean() - drift
        est.append(cb["nm"].mean() / exc if exc > 0 else np.inf)
    drift = (normal["D2"] - normal["nm"] - normal["nab"]).mean()
    exc = (c20["D2"] - c20["nab"]).mean() - drift
    lo, hi = np.percentile(np.clip(est, 0, 10), [10, 90])
    rows.append({"skill": k, "players": len(c20), "noise share of D2": c20["nm"].mean() / c20["D2"].mean(),
                 "discount": c20["nm"].mean() / exc if exc > 0 else np.inf, "p10": lo, "p90": hi})
rel = pd.DataFrame(rows).set_index("skill")
pd.set_option("display.width", 200)
print("2020 discount per skill (1 = a 2020 event is as informative as a normal one):")
print(rel.round(2).to_string())
pooled = np.average(rel["discount"].clip(0, 3), weights=rel["players"])
print(f"pooled (player-weighted, clipped at 3): {pooled:.2f}")
rel.to_pickle(CACHE.with_name("rel2020.pkl"))

# skill check: predict target-season skills with 2020 events weighted by d
def est(t, scale, d):
    h = g[g["season"] < t].copy()
    out = {}
    for k in hs.SKILLS:
        p = hs.parameters(seasons, k, t)
        if p is None:
            continue
        lg = seasons.groupby("season")[f"s_{k}"].sum() / seasons.groupby("season")[f"n_{k}"].sum()
        c = h[f"s_{k}"] - h[f"n_{k}"] * h["season"].map(lg).fillna(0.0)
        dk = d[k] if isinstance(d, dict) else d
        f = np.where(h["season"] == 2020, dk, 1.0)
        n, c = h[f"n_{k}"] * f, c * f
        after = n.groupby(h["mlbam_id"]).transform("sum") - n.groupby(h["mlbam_id"]).cumsum()
        w = 0.5 ** (after / (scale * p["half_life"]))
        num = (w * c).groupby(h["mlbam_id"]).sum()
        neff = (w * n).groupby(h["mlbam_id"]).sum()
        out[k] = (num / (neff + p["shrink"])).where(neff > 0)
    return pd.DataFrame(out)

derived = rel["discount"].clip(0, 1.5).to_dict()
variants = {"full (d=1)": 1.0, "derived d": derived, f"pooled d={pooled:.2f}": min(pooled, 1.0),
            "dropped (d=0)": 0.0}
res = []
for t in (2021, 2022, 2023):
    for scale in (1.0, 2.0):
        for name, d in variants.items():
            e = est(t, scale, d)
            for k in e.columns:
                s = centered_means(k)
                tg = s[(s["season"] == t) & (s["n"] >= hs.MIN_EVENTS)].set_index("mlbam_id")
                j = tg.join(e[k].rename("e"), how="inner").dropna(subset=["e"])
                if len(j) < 30:
                    continue
                mse = np.average((j["m"] - j["e"]) ** 2, weights=j["n"])
                res.append({"target": t, "scale": scale, "variant": name, "skill": k, "mse": mse})
    print("done", t, flush=True)
res = pd.DataFrame(res)
res.to_pickle(CACHE.with_name("check2020.pkl"))
base = res[res["variant"] == "full (d=1)"].set_index(["target", "scale", "skill"])["mse"]
res["rel"] = res["mse"] / res.set_index(["target", "scale", "skill"]).index.map(base) - 1
print("\nmean change in next-season skill MSE vs 2020 at full weight (over skills):")
print(res.pivot_table(index=["target", "scale"], columns="variant", values="rel", aggfunc="mean")
      .map("{:+.2%}".format).to_string())
print("\nskills better than full weight:")
print(res.assign(b=res["rel"] < 0).pivot_table(index=["target", "scale"], columns="variant",
      values="b", aggfunc="sum").to_string())
