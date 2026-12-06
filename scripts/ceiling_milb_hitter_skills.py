"""Ceiling check for phase 2 of the hitter skills (docs/R&D/statcast_rates.md): do a hitter's
minor-league Statcast skills explain the production offense model's error the next season?

Savant's minor-league pitches (savant_minor_pitches: Triple-A in full from 2023, about a third of
2022; Florida State League Single-A from 2021; no bat tracking) give the same per-pitch skills as
the MLB estimates (hitter_skills.SKILLS, the bat-tracking ones missing). Per hitter, season and
level: each skill's mean, centered on its level and season, shrunk toward 0 by the MLB shrink
(hitter_skills.parameters, r / s2 events).

The production offense model already has each hitter's minor-league lines translated to MLB
(strikeout, walk, home-run rates, ISO, BABIP, offense per 600). Target: its walk-forward residual
(actual minus predicted, both centered by season on everyone who played, weighted by PA),
target seasons 2022-26. Each input set is fitted by PA-weighted ridge regression on the other
target seasons and scored on the held-out one.

    uv run python scripts/ceiling_milb_hitter_skills.py
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR
from bucco.extract.savant_minor_pitches import MINOR_PITCHES_DIR
from bucco.models.ml import core
from bucco.models.ml import hitter_skills as hs
from bucco.models.ml import hitters as mlh

LEVEL_DIR = CACHE_DIR / "derived" / "milb_by_level"
OUT = CACHE_DIR / "derived" / "milb_hitter_skill_seasons.parquet"
TARGETS = [2022, 2023, 2024, 2025, 2026]
SETS = {
    "xwOBA": ["xwoba"],
    "discipline (k, bb, chase, whiff)": ["k", "bb", "chase", "whiff"],
    "contact quality (ev, hard, barrel, xwOBA)": ["ev", "hard", "barrel", "xwoba"],
    "all": ["chase", "zone_swing", "whiff", "z_contact", "dre", "ev", "hard", "ev_tail", "la",
            "sweet", "barrel", "pull_air", "xwoba", "k", "bb"],
}
ALPHA = 50.0


def seasons() -> pd.DataFrame:
    """season, mlbam_id, level, n_<skill>, s_<skill> per hitter, season and level."""
    if OUT.exists():
        return pd.read_parquet(OUT)
    out = []
    for level in ("AAA", "A"):
        d = LEVEL_DIR / level
        d.mkdir(parents=True, exist_ok=True)
        duckdb.sql(f"copy (select * from '{MINOR_PITCHES_DIR}/*.parquet' where level = '{level}')"
                   f" to '{d}/all.parquet' (format parquet)")
        g = hs.games(d)
        out.append(g.groupby(["season", "mlbam_id"]).sum(numeric_only=True).reset_index()
                   .assign(level=level))
    s = pd.concat(out, ignore_index=True)
    s.to_parquet(OUT)
    return s


def features(s: pd.DataFrame) -> pd.DataFrame:
    """season (the target, one after the minor-league season), mlbam_id, <level>_<skill>
    (centered, shrunk) and <level>_n (plate appearances)."""
    games = CACHE_DIR / "derived" / "hitter_skill_games.parquet"
    mlb = (pd.read_parquet(games) if games.exists() else hs.games()).groupby(["season", "mlbam_id"]).sum(numeric_only=True).reset_index()
    shrink = {k: (p or {}).get("shrink", np.nan)
              for k in hs.SKILLS for p in [hs.parameters(mlb, k, 2022)]}
    cols = {}
    for k in SETS["all"]:
        n, v = s[f"n_{k}"], s[f"s_{k}"]
        lg = v.groupby([s["level"], s["season"]]).transform("sum") \
            / n.groupby([s["level"], s["season"]]).transform("sum")
        cols[k] = ((v - n * lg) / (n + shrink[k])).where(n > 0, 0.0)
    f = pd.concat([s[["season", "mlbam_id", "level"]], pd.DataFrame(cols),
                   s["n_k"].rename("n")], axis=1)
    f = f.pivot_table(index=["season", "mlbam_id"], columns="level",
                      values=[*SETS["all"], "n"]).fillna(0.0)
    f.columns = [f"{lv}_{c}" for c, lv in f.columns]
    f = f.reset_index()
    f["season"] += 1
    return f


def ridge(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    xs = np.c_[np.ones(len(x)), x] * np.sqrt(w)[:, None]
    pen = np.eye(xs.shape[1]) * ALPHA
    pen[0, 0] = 0.0
    return np.linalg.solve(xs.T @ xs + pen, xs.T @ (y * np.sqrt(w)))


def main() -> None:
    s = seasons()
    print(s.groupby(["season", "level"])["n_k"].agg(["size", "sum"]).to_string())
    f = features(s)
    rate, _ = mlh.frames()
    prod = pd.read_parquet(mlh.PREDICTIONS_OWN.with_name(
        mlh.PREDICTIONS_OWN.stem + "_offense_all.parquet"))
    prod = prod.rename(columns={"ml_off600": "pred"})[["season", "mlbam_id", "pred"]]
    x = rate[rate["y"].notna() & (rate["vol"] > 0) & rate["season"].isin(TARGETS)][
        ["season", "mlbam_id", "y", "vol", "y1_mlb_pa"]].merge(prod, on=["season", "mlbam_id"])
    for c in ("y", "pred"):
        x[c] = x[c] - (x[c] * x["vol"]).groupby(x["season"]).transform("sum") \
            / x["vol"].groupby(x["season"]).transform("sum")
    x["res"] = x["y"] - x["pred"]
    x = x.merge(f, on=["season", "mlbam_id"], how="left").fillna(0.0)
    milb_pa = x.get("AAA_n", 0) + x.get("A_n", 0)
    groups = {"minor-league Statcast 50+ PA the season before": milb_pa >= 50,
              "... and under 100 MLB PA the season before": (milb_pa >= 50)
              & (x["y1_mlb_pa"].fillna(0) < 100),
              "everyone who played": milb_pa >= 0}
    for name, m in groups.items():
        print(f"{name}: {int(m.sum())} hitter-seasons, {x.loc[m, 'vol'].sum():.0f} PA")
    g = x[milb_pa >= 50]
    print("\nPA-weighted correlation with the residual (minor-league Statcast 50+ PA):")
    for lv in ("AAA", "A"):
        sub = g[g[f"{lv}_n"] >= 50]
        corr = {}
        for k in SETS["all"]:
            c = np.cov(sub[f"{lv}_{k}"], sub["res"], aweights=sub["vol"])
            corr[k] = c[0, 1] / np.sqrt(c[0, 0] * c[1, 1])
        print(f"  {lv} ({len(sub)}):", {k: round(v, 3) for k, v in corr.items()})
    rows = {}
    base = {n: core.rmse(np.zeros(m.sum()), x[m].assign(y=x.loc[m, "res"]), centered=False)
            for n, m in groups.items()}
    rows["none: production RMSE"] = base
    for set_name, ks in SETS.items():
        cols = [f"{lv}_{k}" for lv in ("AAA", "A") for k in ks]
        pred = pd.Series(0.0, x.index)
        for t in TARGETS:
            tr, te = x["season"] != t, x["season"] == t
            b = ridge(x.loc[tr, cols].to_numpy(), x.loc[tr, "res"].to_numpy(),
                      x.loc[tr, "vol"].to_numpy())
            pred[te] = np.c_[np.ones(te.sum()), x.loc[te, cols]] @ b
        rows[set_name] = {n: core.rmse(pred[m], x[m].assign(y=x.loc[m, "res"]), centered=False)
                          / base[n] - 1 for n, m in groups.items()}
    t = pd.DataFrame(rows).T
    print("\nOffense residual, held-out season (runs per 600 PA; change against none):")
    print(t.iloc[:1].round(3).to_string())
    print(t.iloc[1:].map("{:+.2%}".format).to_string())


if __name__ == "__main__":
    main()
