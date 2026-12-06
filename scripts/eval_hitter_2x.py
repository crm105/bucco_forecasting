"""Hitter half-life skills at 2x half-lives, with 2020's events at full weight or discounted
(docs/R&D/statcast_rates.md, "To circle back").

Production (bucco fit-ml) is Replace at 1x with 2020 at full weight, trained on everyone who
played with early stopping off; its saved offense predictions are the comparison. Each variant
recomputes the 25 skill estimates and refits the offense model the same way. Targets before
FIRST_TARGET (2016) have no skill estimates, so their fits equal production's and are reused.

Discount: each 2020 event counts as D2020[skill] events, in the estimate and in aging older
events (2020's rows scaled before `estimates`; the league centering and the parameters, which
leave 2020 out, do not change). The values are scripts/eval_hitter_2020.py's derived discounts,
capped at 1 (a 2020 event never counts more than a normal one). They are estimated from every
season, 2021-25 included, so targets 2021-25 see a little of their own data through them: one
number per skill, from where 2020 sits between 2019 and 2021.

    uv run python scripts/eval_hitter_2x.py [2x 2x_discount ...]
"""

from __future__ import annotations

import logging
import pickle
import sys

import pandas as pd

from bucco.config import CACHE_DIR
from bucco.models.ml import core
from bucco.models.ml import hitter_skills as hs
from bucco.models.ml import hitters as mlh

OUT = CACHE_DIR / "derived" / "hitter_2x.pkl"
GAMES = CACHE_DIR / "derived" / "hitter_skill_games.parquet"
D2020 = {"chase": 0.75, "zone_swing": 0.98, "heart_swing": 0.94, "waste_take": 0.94,
         "whiff": 0.86, "z_contact": 0.79, "whiff_fb": 0.81, "whiff_brk": 0.86, "whiff_off": 0.91,
         "dre": 1.0, "ev": 0.77, "hard": 0.88, "ev_tail": 1.0, "la": 0.93, "sweet": 0.84,
         "barrel": 0.92, "pull_air": 1.0, "xwoba": 0.88, "xw_hot": 1.0, "k": 0.79, "bb": 0.76}
VARIANTS = {"1x_discount": (1.0, True), "2x": (2.0, False), "2x_discount": (2.0, True)}


def skills(g: pd.DataFrame, targets, scale: float, discount: bool) -> pd.DataFrame:
    if discount:
        g = g.copy()
        is20 = g["season"] == 2020
        for k, d in D2020.items():
            for c in (f"n_{k}", f"s_{k}", f"q_{k}"):
                g.loc[is20, c] = g.loc[is20, c] * d
    return hs.estimates(g, targets, scale=scale)[0]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    names = sys.argv[1:] or ["2x", "2x_discount"]
    g = pd.read_parquet(GAMES) if GAMES.exists() else hs.games()
    rate, _ = mlh.frames()
    upcoming = int(rate["season"].max())
    targets = [t for t in range(mlh.FIRST_TRAIN, upcoming + 1) if t not in core.SHORTENED]
    fit_targets = [t for t in targets if t >= hs.FIRST_TARGET]
    prod = pd.read_parquet(mlh.PREDICTIONS_OWN.with_name(
        mlh.PREDICTIONS_OWN.stem + "_offense_all.parquet"))
    prod = prod.rename(columns={"ml_off600": "pred"})[["season", "mlbam_id", "pred"]]
    saved = pickle.load(open(OUT, "rb")) if OUT.exists() else {}  # noqa: SIM115
    preds = {"1x (production)": prod}
    for name in names:
        if name not in saved:
            scale, discount = VARIANTS[name]
            est = skills(g, fit_targets, scale, discount)
            r = rate.drop(columns=hs.FEATURES).merge(est, on=["season", "mlbam_id"], how="left")
            train = r[(r["season"] >= mlh.FIRST_RATE_TRAIN) & (r["vol"] > 0) & r["y"].notna()]
            print(f"Fitting {name}", flush=True)
            new = core.walk_forward(train, r, mlh.features("offense"), fit_targets,
                                    centered=True, early_stopping=False)
            saved[name] = pd.concat([prod[prod["season"] < hs.FIRST_TARGET], new],
                                    ignore_index=True)
            with open(OUT, "wb") as fh:
                pickle.dump(saved, fh)
        preds[name] = saved[name]
    played = rate[rate["y"].notna() & (rate["vol"] > 0) & (rate["season"] >= mlh.FIRST_PREDICTED)
                  & (rate["season"] < upcoming) & ~rate["season"].isin(core.SHORTENED)]
    rows, seasons = {}, {}
    for name, p in preds.items():
        x = played.merge(p, on=["season", "mlbam_id"])
        def rm(m, x=x):
            return core.rmse(x.loc[m, "pred"], x[m], centered=True)
        rows[name] = {"2012-26": rm(x["season"] > 0), "2016-26": rm(x["season"] >= 2016),
                      "2022-26": rm(x["season"] >= 2022),
                      f"cut {mlh.MIN_RATE_PA}+": rm(x["vol"] >= mlh.MIN_RATE_PA)}
        seasons[name] = {s: rm(x["season"] == s) for s in sorted(x["season"].unique())
                         if s >= 2016}
    t = pd.DataFrame(rows).T
    print("\nOffense, centered RMSE per 600 PA, everyone who played (weighted by PA):")
    print(t.round(3).to_string())
    print((t / t.iloc[0] - 1).iloc[1:].map("{:+.2%}".format).to_string())
    s = pd.DataFrame(seasons)
    print("\nBy season, change against production:")
    print(s.iloc[:, 1:].sub(s.iloc[:, 0], axis=0).round(3).to_string())


if __name__ == "__main__":
    main()
