"""Train the rate models on everyone who played, weighted by playing time (docs/R&D/calibration.md).

The hitter offense and pitcher rate models are fitted on players with MIN_RATE_PA+ PA (100) or
MIN_RATE_IP+ innings (30) in the season being predicted. That cut is on the outcome: hitters
and pitchers who start badly lose their jobs and fall under it, so their bad seasons leave the
training rows and fringe players are projected as if they keep their jobs. Grouped by projected
PA before the season, hitters projected for 50-100 PA hit 4.5 runs per 600 worse than projected
(2012-26).

Variant: the same production inputs and grid, trained on every player with MLB playing time in
the target season (vol > 0), weighted by it as before (the PA or innings weight is the inverse
of the noise variance of a rate, so a 5 PA season gets 1/120 of a regular's weight). Compared
with the production fits (bucco fit-ml), on:
* the production score: centered RMSE over MIN_RATE_PA+ / MIN_RATE_IP+ (core.score);
* everyone who played, centered and weighted by playing time;
* mean error (actual minus projected, centered on everyone who played, weighted) by projected
  playing time before the season (the PA or innings model's projection, rostered players).

HistGradientBoosting turns on early stopping (a random 10% held out) when a fit has more than
10,000 rows. The production fits never reach that (at most 9,755 hitter and 9,551 pitcher rows),
so their saved predictions (bucco fit-ml) are the comparison; training on everyone would cross
it (13,700 and 15,473), so the variant is fitted with it off (`no_early_stopping`), the same
model the production fits get. Note: the patch does not reach the tuning grid's worker
processes, so seasons whose tuning fits cross 10,000 rows (hitters 2024+, pitchers 2023+) were
tuned with early stopping on; production (core.fit `early_stopping=False`) refits those cleanly.

    PYTHONPATH=scripts uv run python scripts/eval_train_all_pa.py [hitters|pitchers ...]
"""

from __future__ import annotations

import logging
import pickle
import sys

import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR
from bucco.models.ml import core
from bucco.models.ml import hitters as mlh
from bucco.models.ml import pitchers as mlp

OUT = CACHE_DIR / "derived" / "train_all_pa.pkl"
BINS = {"hitters": [-1, 50, 100, 200, 350, 500, 800], "pitchers": [-1, 20, 40, 70, 110, 160, 250]}


def no_early_stopping() -> None:
    """core.fit with HistGradientBoosting's early stopping off (see the docstring)."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    def fit(train, feats, params, target):
        weight = train["vol"] * core.DECAY ** (target - 1 - train["season"])
        cols = [c for c in feats if train[c].nunique(dropna=True) >= 2]
        model = HistGradientBoostingRegressor(learning_rate=core.LEARNING_RATE,
                                              l2_regularization=core.L2, random_state=0,
                                              early_stopping=False, **params)
        return core.Fitted(model.fit(train[cols], train["y"], sample_weight=weight), cols)
    core.fit = fit


def setup(kind: str):
    """(rate rows, features, first training season, minimum playing time, projected playing
    time: season, mlbam_id, pt)."""
    if kind == "hitters":
        rate, _ = mlh.frames()
        pt = pd.read_parquet(mlh.PREDICTIONS_OWN)[["season", "mlbam_id", "ml_pa"]]
        return (rate, mlh.features("offense"), mlh.FIRST_RATE_TRAIN, mlh.MIN_RATE_PA,
                pt.rename(columns={"ml_pa": "pt"}))
    rate, _ = mlp.frames(extra=mlp.extra_frame(mlp.PRODUCTION_EXTRA))
    pt = pd.read_parquet(mlp.PREDICTIONS_OWN)[["season", "mlbam_id", "ml_ip"]]
    return (rate, mlp.features("rate", extra=mlp.PRODUCTION_EXTRA), mlp.FIRST_TRAIN["rate"],
            mlp.MIN_RATE_IP, pt.rename(columns={"ml_ip": "pt"}))


def production(kind: str) -> pd.DataFrame:
    """The production fit's walk-forward rate predictions: season, mlbam_id, pred."""
    if kind == "hitters":
        p = pd.read_parquet(mlh.PREDICTIONS_OWN.with_name(
            mlh.PREDICTIONS_OWN.stem + "_offense_all.parquet"))
        return p.rename(columns={"ml_off600": "pred"})[["season", "mlbam_id", "pred"]]
    p = pd.read_parquet(mlp.PREDICTIONS_OWN.with_name(
        mlp.PREDICTIONS_OWN.stem + "_rate_all.parquet"))
    return p.rename(columns={"ml_runs9": "pred"})[["season", "mlbam_id", "pred"]]


def centered_rmse(x: pd.DataFrame) -> float:
    return core.rmse(x["pred"], x, centered=True)


def bias_table(x: pd.DataFrame, bins) -> pd.DataFrame:
    x = x.copy()
    for c in ("y", "pred"):
        x[c] = x[c] - (x[c] * x["vol"]).groupby(x["season"]).transform("sum") \
            / x["vol"].groupby(x["season"]).transform("sum")
    x["err"] = x["y"] - x["pred"]
    x["bin"] = pd.cut(x["pt"], bins)
    g = x.dropna(subset=["bin"]).groupby("bin", observed=True)
    return pd.DataFrame({"players": g.size(), "playing time": g["vol"].sum().round(0),
                         "mean error": g.apply(lambda d: np.average(d["err"], weights=d["vol"]),
                                               include_groups=False)})


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    no_early_stopping()
    saved = pickle.load(open(OUT, "rb")) if OUT.exists() else {}  # noqa: SIM115
    for kind in sys.argv[1:] or ["hitters", "pitchers"]:
        rate, feats, first, cut, pt = setup(kind)
        upcoming = int(rate["season"].max())
        first_target = mlh.FIRST_TRAIN if kind == "hitters" else mlp.FIRST_TRAIN["innings"]
        targets = [t for t in range(first_target, upcoming + 1) if t not in core.SHORTENED]
        base = rate[(rate["season"] >= first) & rate["y"].notna()]
        variants = {"current (cut)": None, "all who played": base[base["vol"] > 0]}
        saved[(kind, "current (cut)")] = production(kind)
        for name, train in variants.items():
            key = (kind, name)
            if key not in saved:
                print(f"Fitting {kind}, {name}: {len(train)} rows", flush=True)
                saved[key] = core.walk_forward(train, rate, feats, targets, centered=True)
                with open(OUT, "wb") as fh:
                    pickle.dump(saved, fh)
        played = rate[rate["y"].notna() & (rate["vol"] > 0)
                      & (rate["season"] >= mlh.FIRST_PREDICTED)
                      & ~rate["season"].isin(core.SHORTENED)][["season", "mlbam_id", "y", "vol"]]
        rows, tables = {}, {}
        for name in variants:
            x = played.merge(saved[(kind, name)], on=["season", "mlbam_id"])
            rows[name] = {f"cut ({cut:g}+)": centered_rmse(x[x["vol"] >= cut]),
                          "all who played": centered_rmse(x),
                          "2022-26 cut": centered_rmse(x[(x["vol"] >= cut)
                                                         & (x["season"] >= 2022)])}
            tables[name] = bias_table(x.merge(pt, on=["season", "mlbam_id"]), BINS[kind])
        t = pd.DataFrame(rows).T
        print(f"\n{kind}: centered RMSE (runs per {'600 PA' if kind == 'hitters' else '9'})")
        print(t.round(4).to_string())
        print("change:", (t.iloc[1] / t.iloc[0] - 1).map("{:+.2%}".format).to_dict())
        print("\nmean error by projected playing time (actual minus projected):")
        print(pd.concat(tables, axis=1).round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
