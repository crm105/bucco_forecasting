"""Player-level holdout accuracy of the learned models, and SHAP plots of what drives them.

Every table compares variants (each a set of walk-forward predictions: season, mlbam_id, pred)
on the rows they all predict, over windows of target seasons (2020 left out):

* playing time (PA or innings): RMSE, bias (mean predicted minus actual) and the WAR-weighted
  RMSE, each miss counted at the player's projected WAR per PA or inning, so a miss on a regular
  costs more than one on a replacement-level player (as `bucco evaluate`'s "playing time
  (WAR)"). The weights are the same for every variant: the production model's projected WAR
  rate (`production_weights`; 0 for a player it did not project), so the weighted score moves
  only when the playing time does.

"Production" is the frontier (`bucco.models.FRONTIER`, ml_il_sim_depth): the saved history-only fits
(PREDICTIONS_OWN) it projects from. A fit overwrites them, so `bucco fit-ml` reads them before
fitting.
* rates (offense runs per 600 PA, runs per 9): RMSE weighted by actual playing time after
  removing each season's mean, for players with enough of it.

SHAP (`shap_plots`): exact tree SHAP values of one fitted model on one season's rows: a beeswarm
of the top inputs (each dot a player: how far that input moved his prediction, colored by the
input's value) and a bar chart of mean |SHAP| (the average size of each input's push).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from bucco.config import DUCKDB_PATH
from bucco.models.ml.core import SHORTENED

WINDOWS = {"2012-26": 2012, "2016-26": 2016, "2022-26": 2022}


def production_weights(path=DUCKDB_PATH) -> dict[str, pd.DataFrame]:
    """kind ("batter", "pitcher") -> season, mlbam_id, w: projected WAR per PA or per inning of
    the production model (the frontier's player projections, from the saved history-only
    fits)."""
    from bucco.models.ml import projections

    b = projections.batter_projections(path=path)
    p = projections.pitcher_projections(path=path)
    out = {}
    for kind, x, vol in (("batter", b, "pa"), ("pitcher", p, "ip")):
        w = (x["war"] / x[vol].where(x[vol] > 0)).fillna(0.0)
        out[kind] = pd.DataFrame({"season": x["season"], "mlbam_id": x["mlbam_id"], "w": w}) \
            .drop_duplicates(["season", "mlbam_id"])
    return out


def _common(variants: dict[str, pd.DataFrame], rows: pd.DataFrame) -> pd.DataFrame:
    """rows (season, mlbam_id, y, ...) that every variant predicts, with each variant's
    prediction as a column; completed seasons other than SHORTENED."""
    x = rows[rows["y"].notna() & ~rows["season"].isin(SHORTENED)]
    for name, p in variants.items():
        x = x.merge(p[["season", "mlbam_id", "pred"]].drop_duplicates(["season", "mlbam_id"])
                    .rename(columns={"pred": name}), on=["season", "mlbam_id"])
    return x


def playing_time_table(variants: dict[str, pd.DataFrame], rows: pd.DataFrame,
                       weights: pd.DataFrame) -> pd.DataFrame:
    """One row per variant and window: players, RMSE, WAR-weighted RMSE and bias of predicted PA
    or innings (rows: season, mlbam_id, y; weights: season, mlbam_id, w)."""
    x = _common(variants, rows[["season", "mlbam_id", "y"]]).merge(
        weights, on=["season", "mlbam_id"], how="left").fillna({"w": 0.0})
    out = []
    for window, first in WINDOWS.items():
        g = x[x["season"] >= first]
        for name in variants:
            e = g[name] - g["y"]
            out.append({"variant": name, "window": window, "players": len(g),
                        "RMSE": float(np.sqrt((e ** 2).mean())),
                        "WAR-weighted": float(np.sqrt(((e * g["w"]) ** 2).mean())),
                        "bias": float(e.mean())})
    return pd.DataFrame(out).set_index(["window", "variant"])


def rate_table(variants: dict[str, pd.DataFrame], rows: pd.DataFrame,
               min_vol: float) -> pd.DataFrame:
    """One row per variant and window: players and RMSE of the predicted rate, weighted by actual
    playing time (vol) with each season's weighted mean removed, for rows with vol >= min_vol."""
    x = _common(variants, rows.loc[rows["vol"] >= min_vol, ["season", "mlbam_id", "y", "vol"]])

    def centered(s, g):
        w = g["vol"]
        return s - (s * w).groupby(g["season"]).transform("sum") \
            / w.groupby(g["season"]).transform("sum")

    out = []
    for window, first in WINDOWS.items():
        g = x[x["season"] >= first]
        y = centered(g["y"], g)
        for name in variants:
            e = centered(g[name], g) - y
            out.append({"variant": name, "window": window, "players": len(g),
                        "RMSE": float(np.sqrt(np.average(e ** 2, weights=g["vol"])))})
    return pd.DataFrame(out).set_index(["window", "variant"])


def wide(table: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """A table from `playing_time_table` or `rate_table` with windows across: variant rows,
    (window, measure) columns."""
    return table[cols].unstack("window").swaplevel(axis=1).sort_index(axis=1, level=0) \
        .reindex(columns=cols, level=1)


def shap_values(model, rows: pd.DataFrame, max_rows: int = 3000,
                seed: int = 0) -> tuple[np.ndarray, pd.DataFrame]:
    """Exact tree SHAP values of a fitted model (core.Fitted) on up to max_rows of `rows`."""
    import shap

    x = rows[model.cols]
    if len(x) > max_rows:
        x = x.sample(max_rows, random_state=seed)
    return shap.TreeExplainer(model.model).shap_values(x), x


def shap_plots(model, rows: pd.DataFrame, title: str, out: Path, top: int = 20) -> pd.Series:
    """Beeswarm and mean-|SHAP| bar plots (one PNG, side by side) of `model` on `rows`; returns
    mean |SHAP| by input, largest first."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    values, x = shap_values(model, rows)
    imp = pd.Series(np.abs(values).mean(axis=0), index=x.columns).sort_values(ascending=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(16, 0.38 * top + 2))
    ax1 = fig.add_subplot(1, 2, 1)
    shap.summary_plot(values, x, max_display=top, show=False, plot_size=None)
    ax1.set_title(f"{title}: effect on each player", fontsize=11)
    ax2 = fig.add_subplot(1, 2, 2)
    head = imp.head(top)[::-1]
    ax2.barh(head.index, head.to_numpy(), color="#4a6fa5")
    ax2.set_xlabel("mean |SHAP| (average push on a prediction)")
    ax2.set_title(f"{title}: average size of each input's push", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return imp


# ---- after a fit (`bucco fit-ml`) --------------------------------------------------------------
# family -> (playing-time model, its prediction column, rate model, its column, minimum playing
# time to score a rate, weights kind)
FAMILIES = {"hitters": ("PA", "ml_pa", "offense", "ml_off600", 100.0, "batter"),
            "pitchers": ("innings", "ml_ip", "rate", "ml_runs9", 30.0, "pitcher")}


def production_predictions(family: str) -> pd.DataFrame:
    """The saved predictions of the history-only fits the production model (the frontier)
    reads."""
    from bucco.models.ml import hitters as mlh
    from bucco.models.ml import pitchers as mlp

    return (mlh.load_predictions(mlh.PREDICTIONS_OWN) if family == "hitters"
            else mlp.load_predictions(path=mlp.PREDICTIONS_OWN))


def compare_to_production(family: str, preds: pd.DataFrame, weights: pd.DataFrame,
                          others: dict[str, pd.DataFrame] | None = None,
                          prod: pd.DataFrame | None = None
                          ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(playing-time table, rate table over everyone who played, rate table over the old
    training cut, min_vol+) of a fit's predictions (`fit_and_save`'s, with its .attrs rows and
    rate) against the production predictions (`prod`, read before the fit saved over them;
    production_predictions by default), on the rows both predict, plus any `others` (name ->
    predictions with the same columns). Everyone who played is the fair score: the cut keeps
    players by their outcome (fringe players who did well), so it favors a model trained on
    the same cut."""
    _, pt_col, _, rate_col, min_vol, _ = FAMILIES[family]
    prod = prod if prod is not None else production_predictions(family)
    sets = {"this fit": preds, "production": prod, **(others or {})}
    time = {k: v[["season", "mlbam_id", pt_col]].dropna().rename(columns={pt_col: "pred"})
            for k, v in sets.items()}
    rate = {k: v[["season", "mlbam_id", rate_col]].dropna().rename(columns={rate_col: "pred"})
            for k, v in sets.items()}
    played = preds.attrs["rate"]
    played = played[played["vol"] > 0]
    return (playing_time_table(time, preds.attrs["rows"], weights),
            rate_table(rate, played, 0.0), rate_table(rate, played, min_vol))


def fit_shap_plots(family: str, preds: pd.DataFrame, out_dir: Path) -> dict[str, pd.Series]:
    """SHAP plots of both of a fit's models for the upcoming season (the model that forecasts
    it, on its rows), saved as <family>_<model>_shap_<season>.png in out_dir; returns mean |SHAP|
    by input for each model."""
    pt, _, rate_model, _, _, _ = FAMILIES[family]
    out = {}
    for model, rows in ((rate_model, preds.attrs["rate"]), (pt, preds.attrs["rows"])):
        fitted = preds.attrs["models"][model]
        season = max(fitted)
        x = rows[rows["season"] == season]
        title = f"{family[:-1].capitalize()} {model}, {season}"
        out[model] = shap_plots(fitted[season], x, title,
                                out_dir / f"{family}_{model}_shap_{season}.png")
    return out
