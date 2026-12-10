"""Refit the learned models with the peak-decline inputs (docs/R&D/peak_decline.md).

1. Hitters (offense and PA) with extra=("peak_decline",), pitchers (rate and innings) with the
   production groups plus "peak_decline", walk-forward from production's first seasons to 2027,
   saved in production layout under variant names (ml_hitters_peak.parquet and
   ml_pitchers_peak.parquet with their _offense_all / _rate_all files), so adopting them is a
   copy plus `bucco fit-ml`'s signings save. The upcoming season's fitted models are pickled to
   data/cache/derived/peak_decline/upcoming_models.pkl.
2. Player-level holdout against production on the same rows (bucco.models.ml.report): playing
   time raw, WAR-weighted and bias; rates over everyone who played; per-season RMSE.
3. SHAP of the 2027 models: the new inputs' share of mean |SHAP| and their ranks; plots in
   data/cache/derived/peak_decline/.
4. Team backtest of the frontier on these predictions (model pd_peak), as frontier_ablations.py.
Run: uv run python "docs/R&D/scripts/peak_decline_fit.py"
"""
import importlib.util
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR
from bucco.evaluate import backtest
from bucco.models.ml import hitters as mlh
from bucco.models.ml import pitchers as mlp
from bucco.models.ml import report as mlr
from bucco.models.ml.core import score

OUT = CACHE_DIR / "derived" / "peak_decline"
VAR = {"hitters": CACHE_DIR / "derived" / "ml_hitters_peak.parquet",
       "pitchers": CACHE_DIR / "derived" / "ml_pitchers_peak.parquet"}
log = logging.getLogger("peak_decline")


def per_season(preds, prod, family):
    """Holdout RMSE by season of both models of a family, this fit against production."""
    pt, pt_col, rate_model, rate_col, min_vol, _ = mlr.FAMILIES[family]
    rate = preds.attrs["rate"]
    rate = rate[rate["vol"] >= min_vol]
    out = {}
    for name, col, rows, centered in ((rate_model, rate_col, rate, True),
                                      (pt, pt_col, preds.attrs["rows"], False)):
        both = []
        for label, p in (("this fit", preds), ("production", prod)):
            s = score(p[["season", "mlbam_id", col]].dropna().rename(columns={col: "pred"}),
                      rows, centered)["model"].rename(label)
            both.append(s)
        out[name] = pd.concat(both, axis=1)
    return out


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    weights = mlr.production_weights()
    upcoming_models = {}
    for family, mod, extra, kind in (
            ("hitters", mlh, ("peak_decline",), "batter"),
            ("pitchers", mlp, (*mlp.PRODUCTION_EXTRA, "peak_decline"), "pitcher")):
        prod = mlr.production_predictions(family)
        log.info("Fitting %s with %s", family, extra)
        preds = mod.fit_and_save(out=VAR[family], extra=extra)
        time_t, rate_t, cut_t = mlr.compare_to_production(family, preds, weights[kind],
                                                          prod=prod)
        f3 = {"float_format": lambda x: f"{x:.4f}"}
        print(f"\n== {family}: playing time\n",
              mlr.wide(time_t, ["players", "RMSE", "WAR-weighted", "bias"]).to_string(**f3))
        print(f"\n== {family}: rate, everyone who played\n",
              mlr.wide(rate_t, ["players", "RMSE"]).to_string(**f3))
        print(f"\n== {family}: rate, min playing time\n",
              mlr.wide(cut_t, ["players", "RMSE"]).to_string(**f3))
        for name, t in per_season(preds, prod, family).items():
            d = t["this fit"] - t["production"]
            seasons = d.drop("all")
            print(f"\n== {family} {name} by season (RMSE): better in {int((seasons < 0).sum())} "
                  f"of {len(seasons)}\n", t.round(4).T.to_string())
        imp = mlr.fit_shap_plots(family, preds, OUT)
        for model, s in imp.items():
            s = s.sort_values(ascending=False)
            new = s[s.index.str.match(r"^pk(s|d1|d2)?_")]
            rank = {c: int(np.where(s.index == c)[0][0]) + 1 for c in new.index[:5]}
            print(f"\n== {family} {model} 2027: new inputs {len(new)} of {len(s)}, "
                  f"{100 * new.sum() / s.sum():.1f}% of mean |SHAP|; top: {rank}")
        upcoming_models[family] = {m: v[max(v)] for m, v in preds.attrs["models"].items()}
    with open(OUT / "upcoming_models.pkl", "wb") as f:
        pickle.dump(upcoming_models, f)

    # 4. team backtest on these predictions
    spec = importlib.util.spec_from_file_location(
        "abl", Path(__file__).with_name("frontier_ablations.py"))
    abl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(abl)
    mlh.PREDICTIONS_OWN = VAR["hitters"]
    mlp.PREDICTIONS_OWN = VAR["pitchers"]
    orig = mlh.load_offense_all
    mlh.load_offense_all = lambda path=VAR["hitters"]: orig(path)
    from bucco.models.ml.projections import load_ml_data
    from bucco.models.player_inputs import IL_SIMS

    team_seasons, features = backtest.load_inputs()
    data = load_ml_data(IL_SIMS)
    data.__class__ = abl.Shared
    seasons = [s for s in sorted(data.seasons) if s in set(team_seasons["season"])]
    abl.OUT.mkdir(parents=True, exist_ok=True)
    abl._run("pd_peak", data, team_seasons, features, seasons)


if __name__ == "__main__":
    main()
