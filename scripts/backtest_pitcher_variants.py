"""Wins backtest and team WAR of the frontier model (ml_il_sim_depth) run on another pitcher fit.

Each variant's walk-forward pitcher predictions come from scripts/eval_pitcher_inputs.py's cache
(nothing refitted). "frontier" there is the same fit with no extra inputs, from the same code,
so it is the like-for-like baseline (the production fits are older). For each variant: writes its
predictions in `pitchers.fit_and_save`'s layout, runs the wins backtest (saved under
`ml_il_sim_depth.<variant>`, outside the registry), team WAR, and pickles the per-player
projections to data/cache/derived/player_projections/.

    uv run python scripts/backtest_pitcher_variants.py [--variants frontier org_staff] [--org]
"""

from __future__ import annotations

import argparse
import logging
import pickle

import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR
from bucco.evaluate import backtest, metrics, projection_report, team_war
from bucco.models.depth_chart_model import DepthChartModel
from bucco.models.ml.projections import load_ml_data
from bucco.models.player_inputs import IL_SIMS

CACHE = CACHE_DIR / "derived" / "arsenal_experiment"
PROJ = CACHE_DIR / "derived" / "player_projections"
FIRST = 2012
log = logging.getLogger(__name__)


def write_preds(variant: str):
    """The variant's predictions as `pitchers.fit_and_save` saves them; returns the path."""
    rate = pd.read_parquet(CACHE / f"{variant}_rate.parquet")
    inn = pd.read_parquet(CACHE / f"{variant}_innings.parquet")
    out = CACHE / f"ml_pitchers_{variant}.parquet"
    rate.merge(inn, on=["season", "mlbam_id"], how="outer").to_parquet(out)
    rate.to_parquet(out.with_name(out.stem + "_rate_all.parquet"))
    return out


def factory(variant: str, preds, org: bool = False):
    name = f"ml_il_sim_depth.{variant}" + (".org" if org else "")

    def make():
        return DepthChartModel(load_ml_data(IL_SIMS, depth=True, pitcher_preds=preds, org=org),
                               name=name)
    return make, name


def slope(err: pd.DataFrame, proj: pd.DataFrame, actual: pd.DataFrame) -> float:
    """Slope of actual on projected team pitching WAR, both centered by season."""
    x = proj.merge(actual, on=["season", "team_id"], suffixes=("_p", "_a"))
    x = x[x["season"].isin(set(err["season"]))]
    p = x["pitching_p"] - x.groupby("season")["pitching_p"].transform("mean")
    a = x["pitching_a"] - x.groupby("season")["pitching_a"].transform("mean")
    return float(np.polyfit(p, a, 1)[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=["frontier", "org_staff"])
    ap.add_argument("--org", action="store_true",
                    help="add the team-level organization effect (bucco.models.org_effect)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    team_seasons, features = backtest.load_inputs()
    actual = team_war.load_actual()
    rows = {}
    for v in args.variants:
        make, name = factory(v, write_preds(v), args.org)
        seasons = [s for s in backtest.supported_seasons(make, team_seasons) if s >= FIRST]
        log.info("Backtesting %s", name)
        res = backtest.run_backtest(make, team_seasons, features, seasons=seasons)
        backtest.save_results(res)
        model = make()
        log.info("Team WAR and player projections for %s", name)
        proj = team_war.projected(model, features, seasons)
        err = team_war.errors(proj, actual)
        players = projection_report.collect(model, features, seasons)
        PROJ.mkdir(parents=True, exist_ok=True)
        with open(PROJ / f"{name}.pkl", "wb") as f:
            pickle.dump(players, f)
        w = metrics.by_model(res).iloc[0]
        tw = team_war.score(err)
        rows[name] = {"wins RMSE": w["rmse"], "wins MAE": w["mae"],
                   "wins RMSE 2016-26": metrics.by_model(res, 2016).iloc[0]["rmse"],
                   "team WAR total": tw["total_rmse"], "team WAR batting": tw["batting_rmse"],
                   "team WAR pitching": tw["pitching_rmse"],
                   "pitching slope": slope(err, proj, actual)}
        print(pd.DataFrame(rows).T.to_string(float_format=lambda x: f"{x:.4f}"), flush=True)


if __name__ == "__main__":
    main()
