"""Ablations of the frontier's team-assembly layers (docs/R&D/frontier_ablations.md).

Same learned projections, fits and seeds as the frontier (ml_il_sim_depth); one layer off at a time:

  mode "sim" (one pass of the frontier's injury simulation, three models from it):
    abl_frontier    the frontier as is (must reproduce the production backtest)
    abl_no_lineup   batters at their learned PA as given, each at his own projected WAR rate (no
                    lineup optimizer, so no batting re-allocation in the injury draws either);
                    pitching exactly the frontier's
    abl_no_depth    the frontier with the depth credit left off (pitching WAR before
                    depth_credit.apply in the same draws)
  mode "expected" (a separate pass):
    abl_no_sim      one "average season": every player at his expected availability (capacity x
                    E[A] = projection), lineups and staffs optimized once; leverage, DH credit,
                    batter cap and depth credit as in the frontier

Writes, per model: walk-forward backtest rows (data/cache/derived/ablations/<model>.parquet),
per-player projections (data/cache/derived/player_projections/<model>.pkl, the output of
projection_report.collect), the 2027 forecast (data/cache/derived/ablations/<model>_2027.parquet)
and team PA totals (no_lineup). Run: uv run python "docs/R&D/scripts/frontier_ablations.py" sim
"""
from __future__ import annotations

import logging
import os
import pickle
import sys
import time
from datetime import date

import numpy as np
import pandas as pd

from bucco.config import DUCKDB_PATH
from bucco.evaluate import backtest
from bucco.evaluate import projection_report as pr
from bucco.models import depth_credit
from bucco.models.depth_chart_model import DepthChartModel, PlayerData

OUT = DUCKDB_PATH.parent / "cache" / "derived" / "ablations"
PROJ = DUCKDB_PATH.parent / "cache" / "derived" / "player_projections"
FORECAST_SEASON = 2027

log = logging.getLogger("ablations")


class Shared(PlayerData):
    """PlayerData keyed on season alone: the learned projections carry no as-of dates, so the
    frontier's fit (as_of None) and predict (Opening Day) give the same team WAR; computing it
    once halves the run."""

    def team_war(self, season, as_of=None):
        return super().team_war(season, None)

    def player_allocations(self, season, as_of=None):
        return super().player_allocations(season, None)

    def team_war_parts(self, season, as_of=None):
        return super().team_war_parts(season, None)

    def runs_per_win(self, season, as_of=None):
        return super().runs_per_win(season, None)


PRE_CREDIT: dict[int, tuple[pd.DataFrame, pd.Series]] = {}
_apply = depth_credit.apply


def _recording_apply(pitching, team_pit, table, season):
    PRE_CREDIT[int(season)] = (pitching.copy(), team_pit.copy())
    return _apply(pitching, team_pit, table, season)


class View(Shared):
    """A variant computed from the base frontier's draws."""

    def __init__(self, base: Shared, mode: str):
        self.__dict__.update(base.__dict__)
        self._cache, self._parts, self._players, self._rpw = {}, {}, {}, {}
        self._base, self._mode = base, mode

    def _compute(self, season, as_of):
        b = self._base
        b.team_war(season)
        key = (season, None)
        parts = b._parts[key].copy()
        players = dict(b._players[key])
        if self._mode == "no_depth":
            pitching, pit = PRE_CREDIT[int(season)]
            parts["pitching"] = pit.reindex(parts.index)
            players["pitching"] = pitching
        elif self._mode == "no_lineup":
            bat = b._visible(b.batters, season, None).dropna(subset=["team_id"])
            g = bat.groupby(["team_id", "mlbam_id"], as_index=False)[["pa", "war"]].sum()
            parts["batting"] = g.groupby("team_id")["war"].sum().reindex(parts.index).fillna(0.0)
            players["batting"] = g
        else:
            raise ValueError(self._mode)
        self._parts[key] = parts
        self._players[key] = players
        return parts["batting"] + parts["pitching"]


def _expected_draws():
    """Every draw at the player's expected availability (one average season)."""
    from bucco.models.ml import injuries

    def draw(probs, n, rng):
        return np.tile(injuries.expected_availability(np.asarray(probs, dtype=float)), (n, 1))

    injuries.draw_availability = draw


def _run(name: str, data: Shared, team_seasons, features, seasons) -> None:
    t0 = time.time()
    res = backtest.run_backtest(lambda: DepthChartModel(data, name=name, in_runs=True),
                                team_seasons, features, seasons=seasons)
    res.to_parquet(OUT / f"{name}.parquet")
    log.info("%s backtest %.0fs", name, time.time() - t0)
    proj = pr.collect(DepthChartModel(data, name=name, in_runs=True), features, seasons)
    with open(PROJ / f"{name}.pkl", "wb") as f:
        pickle.dump(proj | {"built": date.today().isoformat(), "model": name}, f)
    from bucco.forecast import make_forecast
    fc = make_forecast(lambda: DepthChartModel(data, name=name, in_runs=True), team_seasons,
                       features, season=FORECAST_SEASON, as_of=date(2026, 12, 9))
    fc.to_parquet(OUT / f"{name}_{FORECAST_SEASON}.parquet")
    log.info("%s done %.0fs", name, time.time() - t0)


def main(mode: str) -> None:
    from bucco.models.ml.projections import load_ml_data
    from bucco.models.player_inputs import IL_SIMS

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    PROJ.mkdir(parents=True, exist_ok=True)
    team_seasons, features = backtest.load_inputs()
    if mode == "sim":
        depth_credit.apply = _recording_apply
        base = load_ml_data(IL_SIMS)
        base.__class__ = Shared
        seasons = [s for s in sorted(base.seasons) if s in set(team_seasons["season"])]
        _run("abl_frontier", base, team_seasons, features, seasons)
        for mode_, name in (("no_depth", "abl_no_depth"), ("no_lineup", "abl_no_lineup")):
            _run(name, View(base, mode_), team_seasons, features, seasons)
        v = View(base, "no_lineup")
        pa = pd.concat([v.player_allocations(s)["batting"].groupby("team_id")["pa"].sum()
                        .rename("pa").reset_index().assign(season=s)
                        for s in sorted(base.seasons)])
        pa.to_parquet(OUT / "abl_no_lineup_team_pa.parquet")
    elif mode == "expected":
        os.environ["BUCCO_SIM_WORKERS"] = "1"
        _expected_draws()
        data = load_ml_data(1)
        data.__class__ = Shared
        seasons = [s for s in sorted(data.seasons) if s in set(team_seasons["season"])]
        _run("abl_no_sim", data, team_seasons, features, seasons)
    else:
        raise SystemExit("mode: sim or expected")


if __name__ == "__main__":
    main(sys.argv[1])
