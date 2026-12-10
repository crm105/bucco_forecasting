"""Uncapped lineups with injury and performance draws (docs/R&D/performance_draws.md).

Variants of the frontier (same projections and injury seeds), team batting from the lineup
optimizer, no batter cap (learned PA are the fatigue curve's midpoint, not a ceiling):
  pd_capped         the old frontier's batting (cap at the drawn learned PA), draws kept
  pd_uncapped       injury draws only
  pd_perf           injury and performance draws, teams acting on k of the drawn miss
Saves, like frontier_ablations.py: backtest rows and the 2027 forecast
(data/cache/derived/ablations/), per-player projections
(data/cache/derived/player_projections/<model>.pkl) and every draw's playing time
(data/cache/derived/ablations/<model>_draws.parquet).
Run: uv run python "docs/R&D/scripts/perf_draws_run.py" <k_bat> <k_pit>
"""
import importlib.util
import logging
import sys
from pathlib import Path

import pandas as pd

from bucco.evaluate import backtest
from bucco.models.ml.projections import load_ml_data
from bucco.models.player_inputs import IL_SIMS

spec = importlib.util.spec_from_file_location(
    "abl", Path(__file__).with_name("frontier_ablations.py"))
abl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(abl)


def main(k_bat: float, k_pit: float) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    abl.OUT.mkdir(parents=True, exist_ok=True)
    team_seasons, features = backtest.load_inputs()
    for name, cap, perf in (("pd_capped", 1.0, None), ("pd_uncapped", None, None),
                            ("pd_perf", None, {"k_bat": k_bat, "k_pit": k_pit})):
        data = load_ml_data(IL_SIMS)
        data.__class__ = abl.Shared
        data.sim_cap = cap
        data.batting_pa = "optimized"
        data.perf_draws = perf
        data.keep_draws = True
        seasons = [s for s in sorted(data.seasons) if s in set(team_seasons["season"])]
        abl._run(name, data, team_seasons, features, seasons)
        pd.concat(data.sim_draws.values(), ignore_index=True).to_parquet(
            abl.OUT / f"{name}_draws.parquet")


if __name__ == "__main__":
    main(float(sys.argv[1]), float(sys.argv[2]))
