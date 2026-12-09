"""Season forecasting models. Add new models to REGISTRY so the CLI can run them."""

from bucco.models.base import SeasonForecaster
from bucco.models.depth_chart_model import DepthChartModel, PlayerData
from bucco.models.ml.projections import (
    make_ml_il_sim_depth_model,
    make_ml_il_sim_depth_play_model,
)
from bucco.models.naive import ConstantModel, PersistenceModel
from bucco.models.player_inputs import make_steamer_optimized_model

# The production model and the benchmarks it is scored against: Steamer's projections through
# our own lineup optimizer (the outside benchmark), and two floors (every team at .500, last
# season's record). Every other model tried is in git history (tag pre-cleanup).
REGISTRY = {
    "constant": ConstantModel,
    "last_year": PersistenceModel,
    "steamer_optimized": make_steamer_optimized_model,
    "ml_il_sim_depth": make_ml_il_sim_depth_model,
    # candidate under test: outfield fielding from the play-level measure
    # (docs/R&D/fielding_play_model.md)
    "ml_il_sim_depth_play": make_ml_il_sim_depth_play_model,
}

# The model we stand behind: the default for `bucco report`, `bucco outlook` and `bucco
# evaluate`. Learned models fitted on players' history alone (docs/R&D/ml_without_marcel.md),
# both optimizers re-run over learned injured-list draws, each team's replacement-level innings
# valued by its organization's projected depth (bucco.models.depth_credit), international
# signings' first season from their contracts (bucco.models.ml.international). Pitcher rates and
# innings take late-season stuff (pitchers.PRODUCTION_EXTRA); the rate model takes pitch-parts
# grades in place of raw Statcast. Non-catchers' fielding is half Statcast, half Defensive Runs
# Saved (docs/R&D/fielding.md).
FRONTIER = "ml_il_sim_depth"

__all__ = [
    "FRONTIER",
    "REGISTRY",
    "ConstantModel",
    "DepthChartModel",
    "PersistenceModel",
    "PlayerData",
    "SeasonForecaster",
    "make_ml_il_sim_depth_model",
    "make_ml_il_sim_depth_play_model",
    "make_steamer_optimized_model",
]
