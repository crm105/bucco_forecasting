"""Season forecasting models. Add new models to REGISTRY so the CLI can run them."""

from bucco.models.base import SeasonForecaster
from bucco.models.blend import BlendModel, make_blend_optimized_model
from bucco.models.depth_chart_model import DepthChartModel, PlayerData
from bucco.models.ml.projections import (
    make_ml_il_sim_depth_intl_model,
    make_ml_il_sim_depth_model,
    make_ml_il_sim_depth_steamer_model,
    make_ml_il_sim_model,
)
from bucco.models.naive import ConstantModel, PersistenceModel
from bucco.models.player_inputs import (
    make_depth_chart_model,
    make_marcel_ml_hitter_pa_model,
    make_marcel_ml_il_sim_model,
    make_marcel_ml_il_sim_own_model,
    make_marcel_ml_pitchers_model,
    make_marcel_park_model,
    make_marcel_park_optimized_model,
    make_marcel_parkfit_model,
    make_marcel_parkfit_optimized_model,
    make_marcel_staff_optimized_model,
    make_steamer_model,
    make_steamer_optimized_model,
    make_zips_optimized_model,
)
from bucco.models.smoothing import HoltModel

REGISTRY = {
    "constant": ConstantModel,
    "last_year": PersistenceModel,
    "holt": HoltModel,
    "depth_chart": make_depth_chart_model,
    "steamer": make_steamer_model,
    "steamer_optimized": make_steamer_optimized_model,
    "zips_optimized": make_zips_optimized_model,
    "blend_optimized": make_blend_optimized_model,
    "marcel_park": make_marcel_park_model,
    "marcel_park_optimized": make_marcel_park_optimized_model,
    "marcel_parkfit": make_marcel_parkfit_model,
    "marcel_parkfit_optimized": make_marcel_parkfit_optimized_model,
    "marcel_staff_optimized": make_marcel_staff_optimized_model,
    "marcel_ml_pitchers": make_marcel_ml_pitchers_model,
    "marcel_ml_hitter_pa": make_marcel_ml_hitter_pa_model,
    "marcel_ml_il_sim": make_marcel_ml_il_sim_model,
    "marcel_ml_il_sim_own": make_marcel_ml_il_sim_own_model,
    "ml_il_sim": make_ml_il_sim_model,
    "ml_il_sim_depth": make_ml_il_sim_depth_model,
    "ml_il_sim_depth_steamer": make_ml_il_sim_depth_steamer_model,
    "ml_il_sim_depth_intl": make_ml_il_sim_depth_intl_model,
}

# The model we stand behind: the default for `bucco report`. Chosen, not ranked: on the wins
# backtest several of our models tie (about 9.39 RMSE, 2012-2026), so the simplest of them is the
# frontier. ml_il_sim: learned models fitted on players' history alone, no Marcel projection
# (docs/R&D/ml_without_marcel.md); _depth: each team's replacement-level innings valued by its
# organization's projected depth (bucco.models.depth_credit), a channel for depth gains.
# Pitcher rates and innings take staff context and late-season stuff (pitchers.PRODUCTION_EXTRA,
# from 2026-12-04); the rate model takes pitch-parts grades in place of raw Statcast (2026-12-06).
FRONTIER = "ml_il_sim_depth"

__all__ = [
    "FRONTIER",
    "REGISTRY",
    "BlendModel",
    "ConstantModel",
    "DepthChartModel",
    "HoltModel",
    "PersistenceModel",
    "PlayerData",
    "SeasonForecaster",
    "make_blend_optimized_model",
    "make_depth_chart_model",
    "make_marcel_ml_hitter_pa_model",
    "make_marcel_ml_il_sim_model",
    "make_marcel_ml_il_sim_own_model",
    "make_marcel_ml_pitchers_model",
    "make_marcel_park_model",
    "make_marcel_park_optimized_model",
    "make_marcel_parkfit_model",
    "make_marcel_parkfit_optimized_model",
    "make_marcel_staff_optimized_model",
    "make_ml_il_sim_depth_intl_model",
    "make_ml_il_sim_depth_model",
    "make_ml_il_sim_depth_steamer_model",
    "make_ml_il_sim_model",
    "make_steamer_model",
    "make_steamer_optimized_model",
    "make_zips_optimized_model",
]
