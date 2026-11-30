"""Learned player models (gradient-boosted trees), from history alone.

* `features`: the inputs, from the dbt feature tables (marts.ml_*_features).
* `core`: walk-forward fitting with per-season tuning, Opening Day status, scores.
* `pitchers`: pitcher FIP-based rates and innings.
* `hitters`: hitter offense and plate appearances.
* `injuries`: injured-list time.
* `report`: player-level holdout accuracy and SHAP plots.

`bucco fit-ml` fits them and saves each one's predictions; the registered models read those.
"""

TARGETS = ("pitchers", "hitters")
