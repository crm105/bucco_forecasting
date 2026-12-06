"""Shared machinery for the learned player models: walk-forward fitting with per-season tuning,
Opening Day status, and player-level scores. (Their history inputs are built in dbt; see
bucco.models.ml.features.)

Every model is a gradient-boosted tree regressor (scikit-learn's HistGradientBoostingRegressor)
fitted walk-forward: a target season's model sees only earlier seasons. Its settings are chosen
for each target season on the two seasons before it, from `GRID` (18 settings of leaves, rows per
leaf and trees; the first is the most complex), fitted on the seasons before those. Training rows
are weighted toward recent seasons (x DECAY per year back) and by each row's `vol`.
"""

from __future__ import annotations

import itertools
import logging
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

log = logging.getLogger(__name__)

GRID = [{"max_leaf_nodes": a, "min_samples_leaf": b, "max_iter": c}
        for a, b, c in itertools.product((15, 7, 4), (40, 100, 200), (300, 150))]
DECAY = 0.9
LEARNING_RATE = 0.05
L2 = 1.0
SHORTENED = {2020}
# processes that try a season's grid settings at once (each single-threaded); BUCCO_ML_JOBS
# overrides. Results are the same as one at a time (fixed random_state).
JOBS = int(os.environ.get("BUCCO_ML_JOBS", min(len(GRID), os.cpu_count() or 1)))
OPENING_DAY = ["on_40", "od_il_60", "od_il_short", "prev_il_60", "prev_il_short", "prev_on_40"]


def upcoming_path(name: str):
    """Where the upcoming season's fitted model `name` (e.g. "pitcher_rate") is saved."""
    from bucco.config import CACHE_DIR

    return CACHE_DIR / "derived" / "ml_upcoming" / f"{name}.joblib"


def save_upcoming(name: str, season: int, model) -> None:
    """Save the upcoming season's fitted model, so its predictions can be redone on new rosters
    without refitting (`load_upcoming`)."""
    import joblib

    out = upcoming_path(name)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"season": int(season), "model": model}, out)


def load_upcoming(name: str, season: int):
    """The saved model `name` for `season`, or None if there is none for that season."""
    import joblib

    p = upcoming_path(name)
    if not p.exists():
        return None
    saved = joblib.load(p)
    return saved["model"] if saved["season"] == season else None


def opening_day(rows: pd.DataFrame, status: pd.DataFrame) -> pd.DataFrame:
    """Opening Day flags this season and last (status: season, mlbam_id, il_group, one row per
    40-man player): on the 40-man, on the 60-day or a short injured list. Last season's are
    unknown for the first roster season. on_40 is constant (so unused) for 40-man rows."""
    st = status.rename(columns={"il_group": "od"})
    prev = st.assign(season=st["season"] + 1).rename(columns={"od": "od_prev"})
    rows = rows.merge(st, on=["season", "mlbam_id"], how="left") \
        .merge(prev, on=["season", "mlbam_id"], how="left")
    for g in ("il_60", "il_short"):
        rows[f"od_{g}"] = (rows["od"] == g).astype(float)
        rows[f"prev_{g}"] = (rows["od_prev"] == g).astype(float)
    rows["on_40"] = rows["od"].notna().astype(float)
    rows["prev_on_40"] = rows["od_prev"].notna().astype(float)
    first = status["season"].min()
    rows.loc[rows["season"] <= first, ["prev_il_60", "prev_il_short", "prev_on_40"]] = np.nan
    return rows.drop(columns=["od", "od_prev"])


class Fitted:
    """A model fitted on the inputs that vary in its training rows."""

    def __init__(self, model, cols):
        self.model, self.cols = model, cols

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return self.model.predict(x[self.cols])


class FittedProba(Fitted):
    """A fitted classifier whose predict gives an (n, n_classes) array of probabilities, 0 for
    a class never seen in training."""

    def __init__(self, model, cols, n_classes: int):
        super().__init__(model, cols)
        self.n_classes = n_classes

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        out = np.zeros((len(x), self.n_classes))
        out[:, self.model.classes_] = self.model.predict_proba(x[self.cols])
        return out


def fit(train: pd.DataFrame, feats: list[str], params: dict, target: int,
        early_stopping: bool | str = "auto") -> Fitted:
    """A tree model of train["y"], weighted by vol and DECAY per season before `target`.
    `early_stopping`: HistGradientBoosting's ("auto": on, with a random 10% held out, above
    10,000 rows)."""
    weight = train["vol"] * DECAY ** (target - 1 - train["season"])
    cols = [c for c in feats if train[c].nunique(dropna=True) >= 2]
    model = HistGradientBoostingRegressor(learning_rate=LEARNING_RATE, l2_regularization=L2,
                                          random_state=0, early_stopping=early_stopping,
                                          **params)
    return Fitted(model.fit(train[cols], train["y"], sample_weight=weight), cols)


def rmse(pred, rows: pd.DataFrame, centered: bool) -> float:
    """RMSE weighted by `vol`; `centered` removes each season's (vol-weighted) mean from both."""
    p, y = pd.Series(np.asarray(pred), rows.index), rows["y"]
    w = rows["vol"]
    if centered:
        def center(s):
            return s - (s * w).groupby(rows["season"]).transform("sum") \
                / w.groupby(rows["season"]).transform("sum")
        p, y = center(p), center(y)
    return float(np.sqrt(np.average((p - y) ** 2, weights=w)))


def _grid_rmse(params, fit_rows, val, feats, target, centered, early_stopping="auto"):
    return rmse(fit(fit_rows, feats, params, target, early_stopping).predict(val), val, centered)


def _grid_log_loss(params, fit_rows, val, feats, target, n_classes):
    return log_loss(fit_classifier(fit_rows, feats, params, target, n_classes).predict(val),
                    val["y"])


def _parallel(fn, grid, *args) -> list[float]:
    """fn(params, *args) for each grid setting, in JOBS single-threaded processes."""
    if JOBS <= 1:
        return [fn(p, *args) for p in grid]
    from joblib import Parallel, delayed

    return Parallel(n_jobs=JOBS, inner_max_num_threads=1)(delayed(fn)(p, *args) for p in grid)


def walk_forward(train_rows: pd.DataFrame, predict_rows: pd.DataFrame, feats: list[str],
                 targets, centered: bool, grid: list[dict] | None = None,
                 models: dict | None = None, early_stopping: bool | str = "auto"
                 ) -> pd.DataFrame:
    """For each target season: choose `grid` settings (default GRID) on the two seasons before it
    (fitted on the seasons before those), refit on every season before it and predict
    `predict_rows` of that season. train_rows need season, y, vol and the features. Returns
    season, mlbam_id, pred. `models`, if given, is filled: target season -> its fitted model.
    `early_stopping`: passed to every fit (`fit`)."""
    grid = grid or GRID
    usable = train_rows[~train_rows["season"].isin(SHORTENED)]
    out = []
    models = models if models is not None else {}
    for t in targets:
        prior = sorted(s for s in usable["season"].unique() if s < t)
        val_seasons = prior[-2:]
        fit_rows = usable[usable["season"] < min(val_seasons)]
        val = usable[usable["season"].isin(val_seasons)]
        scores = _parallel(_grid_rmse, grid, fit_rows, val, feats, min(val_seasons), centered,
                           early_stopping)
        best = grid[int(np.argmin(scores))]
        model = fit(usable[usable["season"] < t], feats, best, t, early_stopping)
        models[t] = model
        rows = predict_rows[predict_rows["season"] == t]
        out.append(rows[["season", "mlbam_id"]].assign(pred=model.predict(rows)))
        log.info("%d: %s", t, best)
    return pd.concat(out, ignore_index=True)


def fit_classifier(train: pd.DataFrame, feats: list[str], params: dict, target: int,
                   n_classes: int) -> Fitted:
    """A multiclass tree model of train["y"] (0 .. n_classes - 1), weighted as `fit`; its
    predict returns an (n, n_classes) array of probabilities, 0 for a class never seen."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    weight = train["vol"] * DECAY ** (target - 1 - train["season"])
    cols = [c for c in feats if train[c].nunique(dropna=True) >= 2]
    model = HistGradientBoostingClassifier(learning_rate=LEARNING_RATE, l2_regularization=L2,
                                           random_state=0, **params)
    model.fit(train[cols], train["y"].astype(int), sample_weight=weight)
    return FittedProba(model, cols, n_classes)


def log_loss(proba: np.ndarray, y) -> float:
    """Mean negative log probability of the observed classes."""
    p = proba[np.arange(len(proba)), np.asarray(y, dtype=int)]
    return float(-np.mean(np.log(np.clip(p, 1e-6, 1.0))))


CLASS_GRID = [{"max_leaf_nodes": a, "min_samples_leaf": b, "max_iter": 150}
              for a, b in itertools.product((15, 7, 4), (40, 100, 200))]


def walk_forward_proba(train_rows: pd.DataFrame, predict_rows: pd.DataFrame, feats: list[str],
                       targets, n_classes: int, grid: list[dict] | None = None,
                       models: dict | None = None) -> pd.DataFrame:
    """`walk_forward` for a class target: settings chosen on log loss over the two seasons
    before each target season (default grid CLASS_GRID). Returns season, mlbam_id, p0 ..
    p{n_classes - 1}. `models`, if given, is filled: target season -> its fitted model."""
    grid = grid or CLASS_GRID
    usable = train_rows[~train_rows["season"].isin(SHORTENED)]
    names = [f"p{k}" for k in range(n_classes)]
    out = []
    for t in targets:
        prior = sorted(s for s in usable["season"].unique() if s < t)
        val_seasons = prior[-2:]
        fit_rows = usable[usable["season"] < min(val_seasons)]
        val = usable[usable["season"].isin(val_seasons)]
        scores = _parallel(_grid_log_loss, grid, fit_rows, val, feats, min(val_seasons),
                           n_classes)
        best = grid[int(np.argmin(scores))]
        model = fit_classifier(usable[usable["season"] < t], feats, best, t, n_classes)
        if models is not None:
            models[t] = model
        rows = predict_rows[predict_rows["season"] == t]
        probs = pd.DataFrame(model.predict(rows), columns=names, index=rows.index)
        out.append(pd.concat([rows[["season", "mlbam_id"]], probs], axis=1))
        log.info("%d: %s", t, best)
    return pd.concat(out, ignore_index=True)


def score(pred: pd.DataFrame, rows: pd.DataFrame, centered: bool,
          baseline: str | None = None) -> pd.DataFrame:
    """Holdout RMSE of walk-forward predictions (season, mlbam_id, pred) against `rows` (season,
    mlbam_id, y, vol and `baseline`, the input being improved on), overall and by season, for
    completed seasons other than SHORTENED."""
    x = rows.merge(pred, on=["season", "mlbam_id"])
    x = x[x["y"].notna() & ~x["season"].isin(SHORTENED)]
    cols = {"model": "pred"} | ({"baseline": baseline} if baseline else {})
    out = {"all": {k: rmse(x[c], x, centered) for k, c in cols.items()}}
    for s, g in x.groupby("season"):
        out[int(s)] = {k: rmse(g[c], g, centered) for k, c in cols.items()}
    return pd.DataFrame(out).T
