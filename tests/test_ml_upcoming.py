"""The upcoming season's saved models (bucco.models.ml.core.save_upcoming)."""

import numpy as np
import pandas as pd

from bucco.models.ml import core


def _rows(n=200, seed=0):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({"season": rng.integers(2015, 2020, n), "mlbam_id": np.arange(n),
                      "a": rng.normal(size=n),
                      "b": rng.normal(size=n), "vol": 1.0})
    x["y"] = (x["a"] > 0).astype(int) + (x["b"] > 1).astype(int)
    return x


def test_classifier_round_trips(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "upcoming_path", lambda name: tmp_path / f"{name}.joblib")
    rows = _rows()
    model = core.fit_classifier(rows, ["a", "b"], {"max_iter": 20}, 2020, n_classes=4)
    core.save_upcoming("test_injuries", 2020, model)
    loaded = core.load_upcoming("test_injuries", 2020)
    np.testing.assert_array_equal(loaded.predict(rows), model.predict(rows))
    assert loaded.predict(rows).shape == (len(rows), 4)     # a class never seen gets 0
    assert core.load_upcoming("test_injuries", 2021) is None
    assert core.load_upcoming("missing", 2020) is None


def test_walk_forward_proba_returns_models():
    rows = _rows(400)
    models: dict = {}
    pred = core.walk_forward_proba(rows, rows, ["a", "b"], [2019], 3,
                                   grid=[{"max_iter": 20}], models=models)
    assert set(models) == {2019}
    np.testing.assert_allclose(pred[["p0", "p1", "p2"]].to_numpy(),
                               models[2019].predict(rows[rows["season"] == 2019]))
