import numpy as np
import pandas as pd

from bucco.models.ml import core


def _rows(n):
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    return pd.DataFrame({"season": 2020, "x": x, "y": x + rng.normal(size=n), "vol": 1.0})


def test_early_stopping_off_runs_every_iteration_above_10000_rows():
    rows = _rows(12_000)
    params = {"max_leaf_nodes": 4, "min_samples_leaf": 40, "max_iter": 150}
    auto = core.fit(rows, ["x"], params, 2021)
    off = core.fit(rows, ["x"], params, 2021, early_stopping=False)
    assert auto.model.n_iter_ < 150               # sklearn stops early by itself above 10,000
    assert off.model.n_iter_ == 150
