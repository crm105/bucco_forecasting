"""Team-error carryover: learns a share of persistent team errors, never from the future."""

from datetime import date
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from bucco.models.base import forecast_frame
from bucco.models.carryover import CarryoverModel

SEASONS = range(2010, 2022)
TEAMS = list(range(1, 11))
rng = np.random.default_rng(3)
# Each team has a lasting edge the base model never sees, plus yearly noise.
EDGE = dict(zip(TEAMS, rng.normal(0, 0.03, len(TEAMS)), strict=True))
TRUTH = {(s, t): 0.5 + EDGE[t] + rng.normal(0, 0.02) for s in SEASONS for t in TEAMS}


class BlindBase:
    """Forecasts 0.5 + (truth - edge): right about everything except each team's lasting edge."""

    seen: ClassVar[list] = []
    seasons: ClassVar[set] = set(SEASONS)
    name = "blind"

    def fit(self, history):
        BlindBase.seen.append(int(history["season"].max()) if len(history) else None)

    def predict(self, season, as_of, features):
        mean = [TRUTH[(season, t)] - EDGE[t] for t in features["team_id"]]
        mean = pd.Series(mean) - np.mean(mean) + 0.5
        return forecast_frame(features, mean, 0.06)


def _history(last):
    return pd.DataFrame([{"season": s, "team_id": t, "win_pct": TRUTH[(s, t)],
                          "games_played": 162} for s in SEASONS if s <= last for t in TEAMS])


def _feats(season):
    return pd.DataFrame({"season": season, "team_id": TEAMS})


def test_a_lasting_team_edge_is_partly_carried_forward_and_helps():
    model = CarryoverModel(BlindBase, years=2)
    model.fit(_history(2020))
    assert 0.3 < model.share <= 1.0
    out = model.predict(2021, date(2021, 4, 1), _feats(2021))["mean_win_pct"].to_numpy()
    base = BlindBase().predict(2021, None, _feats(2021))["mean_win_pct"].to_numpy()
    truth = np.array([TRUTH[(2021, t)] for t in TEAMS])
    assert np.mean((truth - out) ** 2) < np.mean((truth - base) ** 2)


def test_league_total_is_unchanged():
    model = CarryoverModel(BlindBase)
    model.fit(_history(2020))
    out = model.predict(2021, None, _feats(2021))["mean_win_pct"]
    base = BlindBase().predict(2021, None, _feats(2021))["mean_win_pct"]
    assert out.sum() == pytest.approx(base.sum())


def test_never_fitted_on_the_target_season_or_later():
    BlindBase.seen = []
    CarryoverModel(BlindBase).fit(_history(2016))
    assert max(s for s in BlindBase.seen if s is not None) <= 2016


def test_too_little_history_means_no_nudge():
    model = CarryoverModel(BlindBase)
    model.fit(_history(2012))
    assert model.share == 0.0
    out = model.predict(2013, None, _feats(2013))["mean_win_pct"]
    base = BlindBase().predict(2013, None, _feats(2013))["mean_win_pct"]
    assert list(out) == pytest.approx(list(base))
