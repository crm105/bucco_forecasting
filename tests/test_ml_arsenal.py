"""Checks for the pitcher arsenal archetype inputs."""

import numpy as np
import pandas as pd
import pytest

from bucco.models.ml import arsenal
from bucco.models.ml import features as fx


def _pitches(seed=0):
    """Two pitch shapes (a fastball and a slow, glove-side breaking ball) for 40 pitchers over
    three seasons; pitcher 0 adds the breaking ball only in the last season."""
    rng = np.random.default_rng(seed)
    rows = []
    for season in (2020, 2021, 2022):
        for pid in range(40):
            arsenal_ = [("ff", 1.0)] if pid == 0 and season < 2022 else [("ff", 0.6), ("sl", 0.4)]
            for pt, use in arsenal_:
                fb = pt == "ff"
                base = [0.8, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0] if fb else \
                       [-1.0, 0.7, -1.4, -0.8, -1.8, -1.9, -1.8]
                rows.append({"season": season, "mlbam_id": pid, "pa": 300, "pitch_type": pt,
                             "usage": use,
                             **dict(zip(arsenal.POINT, np.add(base, rng.normal(0, 0.1, 7))))})
    return pd.DataFrame(rows)


def test_two_shapes_give_a_mix_that_sums_to_one_and_tracks_an_added_pitch():
    p = _pitches()
    gmm = arsenal.fit_mixture(p, k=2)
    lines = arsenal.season_lines(p, gmm)
    mix = lines[["mix_0", "mix_1"]]
    assert np.allclose(mix.sum(axis=1), 1.0)
    one = lines[(lines["mlbam_id"] == 0)].set_index("season")[["mix_0", "mix_1"]]
    assert one.loc[2021].max() > 0.99                       # fastball only
    assert one.loc[2022].min() == pytest.approx(0.4, abs=0.02)
    f = arsenal.features(lines).set_index(["season", "mlbam_id"])
    assert f.loc[(2023, 0), "am_moved"] == pytest.approx(0.4, abs=0.02)
    assert f.loc[(2023, 5), "am_moved"] < 0.02               # same arsenal both seasons
    assert f.loc[(2023, 0), "am1_mix_0"] == pytest.approx(one.loc[2022, "mix_0"])
    assert f.loc[(2023, 0), "am2_mix_0"] == pytest.approx(one.loc[2021, "mix_0"])


def test_shape_is_missing_for_an_archetype_he_does_not_throw():
    p = _pitches()
    lines = arsenal.season_lines(p, arsenal.fit_mixture(p, k=2)).set_index(["season", "mlbam_id"])
    q = lines.loc[(2021, 0), ["qspeed_0", "qspeed_1"]]
    assert q.isna().sum() == 1


def test_stuff_names():
    assert fx.stuff_features() == []
    assert "aravg_brk_dspeed" in fx.stuff_features(("groups",))
    assert "am_moved" in fx.stuff_features(("archetypes",))
    with pytest.raises(ValueError, match="unknown"):
        fx.stuff_features(("spin",))


def test_by_target_uses_only_earlier_seasons(monkeypatch):
    p = _pitches()
    monkeypatch.setattr(arsenal, "load_pitches", lambda path=None: p)
    seen = []
    real = arsenal.fit_mixture

    def spy(pitches, k=None, fit_seasons=None, seed=0):
        seen.append(sorted(fit_seasons))
        return real(pitches, k=2, fit_seasons=fit_seasons)

    monkeypatch.setattr(arsenal, "fit_mixture", spy)
    out = arsenal.by_target([2020, 2021, 2023])
    assert seen == [[2020], [2020, 2021, 2022]]
    assert out[2020].empty and set(arsenal.feature_names()) <= set(out[2020].columns)
    assert out[2023]["season"].max() == 2023
    f = out[2023].set_index(["season", "mlbam_id"])
    assert f.loc[(2023, 0), "am_moved"] == pytest.approx(0.4, abs=0.02)
