import pandas as pd
import pytest

from bucco.models.ml import hitters, peak_decline, pitchers


def test_peak_since_and_decline_use_only_earlier_seasons(monkeypatch):
    s = pd.DataFrame({"season": [2018, 2019, 2021, 2022], "mlbam_id": 1,
                      "pa": [500.0, 400.0, 300.0, 100.0],
                      **{m: [2.0, 3.0, 1.0, 0.0] for m in peak_decline.MEASURES["batter"]}})
    monkeypatch.setattr(peak_decline, "seasons", lambda kind, path=None: s)
    f = peak_decline.features("batter", [2022, 2023]).set_index("season")
    assert f.loc[2022, "pk_ev"] == 3.0 and f.loc[2022, "pks_ev"] == 2    # peak 2019, t-1 2021
    assert f.loc[2022, "pkd1_ev"] == -2.0                                # 2021 minus peak
    assert f.loc[2023, "pkd1_ev"] == -3.0                                # 2022 now the last
    assert f.loc[2023, "pkd2_ev"] == pytest.approx((300 * 1.0 + 100 * 0.0) / 400 - 3.0)
    assert 2024 not in f.index                                           # beyond the data


def test_the_group_is_optional_in_both_families():
    assert "peak_decline" not in hitters.PRODUCTION_EXTRA
    assert "peak_decline" not in pitchers.PRODUCTION_EXTRA
    new = set(peak_decline.names("batter"))
    assert not new & set(hitters.features("PA"))
    assert new <= set(hitters.features("PA", ("peak_decline",)))
    assert new <= set(hitters.features("offense", ("peak_decline",)))
    pit = set(peak_decline.names("pitcher"))
    assert pit <= set(pitchers.features("innings", ("peak_decline",)))
    assert pit <= set(pitchers.features("rate", ("pitch_parts", "peak_decline")))
