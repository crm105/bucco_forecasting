import pandas as pd
import pytest

from bucco.models.ml.steamer_blend import blend


def test_blend_level_matches_steamer_and_averages_where_both_project():
    preds = pd.DataFrame({"season": [2025, 2025, 2025], "mlbam_id": [1, 2, 3],
                          "ml_off600": [10.0, -10.0, 4.0], "ml_pa": [600.0, 600.0, 300.0]})
    # Steamer's level is 5 runs higher than ours on the shared players; player 3 unprojected
    steamer = pd.DataFrame({"season": [2025, 2025], "mlbam_id": [1, 2],
                            "value": [25.0, -5.0], "vol": [500.0, 500.0]})
    out = blend(preds, "ml_off600", steamer).set_index("mlbam_id")["ml_off600"]
    # shift = mean(ours - steamer) = mean(-15, -5) = -10; Steamer on our scale: 15, -15
    assert out[1] == pytest.approx(12.5)
    assert out[2] == pytest.approx(-12.5)
    assert out[3] == pytest.approx(4.0)          # no Steamer: unchanged


def test_blend_keeps_columns_and_rows():
    preds = pd.DataFrame({"season": [2025], "mlbam_id": [1], "ml_runs9": [0.3], "ml_ip": [60.0]})
    out = blend(preds, "ml_runs9", pd.DataFrame(columns=["season", "mlbam_id", "value", "vol"]))
    assert list(out.columns) == list(preds.columns)
    assert out["ml_runs9"].iloc[0] == pytest.approx(0.3)


def test_blend_uses_a_given_shift():
    preds = pd.DataFrame({"season": [2027], "mlbam_id": [9], "ml_off600": [0.0]})
    steamer = pd.DataFrame({"season": [2027], "mlbam_id": [9], "value": [10.0], "vol": [400.0]})
    shift = pd.Series({2027: -4.0})
    out = blend(preds, "ml_off600", steamer, shift=shift)
    assert out["ml_off600"].iloc[0] == pytest.approx(3.0)    # 0.5 x 0 + 0.5 x (10 - 4)
