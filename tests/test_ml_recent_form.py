import pandas as pd
import pytest

from bucco.models.ml import pitchers, recent_form


def _pitches(stuff):
    n = len(stuff)
    return pd.DataFrame({"season": 2024, "mlbam_id": 1, "game_date": ["2024-04-01"] * n,
                         "game_pk": 1, "at_bat_number": range(n), "pitch_number": 1,
                         "stuff": stuff})


def test_late_gain_is_positive_and_flat_season_is_zero():
    late = recent_form.season_form(_pitches([0.0] * 500 + [0.02] * 500)).iloc[0]
    assert late["rf_n"] == 1000
    assert late["rf_stuff_hl250"] > 0
    flat = recent_form.season_form(_pitches([0.01] * 800)).iloc[0]
    # same mean, slightly different shrinkage: near zero
    assert flat["rf_stuff_hl250"] == pytest.approx(0.0, abs=0.3)


def test_order_is_by_game_not_by_row():
    p = _pitches([0.02] * 300 + [0.0] * 300)
    p["game_date"] = ["2024-09-01"] * 300 + ["2024-04-01"] * 300     # the good pitches were late
    assert recent_form.season_form(p).iloc[0]["rf_stuff_hl250"] > 0


def test_recent_form_is_an_extra_input_group():
    assert "recent_form" in pitchers.EXTRA
    assert pitchers.extra_names(("recent_form",)) == recent_form.FEATURES
