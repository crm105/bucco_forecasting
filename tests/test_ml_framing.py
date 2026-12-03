import pandas as pd
import pytest

from bucco.models.ml import framing, pitchers


def test_team_actual_is_innings_weighted_runs_per_9():
    frame = pd.DataFrame({"season": 2020, "mlbam_id": [1, 2], "framing_runs": [9.0, -3.0],
                          "outs_c": [2700.0, 900.0]})
    caught = pd.DataFrame({"season": 2020, "team_id": 10, "mlbam_id": [1, 2],
                           "innings": [900.0, 300.0]})
    t = framing.team_actual(frame, caught).iloc[0]
    assert t["fr9"] == pytest.approx((0.75 * 9 / 2700 + 0.25 * -3 / 900) * 27)


def test_team_upcoming_uses_only_seasons_before_and_the_preseason_roster():
    frame = pd.DataFrame({"season": [2018, 2019, 2020], "mlbam_id": 1,
                          "framing_runs": [10.0, 10.0, 99.0], "outs_c": [3000.0] * 3})
    caught = pd.DataFrame({"season": [2018, 2019, 2020], "team_id": 10, "mlbam_id": 1,
                           "innings": [1000.0] * 3})
    rosters = pd.DataFrame({"season": [2020, 2020], "team_id": 10, "mlbam_id": [1, 7]})
    t = framing.team_upcoming(frame, caught, rosters).iloc[0]
    assert t["season"] == 2020
    assert t["fr_team9"] == pytest.approx(20 / (6000 + framing.SHRINK_OUTS) * 27)  # not 2020's


def test_extra_inputs_are_named_and_checked():
    assert pitchers.extra_names(("framing",)) == framing.FEATURES
    assert pitchers.features("rate", extra=("framing",))[-3:] == framing.FEATURES
    with pytest.raises(ValueError):
        pitchers.extra_names(("nope",))
