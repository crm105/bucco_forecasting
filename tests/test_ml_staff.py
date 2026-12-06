import pandas as pd
import pytest

from bucco.models.ml import pitchers, staff


def test_org_error_is_last_full_seasons_innings_weighted_error_centered():
    pitched = pd.DataFrame({"season": [2019, 2019, 2019, 2020], "team_id": [1, 1, 2, 1],
                            "mlbam_id": [10, 11, 12, 10], "ip": [90.0, 10.0, 100.0, 30.0],
                            "runs": [10.0, 0.0, 0.0, 99.0]})
    pred = pd.DataFrame({"season": [2019, 2019, 2019, 2020], "mlbam_id": [10, 11, 12, 10],
                         "ml_runs9": [0.0, 0.0, 0.0, 0.0]})
    t = staff.org_error(pitched, pred).set_index("team_id")
    assert set(t["season"]) == {2021}                  # 2020 skipped, as source and target
    assert t.loc[1, "org_err9"] == pytest.approx(10 / 100 * 9 / 2)
    assert t.loc[2, "org_err9"] == pytest.approx(-10 / 100 * 9 / 2)


def test_staff_rate_leaves_the_pitcher_out_and_weights_teammates():
    od = pd.DataFrame({"season": 2022, "mlbam_id": [1, 2, 3, 4], "od_team_id": [5, 5, 5, 6],
                       "on_od_40": True, "w": [100.0, 300.0, 100.0, 50.0]})
    pred = pd.DataFrame({"season": 2022, "mlbam_id": [1, 2, 3, 4],
                         "ml_runs9": [1.0, 0.0, -1.0, 0.0]})
    s = staff.staff_rate(od, pred).set_index("mlbam_id")["staff9"]
    raw = {1: (0 * 300 - 1 * 100) / 400, 2: 0.0, 3: (1 * 100) / 400}
    assert pd.isna(s[4])                               # no teammates
    mean = sum(raw.values()) / 3
    for k, v in raw.items():
        assert s[k] == pytest.approx(v - mean)


def test_team_move_codes():
    od = pd.DataFrame({"season": 2022, "mlbam_id": [1, 2, 3], "od_team_id": [5, 5, 5]})
    pitched = pd.DataFrame({"season": 2021, "team_id": [5, 7, 5], "mlbam_id": [1, 2, 2],
                            "ip": [50.0, 40.0, 10.0], "runs": 0.0})
    m = staff.team_move(od, pitched).set_index("mlbam_id")["team_move"]
    assert m.to_dict() == {1: 0.0, 2: 1.0, 3: 2.0}


def test_staff_groups_are_extra_inputs():
    assert pitchers.extra_names(("org_error", "staff")) == ["org_err9", "team_move", "staff9"]
    assert pitchers.features("rate", extra=("staff",))[-2:] == ["staff9", "team_move"]


def test_staff_rate_named_column_and_staff_ip_group():
    od = pd.DataFrame({"season": 2022, "mlbam_id": [1, 2], "od_team_id": 5, "on_od_40": True,
                       "w": [0.0, 60.0]})
    pred = pd.DataFrame({"season": 2022, "mlbam_id": [1, 2], "ml_runs9": [1.0, -1.0]})
    s = staff.staff_rate(od, pred, "staff_ip9").set_index("mlbam_id")["staff_ip9"]
    assert pd.isna(s[2])                               # only teammate has no projected innings
    assert s[1] == pytest.approx(0.0)                  # -1, centered on the season's one value
    assert pitchers.extra_names(("org_error", "staff_ip")) == ["org_err9", "team_move",
                                                               "staff_ip9"]


def test_groups_of_reads_a_fitted_models_inputs():
    assert staff.groups_of(["age", "org_err9", "team_move", "staff_ip9"]) == ["org_error",
                                                                              "staff_ip"]
    assert staff.groups_of(["age", "team_move"]) == []
    assert pitchers.PRODUCTION_EXTRA == ("org_error", "staff_ip", "recent_form", "pitch_parts")
