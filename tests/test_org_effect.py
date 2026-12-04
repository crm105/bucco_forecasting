import pandas as pd
import pytest

from bucco.models import org_effect


def test_team_error_is_centered_runs_per_9_with_unprojected_at_zero():
    rates = pd.DataFrame({"season": 2015, "mlbam_id": [1, 2], "ml_runs9": [0.0, 0.0]})
    pitched = pd.DataFrame({"season": 2015, "team_id": [10, 10, 20], "mlbam_id": [1, 3, 2],
                            "ip": [90.0, 10.0, 100.0], "runs": [10.0, 0.0, 0.0]})
    e = org_effect.team_error(rates, pitched).set_index("team_id")["e9"]
    assert e[10] == pytest.approx(10 / 100 * 9 / 2)
    assert e[20] == pytest.approx(-10 / 100 * 9 / 2)


def test_slopes_are_walk_forward_need_min_pairs_and_skip_2020():
    rows = []
    for s in (2016, 2017, 2018, 2019, 2021, 2022):
        rows += [{"season": s, "team_id": 1, "e9": 1.0}, {"season": s, "team_id": 2, "e9": -1.0}]
    err = pd.DataFrame(rows)
    b = org_effect.slopes(err, [2018, 2019, 2021, 2022])
    assert b[2018] == 0.0 and b[2019] == 0.0          # pairs 2017, 2018: fewer than 3
    assert b[2021] == pytest.approx(1.0)              # pairs 2017-2019
    assert b[2022] == pytest.approx(1.0)              # 2021 pairs with 2019


def test_apply_credits_every_inning_and_team_totals():
    table = pd.DataFrame({"season": 2022, "team_id": [1, 2], "war_per_ip": [0.01, -0.01]})
    pitching = pd.DataFrame({"team_id": [1, 1, 2], "mlbam_id": [5, -1, 6],
                             "ip": [100.0, 50.0, 150.0], "war": [1.0, 0.0, 2.0]})
    out, team = org_effect.apply(pitching, pd.Series({1: 1.0, 2: 2.0}), table, 2022)
    assert out["war"].tolist() == pytest.approx([2.0, 0.5, 0.5])
    assert team.to_dict() == pytest.approx({1: 2.5, 2: 0.5})
