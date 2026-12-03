import pandas as pd
import pytest

from bucco.models import depth_credit as dc


def test_slopes_use_earlier_seasons_only_and_are_floored_at_zero():
    q = pd.DataFrame({"season": [2015, 2015, 2016, 2016, 2017, 2017, 2018, 2018],
                      "team_id": [1, 2] * 4, "q": [0.01, -0.01] * 4})
    fill = q.drop(columns="q").assign(fill_ip=100.0, fill_rate=[0.02, -0.02, 0.02, -0.02, 0.02, -0.02,
                                              -0.5, 0.5])
    b = dc.slopes(q, fill, [2017, 2018, 2019])
    assert b[2017] == 0.0                          # only two seasons before
    assert b[2018] == pytest.approx(2.0)           # 2015-17, not 2018's opposite sign
    assert b[2019] == 0.0                          # 2018 pulls it negative: floored


def test_apply_credits_only_the_placeholder():
    pitching = pd.DataFrame({"team_id": [1, 1, 2], "mlbam_id": [-1, 7, -1],
                             "ip": [200.0, 100.0, 100.0], "war": [0.0, 2.0, 0.0]})
    table = pd.DataFrame({"season": 2020, "team_id": [1, 2], "war_per_ip": [0.005, -0.002]})
    team = pd.Series({1: 2.0, 2: 0.0})
    out, pit = dc.apply(pitching, team, table, 2020)
    assert out["war"].tolist() == pytest.approx([1.0, 2.0, -0.2])
    assert pit.to_dict() == pytest.approx({1: 3.0, 2: -0.2})
