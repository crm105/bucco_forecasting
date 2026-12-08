"""Checks for the pitcher depth chart used on raw projection lists."""

import numpy as np
import pandas as pd
import pytest

from bucco.models.depth_chart import (
    SLOT_PA,
    _spread_bench,
    build_pitcher_depth_chart,
    classify_pitcher_role,
)


def test_slot_pa_fills_a_season():
    assert sum(SLOT_PA.values()) == pytest.approx(640 + 8 * 700)


def test_spread_bench_decays_and_respects_capacity():
    out = _spread_bench(100.0, np.array([10.0, 1000.0, 1000.0]), 0.5)
    assert out.sum() == pytest.approx(100.0)
    assert out[0] == pytest.approx(10.0)
    assert out[1] == pytest.approx(2 * out[2])


def test_pitcher_role_uses_projected_starts():
    roles = classify_pitcher_role([30, 15, 14, 0])
    assert list(roles) == ["SP", "SP", "RP", "RP"]
    assert list(classify_pitcher_role([10, 20], min_starts=10)) == ["SP", "SP"]


def _staff(sp=7, rp=12):
    rows = [{"ip": 180, "war": 3.0, "gs": 30} for _ in range(sp)]
    rows += [{"ip": 60, "war": 0.6, "gs": 0} for _ in range(rp)]
    return pd.DataFrame(rows)


def test_pitcher_innings_add_to_the_budget_and_split_by_role():
    out = build_pitcher_depth_chart(_staff(), ip_budget=1500, starter_ip_share=0.57)
    assert out["allocated"].sum() == pytest.approx(1500)
    assert out[out["role"] == "SP"]["allocated"].sum() == pytest.approx(0.57 * 1500)
    assert (out["allocated"] <= out["ip"] + 1e-9).all()


def test_five_best_starters_take_full_slots():
    staff = _staff(sp=7)
    staff.loc[0, "war"] = 6.0
    out = build_pitcher_depth_chart(staff)
    top5 = out[out["role"] == "SP"].sort_values("allocated", ascending=False).head(5)
    assert top5["allocated"].min() == pytest.approx(0.57 * 1500 / 5)
    assert out.loc[0, "allocated"] == pytest.approx(0.57 * 1500 / 5)


def test_thin_staff_falls_short_of_the_budget_instead_of_over_using_pitchers():
    out = build_pitcher_depth_chart(_staff(sp=3, rp=3))
    assert (out["allocated"] <= out["ip"] + 1e-9).all()
    assert out["allocated"].sum() < 1500


def test_negative_war_pitchers_are_left_out():
    staff = _staff()
    staff.loc[8, ["war"]] = -1.0     # a reliever
    out = build_pitcher_depth_chart(staff)
    assert out.loc[8, "allocated"] == 0 and out.loc[8, "role"] == "unused"


# ---- imputing a position from baserunning ---------------------------------------------
