"""Player value helpers: park fit runs, external defense and Statcast fielding."""

import numpy as np
import pandas as pd
import pytest

from bucco.models import player_value as pv

LEAGUE = pd.DataFrame({
    "season": [2022, 2023, 2024],
    "runs_per_win": [9.5, 10.0, 99.0],              # 2024 must never be used for a 2024 target
    "batting_replacement_runs_per_pa": [0.03, 0.02, 9.0],
    "pitching_replacement_runs_per_ip": [0.10, 0.12, 9.0],
    "sp_replacement_runs_per_ip": [0.14, 0.16, 9.0],
    "rp_replacement_runs_per_ip": [0.04, 0.05, 9.0],
    "runs_per_pa": [0.12, 0.12, 9.0],
    "era": [4.0, 4.2, 99.0],
})


def _fit_setup():
    league = pd.DataFrame({"season": [2026], "woba_scale": [1.2], "runs_per_win": [10.0],
                           "w_single": [0.9], "w_double": [1.25], "w_triple": [1.6],
                           "w_hr": [2.0], "w_ubb": [0.7], "w_hbp": [0.72]})
    profiles = pd.DataFrame({
        "season": 2027, "mlbam_id": [1, 2], "left_share": [0.0, 0.0],
        "rate_singles": [0.12, 0.17], "rate_doubles": [0.04, 0.06], "rate_triples": [0.0, 0.01],
        "rate_hr": [0.06, 0.01], "rate_ubb": [0.1, 0.07], "rate_hbp": [0.01, 0.01]})
    parks = pd.DataFrame({"season": 2027, "team_id": 147, "side": ["L", "R"],
                          "pf_singles": 1.0, "pf_doubles": 1.0, "pf_triples": 1.0,
                          "pf_hr": 1.2, "pf_ubb": 1.0, "pf_hbp": 1.0})
    rows = pd.DataFrame({"season": 2027, "mlbam_id": [1, 2], "team_id": 147, "pa": [600.0, 600.0],
                         "off_runs": [10.0, 0.0], "war": [3.0, 2.0]})
    return rows, profiles, parks, league


def test_a_power_hitter_gains_in_a_home_run_park():
    rows, profiles, parks, league = _fit_setup()
    runs = pv.park_runs_per_pa(rows, profiles, parks, league)
    assert runs.iloc[0] == pytest.approx(0.06 * 0.1 * 2.0 / 1.2)     # half the 20%, run value


def test_a_team_without_park_factors_is_neutral():
    rows, profiles, parks, league = _fit_setup()
    runs = pv.park_runs_per_pa(rows.assign(team_id=999), profiles, parks, league)
    assert list(runs) == [0.0, 0.0]


def _projected(**over):
    row = {"season": 2024, "mlbam_id": 1, "pa": 600.0, "def_runs": -6.0, "fld_runs": 0.0,
           "war": 2.0}
    return pd.DataFrame([row | over])


def test_external_def_replaces_the_positional_rate_and_counts_the_rest_as_fielding():
    rates = pd.DataFrame({"season": [2024], "mlbam_id": [1], "def_rate": [4.0 / 600]})
    out = pv.apply_external_def(_projected(), rates, LEAGUE).iloc[0]
    assert out["def_runs"] == pytest.approx(4.0)
    assert out["fld_runs"] == pytest.approx(10.0)
    assert out["war"] == pytest.approx(2.0 + 10.0 / 10.0)    # runs per win of the season before


def test_a_batter_without_an_external_def_keeps_his_own():
    rates = pd.DataFrame({"season": [2023], "mlbam_id": [1], "def_rate": [0.05]})  # wrong season
    out = pv.apply_external_def(_projected(), rates, LEAGUE).iloc[0]
    assert (out["def_runs"], out["fld_runs"], out["war"]) == (-6.0, 0.0, 2.0)


def test_statcast_fielding_replaces_the_borrowed_part_and_moves_def_and_war():
    batters = pd.DataFrame({"season": [2024, 2024, 2024], "mlbam_id": [1, 2, 3],
                            "pa": [600.0, 300.0, 400.0], "def_runs": [5.0, -2.0, 3.0],
                            "fld_runs": [3.0, np.nan, 1.0], "war": [3.0, 1.0, 2.0],
                            "has_position": [True, False, True]})
    league = pd.DataFrame({"season": [2023], "runs_per_win": [10.0], "runs_per_pa": [0.12],
                           "era": [4.2], "batting_replacement_runs_per_pa": [0.03],
                           "pitching_replacement_runs_per_ip": [0.1],
                           "sp_replacement_runs_per_ip": [0.12],
                           "rp_replacement_runs_per_ip": [0.08]})
    rates = pd.DataFrame({"season": [2024, 2024], "mlbam_id": [1, 2], "fld_rate": [0.01, 0.02]})
    out = pv.apply_fielding_rates(batters, rates, league).set_index("mlbam_id")
    assert out.loc[1, ["fld_runs", "def_runs", "war"]].tolist() == pytest.approx([6.0, 8.0, 3.3])
    assert out.loc[2, "def_runs"] == -2.0 and np.isnan(out.loc[2, "fld_runs"])   # no position
    assert out.loc[3, ["fld_runs", "def_runs", "war"]].tolist() == [1.0, 3.0, 2.0]  # no rate


def test_drs_blend_moves_non_catchers_halfway_and_leaves_catchers_alone():
    batters = pd.DataFrame({"season": [2024] * 4, "mlbam_id": [1, 2, 3, 4],
                            "pa": [600.0, 500.0, 300.0, 400.0], "def_runs": [5.0, 4.0, -2.0, 3.0],
                            "fld_runs": [6.0, 4.0, np.nan, 1.0], "war": [3.0, 2.5, 1.0, 2.0]})
    rates = pd.DataFrame({"season": [2024] * 3, "mlbam_id": [1, 2, 3],
                          "drs_rate": [-0.01, 0.02, 0.05], "is_catcher": [False, True, False]})
    out = pv.apply_drs_blend(batters, rates, LEAGUE, weight=0.5).set_index("mlbam_id")
    # 0.5 x 6 + 0.5 x (-0.01 x 600) = 0: fielding -6, Def -6, WAR -0.6 at 2023's 10 runs a win
    assert out.loc[1, ["fld_runs", "def_runs", "war"]].tolist() == pytest.approx([0.0, -1.0, 2.4])
    assert out.loc[2, ["fld_runs", "def_runs", "war"]].tolist() == [4.0, 4.0, 2.5]    # catcher
    assert np.isnan(out.loc[3, "fld_runs"]) and out.loc[3, "def_runs"] == -2.0         # no position
    assert out.loc[4, ["fld_runs", "def_runs", "war"]].tolist() == [1.0, 3.0, 2.0]    # no DRS


def test_play_outfield_replaces_the_outfield_share_of_fielding():
    batters = pd.DataFrame({"season": [2024] * 4, "mlbam_id": [1, 2, 3, 4],
                            "pa": [600.0, 500.0, 500.0, 400.0], "def_runs": [5.0, 4.0, 2.0, 3.0],
                            "fld_runs": [6.0, 4.0, 2.0, 1.0], "war": [3.0, 2.5, 2.0, 2.0]})
    rates = pd.DataFrame({"season": [2024] * 3, "mlbam_id": [1, 2, 3],
                          "play_rate": [0.02, 0.02, 0.02], "of_share": [0.5, 1.0, 0.0],
                          "is_catcher": [False, True, False]})
    out = pv.apply_play_outfield(batters, rates, LEAGUE).set_index("mlbam_id")
    # 0.5 x 6 + 0.5 x (0.02 x 600) = 9: fielding +3, Def +3, WAR +0.3 at 2023's 10 runs a win
    assert out.loc[1, ["fld_runs", "def_runs", "war"]].tolist() == pytest.approx([9.0, 8.0, 3.3])
    assert out.loc[2, ["fld_runs", "def_runs", "war"]].tolist() == [4.0, 4.0, 2.5]    # catcher
    assert out.loc[3, ["fld_runs", "def_runs", "war"]].tolist() == [2.0, 2.0, 2.0]    # infielder
    assert out.loc[4, ["fld_runs", "def_runs", "war"]].tolist() == [1.0, 3.0, 2.0]    # no plays
