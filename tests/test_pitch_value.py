import numpy as np
import pandas as pd
import pytest

from bucco.extract import savant_pitches
from bucco.models.ml import pitch_value as pv


def pitch(**kw):
    row = {"pitch_type": "FF", "game_year": 2015, "pitcher": 1, "p_throws": "R", "stand": "L",
           "balls": 0, "strikes": 0, "type": "S", "release_speed": 95.0,
           "release_spin_rate": 2300.0, "pfx_x": -0.5, "pfx_z": 1.3, "release_pos_x": -2.0,
           "release_pos_z": 6.0, "release_extension": 6.3, "plate_x": 0.5, "plate_z": 2.5,
           "sz_top": 3.5, "sz_bot": 1.5, "launch_speed": np.nan,
           "launch_angle": np.nan, "delta_run_exp": -0.05}
    return row | kw


def test_prepare_mirrors_arm_side_and_measures_against_the_season():
    raw = pd.DataFrame([
        pitch(), pitch(), pitch(pitch_type="SL", release_speed=85.0, pfx_x=0.2, pfx_z=0.1),
        pitch(pitcher=2, p_throws="L", pfx_x=0.5, release_pos_x=2.0),
        pitch(pitch_type="PO"),                                  # pitchout: dropped
        pitch(game_year=2016, release_speed=99.0), pitch(game_year=2016, release_speed=91.0),
    ])
    df = pv.prepare(raw)
    assert len(df) == 6
    s15 = df[df["season"] == 2015]
    assert s15["speed"].mean() == pytest.approx(0.0) and s15["speed"].std() == pytest.approx(1.0)
    assert df.loc[df["season"] == 2016, "speed"].tolist() == pytest.approx([0.7071, -0.7071],
                                                                           abs=1e-4)
    r = s15[s15["mlbam_id"] == 1]
    ff = r[r["pitch_type"] == "FF"].iloc[0]
    assert s15.loc[s15["mlbam_id"] == 2, "hb"].iloc[0] == pytest.approx(ff["hb"])  # R = L
    sl = r[r["pitch_type"] == "SL"].iloc[0]
    assert sl["d_speed"] == pytest.approx(sl["speed"] - ff["speed"]) and sl["d_speed"] < 0
    assert sl["d_hb"] < 0 and r.loc[r["pitch_type"] == "FF", "d_speed"].eq(0).all()
    assert sl["group"] == "brk" and sl["rs"] == pytest.approx(0.05)
    assert ff["loc_side"] == pytest.approx(-0.5)                # LHB, plate_x +0.5: inside
    assert ff["loc_height"] == pytest.approx(0.5)


def test_target_is_count_neutral_and_charges_batted_balls_their_bin_average():
    raw = pd.DataFrame([
        pitch(type="X", launch_speed=100.0, launch_angle=20.0, delta_run_exp=0.9),
        pitch(type="X", launch_speed=100.5, launch_angle=21.0, delta_run_exp=0.1),
        pitch(balls=3, delta_run_exp=0.3), pitch(balls=3, delta_run_exp=0.1),
    ])
    y = pv.target(pv.prepare(raw))
    assert y.iloc[0] == pytest.approx(y.iloc[1])                # same bin, same charge
    assert y.iloc[2] + y.iloc[3] == pytest.approx(0.0)          # 3-0 mean removed
    assert y.iloc[2] == pytest.approx(-0.1)


def test_pitcher_seasons_per_100_pitches_with_stuff_and_location_parts():
    df = pd.DataFrame({"season": 2015, "mlbam_id": [1, 1, 1, 2],
                       "group": ["fb", "fb", "brk", "off"]})
    pred = pd.DataFrame({"pitching": [0.01, 0.03, -0.02, 0.0],
                         "stuff": [0.0, 0.0, 0.0, 0.01]})
    out = pv.pitcher_seasons(df, pred).set_index("mlbam_id")
    assert out.loc[1, "pv_n"] == 3
    assert out.loc[1, "pv_fb_rv100"] == pytest.approx(2.0)
    assert out.loc[1, "pv_brk_n"] == 1
    assert np.isnan(out.loc[1, "pv_off_rv100"])
    assert out.loc[2, "pv_location_rv100"] == pytest.approx(-1.0)
    assert out.loc[1, "pv_fb_stuff_rv100"] == pytest.approx(0.0)
    assert out.loc[1, "pv_fb_location_rv100"] == pytest.approx(2.0)
    assert out.loc[2, "pv_off_stuff_rv100"] == pytest.approx(1.0)


def test_league_locations_draw_within_group_and_count():
    df = pd.DataFrame({"group": ["fb", "fb", "brk"], "balls": [0.0, 0.0, 3.0],
                       "strikes": [0.0, 0.0, 0.0], "loc_side": [1.0, 2.0, 9.0],
                       "loc_height": [0.1, 0.2, 0.9]})
    for loc in pv.league_locations(df, 5):
        assert set(loc[:2, 0]) <= {1.0, 2.0} and loc[2, 0] == 9.0


def test_parse_day_strips_bom_and_keeps_numbers_numeric():
    text = "﻿pitch_type,release_speed,description\nFF,95.1,ball\nSL,,called_strike\n"
    df = savant_pitches.parse_day(text)
    assert list(df.columns) == ["pitch_type", "release_speed", "description"]
    assert df["release_speed"].dtype == float and df["pitch_type"].iloc[1] == "SL"


def test_features_lag_average_and_shrink_by_target_season():
    g = pd.DataFrame({"season": [2015, 2016], "mlbam_id": 1, "pv_n": [1000, 500],
                      "pv_rv100": [1.0, -0.5], "pv_stuff_rv100": [0.5, 0.5],
                      "pv_location_rv100": [0.5, -1.0]})
    f = pv.features(g).set_index(["season", "mlbam_id"])
    r = f.loc[(2017, 1)]
    assert r["pv1_rv100"] == pytest.approx(-0.5) and r["pv1_n"] == 500
    assert r["pvavg_rv100"] == pytest.approx((1000 - 250) / 1500)
    assert r["pvs_rv100"] == pytest.approx((1000 - 250) / 2000)
    assert f.loc[(2016, 1), "pvst1_rv100"] == pytest.approx(0.5)     # 2016 sees 2015 only
    assert np.isnan(f.loc[(2019, 1), "pv1_rv100"]) and f.loc[(2019, 1), "pvavg_n"] == 500
    assert pv.feature_names(("pvst",)) == ["pv1_n", "pvavg_n", "pvst1_rv100", "pvstavg_rv100",
                                           "pvsts_rv100"]


def test_group_features_shrink_by_the_group_own_pitches():
    g = pd.DataFrame({"season": 2015, "mlbam_id": [1], "pv_n": [1000], "pv_rv100": [0.5],
                      "pv_stuff_rv100": [0.5], "pv_location_rv100": [0.0],
                      "pv_fb_n": [750], "pv_fb_rv100": [1.0], "pv_fb_stuff_rv100": [0.4],
                      "pv_fb_location_rv100": [0.6], "pv_brk_n": [250],
                      "pv_brk_rv100": [-1.0], "pv_brk_stuff_rv100": [-0.5],
                      "pv_brk_location_rv100": [-0.5], "pv_off_n": [np.nan],
                      "pv_off_rv100": [np.nan], "pv_off_stuff_rv100": [np.nan],
                      "pv_off_location_rv100": [np.nan]})
    r = pv.features(g).set_index(["season", "mlbam_id"]).loc[(2016, 1)]
    assert r["pvfbs_rv100"] == pytest.approx(750 / (750 + pv.SHRINK_GROUP))
    assert r["pvstbrks_rv100"] == pytest.approx(-0.5 * 250 / (250 + pv.SHRINK_GROUP))
    assert np.isnan(r["pvoffs_rv100"]) and r["pvoffavg_n"] == 0
    assert set(pv.feature_names(groups=True)) - set(r.index) == set()
