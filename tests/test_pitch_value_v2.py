import numpy as np
import pandas as pd
import pytest

from bucco.models.ml import pitch_value_v2 as v2


def test_approach_angles_of_a_typical_four_seamer():
    df = pd.DataFrame({"vx0": [6.0], "vy0": [-136.0], "vz0": [-5.0], "ax": [-10.0],
                       "ay": [30.0], "az": [-15.0]})
    vaa, haa = v2.approach_angles(df)
    assert -7.0 < vaa.iloc[0] < -3.0                      # descending a few degrees
    assert abs(haa.iloc[0]) < 5.0
    flat = v2.approach_angles(df.assign(vz0=-2.0))[0].iloc[0]
    assert flat > vaa.iloc[0]                              # less downward: flatter


def test_seam_shifted_wake_is_zero_when_spin_matches_movement_and_mirrors_by_hand():
    # right-hander's four-seamer: up and to the arm side (negative x from the catcher)
    pfx_x, pfx_z = -0.6, 1.3
    tilt = 180 - np.degrees(np.arctan2(pfx_x, pfx_z))
    df = pd.DataFrame({"pfx_x": [pfx_x, pfx_x, -pfx_x], "pfx_z": pfx_z,
                       "spin_axis": [tilt, tilt + 15, 360 - tilt - 15],
                       "p_throws": ["R", "R", "L"]})
    s = v2.seam_shifted_wake(df)
    assert s.iloc[0] == pytest.approx(0.0, abs=1e-9)
    assert s.iloc[1] == pytest.approx(15.0) and s.iloc[2] == pytest.approx(15.0)


def test_add_arsenal_nearest_other_pitch_release_and_spread():
    rows = []
    for pt, speed, hb, ivb, side, n in [("FF", 1.0, 1.0, 1.0, 0.0, 60), ("SL", -1.0, -1.0, -1.0,
                                        0.2, 30), ("CH", 0.0, 1.0, -0.5, 0.0, 10)]:
        rows += [{"season": 2022, "mlbam_id": 1, "pitch_type": pt, "speed": speed, "hb": hb,
                  "ivb": ivb, "rel_side": side + (0.1 if i % 2 else -0.1),
                  "rel_height": 6.0} for i in range(n)]
    out = v2.add_arsenal(pd.DataFrame(rows)).drop_duplicates("pitch_type").set_index("pitch_type")
    assert out.loc["SL", "d_speed"] == pytest.approx(-2.0)
    assert out.loc["SL", "rel_gap_fb"] == pytest.approx(0.2)
    assert out.loc["FF", "near_dist"] == pytest.approx(np.sqrt(1 + 0 + 1.5 ** 2))   # the CH
    assert out.loc["CH", "near_dspeed"] == pytest.approx(-1.0)                      # vs FF
    assert out.loc["FF", "n_types"] == 3 and out.loc["FF", "spread"] > 0
    assert out.loc["FF", "rel_sd"] == pytest.approx(0.1, abs=0.01)


def test_target_takes_out_the_batter():
    df = pd.DataFrame({"type": "S", "rs": [0.1] * 4000 + [-0.1] * 4000, "balls": 0,
                       "strikes": 0, "launch_speed": np.nan, "launch_angle": np.nan,
                       "batter": [1] * 4000 + [2] * 4000, "season": 2022, "home_team": "PIT"})
    y = v2.target(df)
    assert abs(y.iloc[0]) < 0.1 * (v2.BATTER_SHRINK / 4000) + 1e-9   # most of it removed
    assert y.iloc[0] > 0 > y.iloc[-1]                                  # shrunk, not all
