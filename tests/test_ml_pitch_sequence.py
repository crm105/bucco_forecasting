import numpy as np
import pandas as pd
import pytest

from bucco.models.ml import pitch_parts as pp
from bucco.models.ml import pitch_sequence as ps


def _pitch(game, ab, n, pitcher, ptype, speed, plate_x=0.0, plate_z=2.5, balls=0, strikes=0,
           **kw):
    row = {"game_pk": game, "at_bat_number": ab, "pitch_number": n, "pitcher": pitcher,
           "balls": balls, "strikes": strikes,
           "pitch_type": ptype, "release_speed": speed, "pfx_x": -0.5, "pfx_z": 1.2,
           "p_throws": "R", "stand": "R", "plate_x": plate_x, "plate_z": plate_z,
           "sz_top": 3.5, "sz_bot": 1.5, "vx0": 5.0, "vy0": -135.0, "vz0": -5.0, "ax": -10.0,
           "ay": 28.0, "az": -15.0, "release_pos_x": -2.0, "release_pos_z": 6.0}
    return row | kw


def _raw():
    rows = [
        _pitch(1, 1, 1, 10, "FF", 95.0),
        _pitch(1, 1, 2, 10, "SL", 86.0, plate_x=0.5, plate_z=1.5, pfx_x=0.3, pfx_z=0.1,
               strikes=1),
        _pitch(1, 1, 3, 10, "FF", 96.0, plate_z=3.0, balls=1, strikes=1),
        _pitch(1, 1, 4, 11, "FF", 97.0, balls=1, strikes=2),   # a new pitcher mid plate appearance
        _pitch(1, 2, 1, 11, "CH", 87.0),           # a new plate appearance
    ]
    return pd.DataFrame(rows).sample(frac=1.0, random_state=3)      # out of order


def test_sequence_setup_against_the_previous_pitch():
    raw = _raw()
    s = ps.sequence(raw)
    assert list(s.columns) == [*ps.SEQUENCE, *ps.PREV_COUNT, *ps.SHAPE]
    assert s.index.equals(raw.index)
    at = {(r.at_bat_number, r.pitch_number): i for i, r in raw.iterrows()}
    first, slider, fb2 = s.loc[at[(1, 1)]], s.loc[at[(1, 2)]], s.loc[at[(1, 3)]]
    # a first pitch has no previous pitch
    assert first["seq_n"] == 0 and first["seq_seen"] == 0
    assert first[["prev_dspeed", "prev_tunnel", "prev_fb", "prev_same"]].isna().all()
    # the slider after a fastball: speed and movement differences, previous group
    assert slider["prev_dspeed"] == pytest.approx(86.0 - 95.0)
    assert slider["prev_dhb"] == pytest.approx((0.3 - -0.5) * 12 * -1.0)   # arm side positive
    assert slider["prev_divb"] == pytest.approx((0.1 - 1.2) * 12)
    assert slider["prev_dside"] == pytest.approx(0.5)
    assert slider["prev_dheight"] == pytest.approx((1.5 - 2.5) / 2.0)
    assert slider["prev_plate"] == pytest.approx(np.hypot(0.5, -1.0) * 12)
    assert (slider["prev_fb"], slider["prev_brk"], slider["prev_same"]) == (1.0, 0.0, 0.0)
    # the second fastball: one fastball seen before it, previous pitch a slider
    assert fb2["seq_n"] == 2 and fb2["seq_seen"] == 1
    assert (fb2["prev_brk"], fb2["prev_same"]) == (1.0, 0.0)
    assert (fb2["prev_balls"], fb2["prev_strikes"]) == (0.0, 1.0)      # the slider's count
    assert np.isnan(first["prev_balls"])
    # another pitcher's pitch does not set up this one; a new plate appearance starts over
    assert s.loc[at[(1, 4)], ["prev_dspeed", "prev_fb", "prev_balls"]].isna().all()
    assert s.loc[at[(2, 1)], "seq_n"] == 0
    assert np.isnan(s.loc[at[(2, 1)], "prev_dspeed"])


def test_tunnel_position_runs_the_trajectory_back_from_the_plate():
    raw = pd.DataFrame([_pitch(1, 1, 1, 10, "FF", 95.0)])
    x0, z0 = ps.tunnel_position(raw, tau=0.0)
    assert x0.iloc[0] == pytest.approx(0.0) and z0.iloc[0] == pytest.approx(2.5)
    # straight, constant-speed flight: position moves back along the velocity
    flat = raw.assign(ax=0.0, ay=1e-9, az=0.0, vx0=6.0, vz0=-3.0)
    x, z = ps.tunnel_position(flat, tau=0.1)
    assert x.iloc[0] == pytest.approx(-0.6, abs=1e-6)
    assert z.iloc[0] == pytest.approx(2.5 + 0.3, abs=1e-6)


def test_donors_stay_in_their_stratum():
    df = pd.DataFrame({"group": ["fb", "fb", "brk", "brk", "fb"],
                       "balls": [0, 0, 0, 1, 1], "strikes": [0, 0, 0, 0, 0]})
    for pick in ps.donors(df, ["group", "balls", "strikes"], draws=5, seed=0):
        key = df[["group", "balls", "strikes"]].to_numpy()
        assert (key[pick] == key).all()
    # a stratum of one draws itself
    assert all(p[2] == 2 and p[3] == 3 and p[4] == 4
               for p in ps.donors(df, ["group", "balls", "strikes"], 3, 1))


def test_pitcher_seasons_decomposition_adds_up():
    rng = np.random.default_rng(0)
    n = 40
    p = pd.DataFrame({"season": 2024, "mlbam_id": np.repeat([1, 2], n // 2),
                      **{c: rng.normal(0, 0.01, n) for c in ps.VALUES},
                      **{c: rng.uniform(0, 1, n) for c in ("sw", "wh", "cs", "q")}})
    g = ps.pitcher_seasons(p)
    assert list(g.columns) == ["season", "mlbam_id", "n", *ps.GRADES]
    total = g["stuff"] + g["location"] + g["sequencing"]
    assert np.allclose(total, g["pitching"])
    mine = p[p["mlbam_id"] == 1]
    row = g[g["mlbam_id"] == 1].iloc[0]
    assert row["ordering"] == pytest.approx(100 * (mine["pitching"] - mine["own_order"]).mean())


def test_features_shrink_last_season_and_three_season_average():
    g = pd.DataFrame({"season": [2022, 2023, 2023], "mlbam_id": [1, 1, 2],
                      "n": [300.0, 600.0, 600.0],
                      **{c: [1.0, 2.0, -2.0] for c in ps.GRADES}})
    f = ps.features(g).set_index(["season", "mlbam_id"])
    assert list(f.columns) == ps.FEATURES
    # 2023 is centered on its pitch-weighted mean (0); 2024 reads 2023 shrunk by SHRINK pitches
    assert f.loc[(2024, 1), "seql_sequencing"] == pytest.approx(2.0 * 600 / (600 + pp.SHRINK))
    # three-season average over 2022 (centered: its own mean is 1, so 0) and 2023
    assert f.loc[(2024, 1), "seqa_n"] == 900
    assert f.loc[(2024, 1), "seqa_stuff"] == pytest.approx(2.0 * 600 / (900 + pp.SHRINK))


def test_setup_from_shapes_matches_the_sequence():
    raw = _raw()
    s = ps.sequence(raw)
    at = {(r.at_bat_number, r.pitch_number): i for i, r in raw.iterrows()}
    cur, prev = s.loc[[at[(1, 2)]], ps.SHAPE], s.loc[[at[(1, 1)]], ps.SHAPE]
    again = ps.setup(cur.to_numpy(), prev.to_numpy())
    assert np.allclose(again[0], s.loc[at[(1, 2)], ps.SETUP].to_numpy(dtype=float))
    # missing previous type: the same-type flag is unknown, not "different"
    prev = prev.assign(a_type=np.nan, a_group=np.nan)
    out = ps.setup(cur.to_numpy(), prev.to_numpy())
    assert np.isnan(out[0, ps.SETUP.index("prev_same")])
    assert np.isnan(out[0, ps.SETUP.index("prev_fb")])


def test_own_donors_come_from_his_pitches_at_the_previous_count():
    df = pd.DataFrame({"mlbam_id": [1, 1, 1, 1, 2, 2], "stand": ["R", "R", "L", "R", "R", "R"],
                       "balls": [0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
                       "strikes": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                       "prev_balls": [np.nan, 0.0, np.nan, 0.0, np.nan, 0.0],
                       "prev_strikes": [np.nan, 0.0, np.nan, 1.0, np.nan, 0.0]})
    for pick in ps.own_donors(df, draws=4, seed=0):
        assert pick[0] == -1 and pick[2] == -1 and pick[4] == -1     # first pitches
        assert pick[1] == 0         # his 0-0 pitch to a right-handed batter (not the lefty's)
        assert pick[3] == 1         # his 0-1 pitch
        assert pick[5] == 4         # pitcher 2's own 0-0 pitch
