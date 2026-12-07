"""Injured-list model inputs: the pruned selection, kind-of-injury history and pitch load."""

import numpy as np
import pandas as pd
import pytest

from bucco.models.ml import injuries as il
from bucco.models.ml import injury_history as ih
from bucco.models.ml import pitch_load as pl


def test_pruned_keeps_injury_workload_and_velocity_and_drops_rates():
    full = ["age", "season", "y1_il_days", "tot3_il_days", "y2_on_60_day", "od_il_60",
            "y1_ip", "tot2_mlb_gs", "avg3_gs_share", "y1_k700", "avg2_bb700", "s600e_fip700",
            "rel200e", "sc1_fb_speed", "scd_fb_speed", "sc1_xwoba", "scs150_fb_speed",
            "ml_runs9", "ctx_q"]
    kept = il.select_features("pitcher", full, ("pruned",))
    assert kept == ["age", "season", "y1_il_days", "tot3_il_days", "y2_on_60_day", "od_il_60",
                    "y1_ip", "tot2_mlb_gs", "avg3_gs_share", "sc1_fb_speed", "scd_fb_speed",
                    "ml_runs9", "ctx_q"]
    assert il.select_features("pitcher", full, ("full",)) == full
    assert il.select_features("pitcher", full) == \
        il.select_features("pitcher", full, il.PRODUCTION_INPUTS)
    assert il.select_features("pitcher", full, ("full", "types"))[-len(ih.FEATURES):] \
        == ih.FEATURES
    with pytest.raises(ValueError):
        il.select_features("pitcher", full, ("types",))
    with pytest.raises(ValueError):
        il.select_features("pitcher", full, ("full", "pruned"))


def _stints(rows):
    cols = ["season", "mlbam_id", "placed_on", "start_day", "end_day", "clip_start",
            "clip_end", "injury", "body_group", "severe", "traumatic_text"]
    s = pd.DataFrame(rows, columns=cols)
    s["episode_end"] = s["end_day"]
    for c in ("placed_on", "start_day", "end_day", "clip_start", "clip_end", "episode_end"):
        s[c] = pd.to_datetime(s[c])
    return s


OD = pd.Series(pd.to_datetime(["2014-03-31", "2015-04-05", "2016-04-03"]),
               index=[2014, 2015, 2016])


def test_episodes_merge_relistings_and_link_hit_by_pitch():
    s = _stints([
        # one episode: a 10-day placement, then the same stint relisted (2021-style)
        (2014, 1, "2014-05-01", "2014-05-01", "2014-07-01", "2014-05-01", "2014-06-30",
         None, "other", False, False),
        (2014, 1, "2014-05-20", "2014-05-20", "2014-07-01", "2014-05-20", "2014-06-30",
         "Right elbow surgery.", "elbow", True, False),
        # never activated: open, but separate from a later open stint
        (2015, 1, "2015-06-01", "2015-06-01", "2100-01-01", "2015-06-01", "2015-10-04",
         "Left hand fracture.", "hand", True, True),
        (2014, 2, "2014-06-03", "2014-06-02", "2014-06-20", "2014-06-02", "2014-06-19",
         "Left wrist sprain.", "hand", False, False),
        (2014, 3, "2014-06-03", "2014-06-02", "2014-06-20", "2014-06-02", "2014-06-19",
         "Left hamstring strain.", "leg_soft", False, False),
    ])
    hbp = pd.DataFrame({"mlbam_id": [2, 3], "game_date": pd.to_datetime(["2014-06-01"] * 2)})
    e = ih.episodes(s, hbp).set_index("mlbam_id")
    one = e.loc[[1]].sort_values("season")
    assert len(one) == 2
    assert one.iloc[0]["body_group"] == "elbow" and one.iloc[0]["severe"]
    assert one.iloc[0]["start_day"] == pd.Timestamp("2014-05-01")
    assert e.loc[2, "hbp"] and e.loc[2, "traumatic"]
    assert not e.loc[3, "hbp"]                      # a hamstring after a hit-by-pitch: no link


def test_history_uses_only_what_is_known_on_opening_day():
    s = _stints([
        (2014, 1, "2014-05-01", "2014-05-01", "2014-07-01", "2014-05-01", "2014-06-30",
         "Tommy John surgery.", "elbow", True, False),
        # placed in spring 2016 and still out on Opening Day
        (2016, 1, "2016-03-25", "2016-03-25", "2016-05-01", "2016-04-03", "2016-04-30",
         "Right shoulder inflammation.", "shoulder", False, False),
        # placed after Opening Day 2016: unknown for the 2016 inputs
        (2016, 2, "2016-06-01", "2016-06-01", "2016-07-01", "2016-06-01", "2016-06-30",
         "Left knee sprain.", "leg_joint", False, False),
    ])
    f = ih.build(s, OD, pd.DataFrame(columns=["mlbam_id", "game_date"]), [2015, 2016])
    f = f.set_index(["season", "mlbam_id"])
    assert f.loc[(2015, 1), "ih_elbow_d1"] == 61
    assert f.loc[(2016, 1), "ih_elbow_d1"] == 0 and f.loc[(2016, 1), "ih_elbow_d3"] == 61
    assert f.loc[(2015, 1), "ih_since_ucl"] == 1 and f.loc[(2016, 1), "ih_since_ucl"] == 2
    assert f.loc[(2015, 1), "ih_severe2"] == 1
    assert f.loc[(2016, 1), "ih_od_shoulder"] == 1 and f.loc[(2015, 1), "ih_od_shoulder"] == 0
    assert (2016, 2) not in f.index
    assert f.loc[(2016, 1), "ih_traumatic4"] == 0
    rows = pd.DataFrame({"season": [2016], "mlbam_id": [9]}).merge(
        f.reset_index(), on=["season", "mlbam_id"], how="left")
    rows = ih.with_defaults(rows)
    assert rows["ih_elbow_d1"].iloc[0] == 0 and np.isnan(rows["ih_since_ucl"].iloc[0])


def _game(game_pk, date, starter, reliever, n_start, n_relief, velo_start, rest=4):
    rows = []
    for k in range(n_start):
        rows.append((game_pk, date, starter, "Top", k // 4 + 1, k % 4 + 1,
                     velo_start - (1.0 if k >= 75 else 0.0), rest))
    for k in range(n_relief):
        rows.append((game_pk, date, reliever, "Top", 1000 + k // 4, k % 4 + 1, 97.0, 1))
    return rows


def test_pitcher_load_finds_starts_rest_and_velocity_fade():
    rows = []
    for i in range(20):
        date = pd.Timestamp("2024-04-01") + pd.Timedelta(days=5 * i)
        velo = 95.0 if i < 10 else 93.0
        rows += _game(i, date, 1, 2, 100, 31, velo)
    p = pd.DataFrame(rows, columns=["game_pk", "game_date", "pitcher", "inning_topbot",
                                    "at_bat_number", "pitch_number", "release_speed",
                                    "pitcher_days_since_prev_game"])
    p = p.assign(pitch_type="FF", release_pos_z=6.0, arm_angle=np.nan, zone=5.0,
                 plate_x=0.0, plate_z=2.5, stand="R", description="ball", events=None,
                 batter=9, fielder_2=8, bat_speed=np.nan)
    p = p.sort_values(["game_pk", "at_bat_number", "pitch_number"]).reset_index(drop=True)
    x = pl.pitcher_season(p).set_index("mlbam_id")
    assert x.loc[1, "pl_start_mean"] == 100 and x.loc[1, "pl_starts_105"] == 0
    assert np.isnan(x.loc[2, "pl_start_mean"])
    assert x.loc[2, "pl_b2b"] == 20 and x.loc[2, "pl_long_relief"] == 20
    assert x.loc[1, "pl_fb_ingame"] == pytest.approx(-1.0)
    assert x.loc[1, "pl_fb_late"] < -1.5
    assert x.loc[1, "pl_zone"] == 1.0 and x.loc[1, "pl_ball"] == 1.0


def test_load_inputs_go_to_the_next_season():
    per = {"pitcher": pd.DataFrame({"season": [2015, 2016, 2017], "mlbam_id": 1,
                                    "pl_pitches": [1000.0, 3000.0, 2000.0],
                                    "pl_arm": [40.0, 38.0, 35.0],
                                    "pl_ball": [0.35, 0.36, 0.40]}),
           "batter": pd.DataFrame({"season": [2015, 2016, 2017], "mlbam_id": 1,
                                   "hb_hits": [1.0, 2.0, 3.0], "hb_hbp": 0.01,
                                   "hb_bat_late": np.nan, "hb_c_games": 0.0})}
    for c in pl.PITCHER:
        if c not in per["pitcher"] and c not in ("pl_jump", "pl_arm_chg", "pl_ball_chg"):
            per["pitcher"][c] = 0.0
    t = pl.to_targets(per)
    p = t["pitcher"].set_index("season")
    assert list(p.index) == [2016, 2017, 2018]
    assert np.isnan(p.loc[2016, "pl_jump"]) and p.loc[2017, "pl_jump"] == 2000
    assert p.loc[2018, "pl_jump"] == -1000
    assert p.loc[2018, "pl_arm_chg"] == -3 and p.loc[2018, "pl_ball_chg"] == pytest.approx(0.04)
    b = t["batter"].set_index("season")
    assert list(b["hb_hbp3"]) == [1, 3, 6]
