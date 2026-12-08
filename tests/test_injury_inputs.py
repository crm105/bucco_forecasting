"""Injured-list model inputs: the pruned selection and kind-of-injury history."""

import numpy as np
import pandas as pd

from bucco.models.ml import injuries as il
from bucco.models.ml import injury_history as ih


def test_pruned_keeps_injury_workload_and_velocity_and_drops_rates():
    full = ["age", "season", "y1_il_days", "tot3_il_days", "y2_on_60_day", "od_il_60",
            "y1_ip", "tot2_mlb_gs", "avg3_gs_share", "y1_k700", "avg2_bb700", "s600e_fip700",
            "rel200e", "sc1_fb_speed", "scd_fb_speed", "sc1_xwoba", "scs150_fb_speed",
            "ml_runs9", "ctx_q"]
    kept = il.select_features("pitcher", full)
    assert kept == ["age", "season", "y1_il_days", "tot3_il_days", "y2_on_60_day", "od_il_60",
                    "y1_ip", "tot2_mlb_gs", "avg3_gs_share", "sc1_fb_speed", "scd_fb_speed",
                    "ml_runs9", "ctx_q", *ih.FEATURES]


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
