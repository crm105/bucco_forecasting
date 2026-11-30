"""Reconciled playing time: team totals, positions as predicted, value at those positions."""

import numpy as np
import pandas as pd
import pytest

from bucco.models import lineup_optimizer as lo
from bucco.models import reconcile as rc
from bucco.models.depth_chart import POSITION_ADJ_RUNS


def _hitters(shares, pa, anchors, def700=None, o_rate=None):
    n = len(pa)
    p = pd.DataFrame({"mlbam_id": range(1, n + 1), "player_name": [f"p{i}" for i in range(n)],
                      "proj_pa": pa, "o_rate": o_rate or [0.0] * n,
                      "def700": def700 or [POSITION_ADJ_RUNS[a] if a else -17.5 for a in anchors],
                      "anchor": anchors})
    s = pd.DataFrame(0.0, index=p.index, columns=rc.SHARES)
    for i, sh in enumerate(shares):
        for q, v in sh.items():
            s.loc[i, f"share_{q}"] = v
    return p.join(s)


def test_positions_over_their_slot_are_scaled_down_and_short_ones_go_to_replacement():
    slots = {q: 100.0 for q in lo.POSITIONS}
    p = _hitters([{"SS": 1.0}, {"SS": 0.5, "2B": 0.5}], [120.0, 80.0], ["SS", "SS"])
    out = rc.reconcile_team(p, rep_runs=0.0, runs_per_win=10.0, slot_pa=slots, spill=False)
    ss = out[out["position"] == "SS"].set_index("mlbam_id")["pa"]
    assert ss.sum() == pytest.approx(100.0)                     # 160 wanted, slot 100
    assert ss[1] / ss[2] == pytest.approx(120.0 / 40.0)         # in proportion
    second = out[out["position"] == "2B"].set_index("mlbam_id")["pa"]
    assert second[2] == pytest.approx(40.0) and second[-1] == pytest.approx(60.0)
    assert out.loc[out["mlbam_id"] == -1, "war"].eq(0.0).all()


def test_pa_a_full_position_takes_move_to_his_other_positions_then_dh():
    slots = {q: 100.0 for q in lo.POSITIONS}
    p = _hitters([{"SS": 1.0}, {"SS": 0.5, "2B": 0.5}], [120.0, 80.0], ["SS", "SS"])
    out = rc.reconcile_team(p, rep_runs=0.0, runs_per_win=10.0, slot_pa=slots)
    pa = out.groupby(["mlbam_id", "position"])["pa"].sum()
    assert out[out["mlbam_id"] == 1]["pa"].sum() == pytest.approx(120.0)     # nothing lost
    assert out[out["mlbam_id"] == 2]["pa"].sum() == pytest.approx(80.0)
    assert pa[(1, "DH")] == pytest.approx(120.0 - pa[(1, "SS")])            # no other position
    assert pa[(2, "2B")] == pytest.approx(80.0 - pa[(2, "SS")])             # his other one
    assert out.groupby("position")["pa"].sum().le(100.0 + 1e-9).all()


def test_fielding_carries_to_predicted_positions_without_a_switch_cost():
    slots = {q: 1000.0 for q in lo.POSITIONS}
    # a left fielder 7 runs per 700 better than average there, predicted half in CF
    p = _hitters([{"LF": 0.5, "CF": 0.5}], [700.0], ["LF"], def700=[-7.5 + 7.0])
    out = rc.reconcile_team(p, rep_runs=0.0, runs_per_win=10.0, slot_pa=slots)
    war = out[out["mlbam_id"] == 1].set_index("position")["war"]
    assert war["LF"] == pytest.approx(350 * (-7.5 + 7.0) / 700 / 10)
    assert war["CF"] == pytest.approx(350 * (2.5 + 7.0) / 700 / 10)


def test_catching_value_stays_with_catchers():
    d = rc.defense_by_position(pd.DataFrame({"anchor": ["C", "1B"], "def700": [12.5 + 8.0, -12.5 + 3.0]}))
    c, first, dh = (lo.POSITIONS.index(q) for q in ("C", "1B", "DH"))
    assert d[0, c] == pytest.approx(20.5)                                  # framing kept at C
    assert d[0, first] == pytest.approx(-12.5 + lo.CATCHER_AS_1B_FLD)        # not at first
    assert d[1, c] == pytest.approx(12.5 + lo.PART_TIME_CATCHER_FLD)
    assert d[1, dh] == pytest.approx(-17.5)


def test_players_without_position_games_split_evenly_over_their_natives():
    players = pd.DataFrame({"mlbam_id": [1, 2], "natives": [("SS",), ("2B", "3B", "CF")]})
    positions = pd.DataFrame({"mlbam_id": [1, 1], "position": ["SS", "DH"], "games": [90.0, 10.0]})
    s = rc.position_shares(players, positions)
    assert s.loc[0, "share_SS"] == pytest.approx(0.9) and s.loc[0, "share_DH"] == pytest.approx(0.1)
    assert s.loc[1, ["share_2B", "share_3B", "share_CF"]].tolist() == pytest.approx([1 / 3] * 3)


def test_staff_splits_innings_by_starts_and_fills_each_pool():
    p = pd.DataFrame({"mlbam_id": [1, 2], "player_name": ["sp", "rp"], "rate": [0.1, 0.0],
                      "base_ip": [180.0, 60.0], "ip": [180.0, 60.0],
                      "gs": [30.0, 0.0], "start_share": [1.0, 0.0]})
    out = rc.reconcile_staff(p, rep_sp=0.1, rep_rp=0.05, runs_per_win=10.0, start_penalty=0.2,
                             rotation_ip=100.0, bullpen_ip=200.0, spill=False, swing=False,
                             tilt=0.0)
    by = out.set_index(["mlbam_id", "pool"])["ip"]
    sp_wanted = min(180.0, 30 * rc.IP_PER_START)
    assert by[(1, "SP")] == pytest.approx(100.0)                     # scaled to the rotation
    assert by[(1, "RP")] == pytest.approx(180.0 - sp_wanted)
    assert by[(-1, "RP")] == pytest.approx(200.0 - 60.0 - (180.0 - sp_wanted))
    war = out.set_index(["mlbam_id", "pool"])["war"]
    assert war[(2, "RP")] == pytest.approx(60.0 * (0.0 + 0.05 + 0.0) / 10.0)   # pure reliever
    assert np.isclose(out.loc[out["mlbam_id"] == -1, "war"], 0.0).all()


def _staff():
    return pd.DataFrame({"mlbam_id": [1, 2, 3], "player_name": ["ace", "swing", "rp"],
                         "rate": [0.1, 0.0, -0.05], "base_ip": [180.0, 100.0, 60.0],
                         "ip": [180.0, 100.0, 60.0], "gs": [30.0, 5.0, 0.0],
                         "start_share": [1.0, 0.3, 0.0]})


def test_cut_rotation_innings_spill_to_the_bullpen():
    kw = {"rep_sp": 0.1, "rep_rp": 0.05, "runs_per_win": 10.0, "rotation_ip": 100.0,
          "bullpen_ip": 300.0, "swing": False, "tilt": 0.0}
    off = rc.reconcile_staff(_staff(), spill=False, **kw)
    on = rc.reconcile_staff(_staff(), spill=True, **kw)
    assert off[off["mlbam_id"] > 0]["ip"].sum() < 340.0 - 1.0           # innings lost
    assert on[on["mlbam_id"] > 0]["ip"].sum() == pytest.approx(340.0)    # all kept
    assert on[on["pool"] == "SP"]["ip"].sum() == pytest.approx(100.0)


def test_swingmen_fill_a_short_rotation_but_relievers_do_not():
    out = rc.reconcile_staff(_staff(), rep_sp=0.1, rep_rp=0.05, runs_per_win=10.0,
                             rotation_ip=830.0, bullpen_ip=620.0, spill=True, swing=True,
                             tilt=0.0)
    by = out.set_index(["mlbam_id", "pool"])["ip"]
    assert by[(2, "SP")] == pytest.approx(100.0)        # the swingman's relief innings move
    assert (3, "SP") not in by.index                    # a pure reliever stays in relief


def test_tilt_moves_innings_toward_better_pitchers_and_keeps_the_total():
    ip, rate = np.array([100.0, 100.0]), np.array([0.05, -0.05])
    out = rc.tilt_innings(ip, rate, np.array([True, True]), 0.2)
    assert out.sum() == pytest.approx(200.0) and out[0] > out[1]
    assert np.allclose(rc.tilt_innings(ip, rate, np.array([True, True]), 0.0), ip)


def test_a_signing_is_valued_by_reconciling_the_lineup():
    from bucco.models.scenario import compare_lineups

    team = _hitters([{"SS": 1.0}, {"2B": 1.0}], [600.0, 300.0], ["SS", "2B"], o_rate=[0.02, 0.0])
    new = _hitters([{"2B": 1.0}], [600.0], ["2B"], o_rate=[0.03]).assign(mlbam_id=9)
    change = compare_lineups(team, rep_runs=0.03, runs_per_win=10.0, add=new,
                             options={"reconcile": True})
    at = change.after.set_index(["mlbam_id", "position"])["pa"]
    assert at[(9, "2B")] == pytest.approx(600 * 700 / 900)  # 2B shared in proportion to PA
    assert at[(2, "2B")] == pytest.approx(300 * 700 / 900)
    assert at[(9, "DH")] == pytest.approx(600 - 600 * 700 / 900)   # the rest at DH
    assert change.gain > 0


def test_minor_league_depth_only_fills_the_room_the_40_man_leaves():
    slots = {q: 100.0 for q in lo.POSITIONS}
    p = _hitters([{"SS": 1.0}, {"SS": 1.0}, {"2B": 1.0}], [80.0, 60.0, 30.0],
                 ["SS", "SS", "2B"]).assign(depth=[False, True, True])
    out = rc.reconcile_team(p, rep_runs=0.0, runs_per_win=10.0, slot_pa=slots, spill=False)
    at = out.groupby(["mlbam_id", "position"])["pa"].sum()
    assert at[(1, "SS")] == pytest.approx(80.0)          # the 40-man player keeps all his PA
    assert at[(2, "SS")] == pytest.approx(20.0)          # depth gets only what is left
    assert at[(3, "2B")] == pytest.approx(30.0) and at[(-1, "2B")] == pytest.approx(70.0)


def test_depth_pitchers_fill_after_the_40_man_staff():
    p = _staff().assign(depth=[False, False, True])
    out = rc.reconcile_staff(p, rep_sp=0.1, rep_rp=0.05, runs_per_win=10.0, rotation_ip=830.0,
                             bullpen_ip=130.0, spill=False, swing=False, tilt=0.0)
    by = out.groupby(["mlbam_id", "pool"])["ip"].sum()
    rp_40 = by.get((1, "RP"), 0.0) + by.get((2, "RP"), 0.0)
    assert rp_40 == pytest.approx(180.0 - 30 * rc.IP_PER_START + 100.0 - 5 * rc.IP_PER_START)
    assert by[(3, "RP")] == pytest.approx(130.0 - rp_40)  # the depth reliever gets the rest


def test_slivers_of_position_share_can_be_dropped():
    players = pd.DataFrame({"mlbam_id": [1], "natives": [("CF",)]})
    positions = pd.DataFrame({"mlbam_id": [1, 1, 1], "position": ["CF", "RF", "1B"],
                              "games": [90.0, 8.0, 2.0]})
    s = rc.position_shares(players, positions, min_share=0.05)
    assert s.loc[0, "share_1B"] == 0.0
    assert s.loc[0, "share_CF"] == pytest.approx(90 / 98) and s.loc[0, "share_RF"] == pytest.approx(8 / 98)
    assert rc.position_shares(players, positions).loc[0, "share_1B"] == pytest.approx(0.02)
