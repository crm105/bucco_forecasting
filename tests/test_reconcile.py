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
                             rotation_ip=100.0, bullpen_ip=200.0)
    by = out.set_index(["mlbam_id", "pool"])["ip"]
    sp_wanted = min(180.0, 30 * rc.IP_PER_START)
    assert by[(1, "SP")] == pytest.approx(100.0)                     # scaled to the rotation
    assert by[(1, "RP")] == pytest.approx(180.0 - sp_wanted)
    assert by[(-1, "RP")] == pytest.approx(200.0 - 60.0 - (180.0 - sp_wanted))
    war = out.set_index(["mlbam_id", "pool"])["war"]
    assert war[(2, "RP")] == pytest.approx(60.0 * (0.0 + 0.05 + 0.0) / 10.0)   # pure reliever
    assert np.isclose(out.loc[out["mlbam_id"] == -1, "war"], 0.0).all()
