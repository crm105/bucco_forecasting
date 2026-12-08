"""Learned injured-list time: bins, draws, scores and the per-player injury simulation."""

import numpy as np
import pandas as pd
import pytest

from bucco.models import injury_sim as sim
from bucco.models import lineup_optimizer as lo
from bucco.models.ml import core
from bucco.models.ml import injuries as il


def test_bins_cover_the_season():
    assert list(il.il_bin([0, 1, 20, 21, 45, 46, 90, 91, 140, 141, 186])) == \
        [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    assert il.expected_days(np.eye(il.N_BINS)[0]) == 0.0
    assert il.expected_availability(np.eye(il.N_BINS)[[5]])[0] == \
        pytest.approx(1 - (141 + 186) / 2 / 186)


def test_draws_follow_each_players_probabilities():
    rng = np.random.default_rng(0)
    healthy, hurt = np.eye(il.N_BINS)[0], np.full(il.N_BINS, 1 / il.N_BINS)
    days = il.draw_days(np.vstack([healthy, hurt]), 20000, rng)
    assert (days[:, 0] == 0).all()
    k = il.il_bin(days[:, 1])
    assert np.bincount(k, minlength=il.N_BINS) / len(k) == pytest.approx(hurt, abs=0.02)
    assert days[:, 1].mean() == pytest.approx(il.expected_days(hurt), rel=0.02)


def test_base_rates_use_only_earlier_seasons():
    rows = pd.DataFrame({"season": [2010, 2010, 2011, 2012], "mlbam_id": [1, 2, 3, 4],
                         "y": [0.0, 5.0, 5.0, np.nan]})
    b = il.base_rates(rows, [2011, 2012]).set_index("season")
    assert b.loc[2011, "p0"] == 0.5 and b.loc[2011, "p5"] == 0.5
    assert b.loc[2012, "p5"] == pytest.approx(2 / 3)


def test_log_loss():
    p = np.array([[0.5, 0.5], [0.9, 0.1]])
    assert core.log_loss(p, [1, 0]) == pytest.approx(-(np.log(0.5) + np.log(0.9)) / 2)


def test_bin_shares_hold_days_inside_the_season():
    s = il.bin_shares(np.log(np.array([[0.2, 10.0, 30.0, 400.0]])))
    assert s.sum() == pytest.approx(1.0)
    assert list(s[0]) == pytest.approx([0.5, 0.25, 0.0, 0.0, 0.25])


def test_hurdle_learns_who_gets_hurt_and_for_how_long(monkeypatch):
    rng = np.random.default_rng(0)
    n = 300
    rows = []
    for season in range(2009, 2016):
        risk = rng.random(n)
        hurt = rng.random(n) < risk
        days = np.where(hurt, np.where(risk > 0.5, 120.0, 15.0), 0.0)
        rows.append(pd.DataFrame({"season": season, "mlbam_id": np.arange(n), "risk": risk,
                                  "il_days": days, "vol": 1.0}))
    rows = pd.concat(rows, ignore_index=True)
    grid = [{"max_leaf_nodes": 4, "min_samples_leaf": 20, "max_iter": 50}]
    monkeypatch.setattr(core, "GRID", grid)
    monkeypatch.setattr(core, "CLASS_GRID", grid)
    p = il.hurdle_proba(rows, rows, ["risk"], [2014, 2015])
    p = p.merge(rows, on=["season", "mlbam_id"])
    assert p[il.PROBS].sum(axis=1).to_numpy() == pytest.approx(1.0)
    low, high = p[p["risk"] < 0.3], p[p["risk"] > 0.7]
    assert low["p0"].mean() > 0.7 and high["p0"].mean() < 0.3
    assert il.expected_days(high[il.PROBS].to_numpy()).mean() > 70
    assert il.expected_days(low[il.PROBS].to_numpy()).mean() < 10


def _team():
    bat = pd.DataFrame([{"mlbam_id": i, "player_name": f"b{i}", "team_id": 1, "age": 27,
                         "proj_pa": 600.0 if i < 9 else 150.0, "o_rate": 0.0,
                         **{f"def_{q}": (0.0 if q == pos else np.nan) for q in lo.POSITIONS}}
                        for i, pos in enumerate(["C", "1B", "2B", "3B", "SS", "LF", "CF", "RF",
                                                 "DH", "2B"])])
    pit = pd.DataFrame([{"mlbam_id": 100 + i, "player_name": f"p{i}", "team_id": 1, "age": 27,
                         "rate": 0.02, "base_ip": 170.0 if i < 5 else 60.0, "starter": i < 5,
                         "start_share": 1.0 if i < 5 else 0.0, "sp_rep_per_ip": 0.13,
                         "rp_rep_per_ip": 0.05, "runs_per_win": 10.0, "start_penalty": 0.03}
                        for i in range(12)])
    return bat, pit


def _with_probs(rows, probs):
    return rows.assign(**{c: probs[k] for k, c in enumerate(sim.IL_PROBS)})


def test_healthy_players_play_their_projection_and_injured_ones_lose_time():
    bat, pit = _team()
    healthy = np.eye(il.N_BINS)[0]
    hurt = np.eye(il.N_BINS)[5]                 # out 141-186 days, for certain
    b = _with_probs(bat, healthy)
    b.loc[2, sim.IL_PROBS] = hurt               # the second baseman
    _, players = sim.simulate_season(b, _with_probs(pit, healthy), rep=0.03, rpw=10.0,
                                     n_sims=4, workers=1, players=True)
    pa = players["batting"].groupby("mlbam_id")["pa"].sum()
    # his healthy capacity is 600 over his expected availability, so a draw gives about 600
    # back on average; draws between 141 and 186 days leave him 0 to 270 PA
    assert pa[0] == pytest.approx(600.0, abs=1.0)
    assert 0 <= pa[2] < 300
    assert pa[9] > 150.0                        # the backup second baseman fills in (no cap)


def test_cap_keeps_each_batter_at_his_drawn_anchor():
    bat, pit = _team()
    healthy = np.eye(il.N_BINS)[0]
    b = _with_probs(bat, healthy)
    b.loc[2, sim.IL_PROBS] = np.eye(il.N_BINS)[5]
    _, players = sim.simulate_season(b, _with_probs(pit, healthy), rep=0.03, rpw=10.0,
                                     n_sims=4, workers=1, players=True, cap=1.0)
    pa = players["batting"].groupby("mlbam_id")["pa"].sum()
    assert pa[9] == pytest.approx(150.0, abs=1.0)


def test_leverage_adds_to_simulated_pitching():
    bat, pit = _team()
    pit.loc[5, "rate"] = 0.1                    # a clear closer
    healthy = np.eye(il.N_BINS)[0]
    bat, pit = _with_probs(bat, healthy), _with_probs(pit, healthy)
    plain = sim.simulate_season(bat, pit, rep=0.03, rpw=10.0, n_sims=1, workers=1)
    lev = sim.simulate_season(bat, pit, rep=0.03, rpw=10.0, n_sims=1, workers=1,
                              leverage=(2.0, 1.5))
    assert lev.iloc[0]["pit"] > plain.iloc[0]["pit"]
    assert lev.iloc[0]["bat"] == pytest.approx(plain.iloc[0]["bat"])
