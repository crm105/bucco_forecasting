"""Injury simulation: simulated team WAR over injured-list draws."""

import numpy as np
import pandas as pd
import pytest

from bucco.models import injury_sim as sim
from bucco.models import lineup_optimizer as lo
from bucco.models import staff_optimizer as so
from bucco.models.ml import injuries as il


def _team():
    bat = pd.DataFrame([{"mlbam_id": i, "player_name": f"b{i}", "team_id": 1, "age": 27,
                         "proj_pa": 600.0, "o_rate": 0.0,
                         **{f"def_{q}": (0.0 if q == pos else np.nan) for q in lo.POSITIONS}}
                        for i, pos in enumerate(["C", "1B", "2B", "3B", "SS", "LF", "CF", "RF",
                                                 "DH", "2B"])])
    pit = pd.DataFrame([{"mlbam_id": 100 + i, "player_name": f"p{i}", "team_id": 1, "age": 27,
                         "rate": 0.02, "base_ip": 170.0 if i < 5 else 60.0, "starter": i < 5,
                         "start_share": 1.0 if i < 5 else 0.0, "sp_rep_per_ip": 0.13,
                         "rp_rep_per_ip": 0.05, "runs_per_win": 10.0, "start_penalty": 0.03}
                        for i in range(12)])
    return _probs(bat, 0), _probs(pit, 0)


def _probs(rows, bin_):
    """Every player certain to land in IL-days bin `bin_` (0: healthy)."""
    return rows.assign(**{c: float(k == bin_) for k, c in enumerate(sim.IL_PROBS)})


def test_without_draws_the_simulation_is_the_plain_optimizers():
    bat, pit = _team()
    res = sim.simulate_season(bat, pit, rep=0.03, rpw=10.0, n_sims=2, workers=1).iloc[0]
    assert res["bat"] == pytest.approx(lo.optimize_team(bat, 0.03, 10.0)["war"].sum())
    staff = so.optimize_staff(pit, 0.13, 0.05, 10.0, start_penalty=0.03)
    assert res["pit"] == pytest.approx(staff["war"].sum())
    assert res["sd"] == pytest.approx(0.0)


def test_draws_change_a_teams_value_and_are_repeatable():
    bat, pit = _team()
    mixed = np.full(il.N_BINS, 1.0 / il.N_BINS)    # any IL time, equally likely
    bat.loc[:, sim.IL_PROBS] = mixed
    pit.loc[:, sim.IL_PROBS] = mixed
    a = sim.simulate_season(bat, pit, rep=0.03, rpw=10.0, n_sims=5, seed=3, workers=1)
    b = sim.simulate_season(bat, pit, rep=0.03, rpw=10.0, n_sims=5, seed=3, workers=1)
    assert a.equals(b) and a.iloc[0]["sd"] > 0



def test_performance_draws_have_the_fitted_spread():
    rng = np.random.default_rng(0)
    d = sim._perf(np.array([600.0, 50.0]), "bat", 20_000, rng)
    tau, s, floor = sim.PERF_SPREAD["bat"]
    assert d[:, 0].std() == pytest.approx(np.hypot(tau, s / np.sqrt(600)), rel=0.03)
    # below the floor the noise is the floor's
    assert d[:, 1].std() == pytest.approx(np.hypot(tau, s / np.sqrt(floor)), rel=0.03)
