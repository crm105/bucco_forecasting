"""Injury simulation: team WAR averaged over seasons in which players miss time and teams
reallocate around them.

Our projections already carry the average time a player loses. What they miss is the shape: a
team whose starter misses half the season plays its backup, so depth is worth more than an
average season shows, and a top-heavy team loses more. Here, for each simulated season, every
player's availability A (share of a healthy workload he can give) is drawn from his own learned
injured-list probabilities (bucco.models.ml.injuries), his playing-time anchor becomes healthy
capacity x A, and the lineup and staff optimizers share the team's PA and innings out again.
Healthy capacity = projection / his expected A, so a draw at that availability gives back his
projection. A team's WAR is the mean over draws. See docs/R&D/injury_sim.md and il_model.md.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from bucco.models import lineup_optimizer as lo
from bucco.models import staff_optimizer as so

N_SIMS = 100                # simulated seasons per team
MAX_PA = lo.MAX_PA


IL_PROBS = [f"il_p{k}" for k in range(6)]     # per-player injured-list bins (ml.injuries)


def _availability(rows: pd.DataFrame, n_sims: int,
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(draws (n_sims, players), expected availability (players)) from each player's own
    injured-list probabilities (IL_PROBS, bucco.models.ml.injuries)."""
    from bucco.models.ml import injuries

    probs = rows[IL_PROBS].to_numpy(dtype=float)
    return injuries.draw_availability(probs, n_sims, rng), injuries.expected_availability(probs)


def _team(args) -> dict:
    """Mean and sd of one team's batting and pitching WAR over the draws, and each player's
    mean PA by position and innings by pool, with their WAR (replacement level included)."""
    team_id, bat, pit, rep, rpw, options, n_sims, seed, cap, leverage = args
    rng = np.random.default_rng(seed)
    first = pit.iloc[0]
    rep_sp, rep_rp, prpw = (float(first[c]) for c in ("sp_rep_per_ip", "rp_rep_per_ip",
                                                      "runs_per_win"))
    pen = float(first["start_penalty"]) if "start_penalty" in pit else 0.0
    ab, mb = _availability(bat, n_sims, rng)
    ap, mp = _availability(pit, n_sims, rng)
    capacity_pa = np.minimum(bat["proj_pa"].to_numpy() / mb, MAX_PA)
    bat = bat.assign(fill_ok=bat["proj_pa"] < lo.FILL_PART_TIME)    # part-time by his projection
    caps = np.where(pit["starter"].to_numpy(), so.MAX_SP_IP, so.MAX_RP_IP)
    capacity_ip = np.minimum(pit["base_ip"].to_numpy() / mp, caps)
    out, bat_rows, pit_rows = [], [], []
    for d in range(n_sims):
        b = bat.assign(proj_pa=capacity_pa * ab[d], pa_cap=MAX_PA * ab[d],
                       pa_hard=MAX_PA * ab[d])
        if cap is not None:
            b["pa_cap"] = np.minimum(b["pa_cap"], cap * b["proj_pa"])
        p = pit.assign(base_ip=capacity_ip * ap[d], ip_cap=caps * ap[d])
        ba = lo.optimize_team(b, rep, rpw, **options)
        pa = so.optimize_staff(p, rep_sp, rep_rp, prpw, start_penalty=pen).assign(team_id=team_id)
        lev = float(so.leverage_war(pa, leverage).sum()) if leverage else 0.0
        out.append((ba["war"].sum(), pa["war"].sum() + lev))
        bat_rows.append(ba)
        pit_rows.append(pa)
    a = np.array(out)

    def mean(frames, by, cols):
        m = pd.concat(frames).groupby(by, as_index=False)[cols].sum()
        m[cols] = m[cols] / n_sims
        return m.assign(team_id=team_id)

    return {"team_id": team_id, "bat": a[:, 0].mean(), "pit": a[:, 1].mean(),
            "sd": a.sum(axis=1).std(),
            "batting": mean(bat_rows, ["mlbam_id", "player_name", "position"], ["pa", "war"]),
            "pitching": mean(pit_rows, ["mlbam_id", "player_name", "pool"], ["ip", "war"])}


def simulate_season(bat_inputs: pd.DataFrame, pitchers: pd.DataFrame, rep: float, rpw: float,
                    options: dict | None = None, n_sims: int = N_SIMS, seed: int = 0,
                    workers: int | None = None, cap: float | None = None,
                    leverage: tuple[float, float] | None = None, players: bool = False):
    """team_id, bat, pit, sd: mean team WAR over `n_sims` injury draws, teams re-optimized.

    bat_inputs: lineup_optimizer.player_inputs rows with team_id and age. pitchers: staff
    optimizer rows (rate, base_ip, age, starter, start_share, league constants, team_id); both
    carry IL_PROBS (`_availability`).
    Each player's healthy capacity is his projection over his expected availability, so a draw
    at that availability gives back his projection; time on the list is a hard limit (at most
    MAX_PA, or his innings cap, times his drawn availability). `cap`: no batter gets more than this many
    times his drawn PA anchor (None: only MAX_PA). `leverage`: (closer, setup) weights on each
    draw's best relievers (staff_optimizer.leverage_war), added to pitching. With `players`,
    also returns {"batting": team_id, mlbam_id, player_name, position, pa, war; "pitching":
    team_id, mlbam_id, player_name, pool, ip, war}: means over the draws (replacement level as
    mlbam_id -1, as the optimizers give it)."""
    jobs = [(int(t), bat_inputs[bat_inputs["team_id"] == t].reset_index(drop=True),
             pitchers[pitchers["team_id"] == t].reset_index(drop=True), rep, rpw,
             options or {}, n_sims, seed * 1000 + int(t), cap, leverage)
            for t in sorted(set(bat_inputs["team_id"]) & set(pitchers["team_id"]))]
    workers = (workers or int(os.environ.get("BUCCO_SIM_WORKERS", "0"))   # fewer on a small machine
               or min(8, os.cpu_count() or 1))
    if workers == 1:
        rows = [_team(j) for j in jobs]
    else:
        with ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(_team, jobs))
    teams = pd.DataFrame([{k: r[k] for k in ("team_id", "bat", "pit", "sd")} for r in rows])
    if not players:
        return teams
    return teams, {part: pd.concat([r[part] for r in rows], ignore_index=True)
                   for part in ("batting", "pitching")}
