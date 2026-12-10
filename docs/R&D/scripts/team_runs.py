"""Team runs parts from the frontier's injury-sim allocations, per season (2012-2026 minus 2020).

Per team-season, means over the frontier's own draws (same seeds as the backtest):
  bat_runs  = batting WAR * rpw - PA * rep         (runs above average, all lineup PA)
  fld_runs  = sum over players of PA * (def_q - posadj_q) / 700   (fielding at the slot played)
  off_runs  = bat_runs - fld_runs                  (offense incl. baserunning; positional terms
                                                    sum to a per-season constant)
  pit_base  = sum of (allocation WAR * prpw - IP * rep_pool)  (runs prevented, leverage-free)
  pit_lev   = leverage WAR * prpw;  pit_depth = depth-credit WAR * prpw
  war_bat, war_pit, war: the production team WAR parts (to reproduce the production line).
"""
import sys

import numpy as np
import pandas as pd

from bucco.evaluate.backtest import _as_of, load_inputs
from bucco.models import injury_sim
from bucco.models.depth_chart import POSITION_ADJ_RUNS
from bucco.models.ml.projections import load_ml_data
from bucco.models.player_inputs import IL_SIMS

captured = {}
_orig = injury_sim.simulate_season


def _capture(bat_inputs, pitchers, rep, rpw, **kw):
    out = _orig(bat_inputs, pitchers, rep, rpw, **kw)
    captured["last"] = (bat_inputs, pitchers, rep, rpw, out[0])
    return out




def main():
    injury_sim.simulate_season = _capture

    team_seasons, features = load_inputs()
    data = load_ml_data(IL_SIMS)
    seasons = [s for s in data.seasons if 2012 <= s <= 2026 and s != 2020]
    rows = []
    for season in seasons:
        as_of = _as_of(features[features["season"] == season])
        war = data.team_war(season, as_of)
        bat_in, pit_in, rep, rpw, teams = captured["last"]
        prpw = float(pit_in["runs_per_win"].iloc[0])
        rep_sp = float(pit_in["sp_rep_per_ip"].iloc[0])
        rep_rp = float(pit_in["rp_rep_per_ip"].iloc[0])
        alloc = data.sim_allocations[(season, as_of)]
        parts = data._parts[(season, as_of)]

        b = alloc["batting"]
        players = b[b["mlbam_id"] >= 0].merge(
            bat_in.drop_duplicates(["team_id", "mlbam_id"]), on=["team_id", "mlbam_id"],
            how="left", suffixes=("", "_in"))
        defq = np.array([r[f"def_{q}"] for _, r in players.iterrows()
                         for q in [r["position"]]], dtype=float)
        adj = players["position"].map(POSITION_ADJ_RUNS).to_numpy()
        players = players.assign(fld=players["pa"] * (defq - adj) / 700.0)
        if players["fld"].isna().any():
            print(season, "missing def for", int(players["fld"].isna().sum()), "rows", file=sys.stderr)
        fld = players.groupby("team_id")["fld"].sum()
        bat_pa = b.groupby("team_id")["pa"].sum()
        bat_runs = parts["batting"] * rpw - bat_pa * rep

        p = alloc["pitching"]
        p_rep = np.where(p["pool"] == "SP", rep_sp, rep_rp)
        pit_base = (p["war"] * prpw - p["ip"] * p_rep).groupby(p["team_id"]).sum()
        alloc_war = p.groupby("team_id")["war"].sum()
        # parts.pitching = alloc WAR + leverage + depth credit
        lev = teams.set_index("team_id")["pit"] - alloc_war
        depth = parts["pitching"] - teams.set_index("team_id")["pit"]
        frame = pd.DataFrame({
            "season": season, "war_bat": parts["batting"], "war_pit": parts["pitching"],
            "war": war, "bat_runs": bat_runs, "fld_runs": fld, "off_runs": bat_runs - fld,
            "pit_base": pit_base, "pit_lev": lev * prpw, "pit_depth": depth * prpw, "rpw": rpw, "prpw": prpw,
            "bat_pa": bat_pa, "pit_ip": p.groupby("team_id")["ip"].sum()})
        frame.index.name = "team_id"
        rows.append(frame.reset_index())
        print(season, "done", file=sys.stderr, flush=True)

    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(sys.argv[1])
    print(out.describe().T)


if __name__ == "__main__":
    main()
