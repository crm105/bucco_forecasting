"""Player projections from the learned models alone, and the `ml_il_sim` team model.

Every player on an Opening Day 40-man roster from FIRST_SEASON gets:

* hitters: PA and offense runs per 600 PA from the learned models (bucco.models.ml.hitters);
  defense exactly as in marcel_staff_optimized (kept as it is for now): the positional adjustment
  from his last three MLB seasons (weighted 5/4/3 by PA), replaced by the mean of Steamer's and
  ZiPS's projected Def per PA where they have one, then our Statcast fielding where he has some
  (marcel.apply_external_def, marcel.apply_fielding_rates); baserunning (shown only: offense
  already includes it) his plain three-season average per 600 PA. WAR = (offense + defense +
  replacement runs) / runs per win, at the league constants of the season before.
* pitchers: innings and FIP-based runs above average per 9 from the learned models
  (bucco.models.ml.pitchers); start share, starts per inning and batters faced per inning his
  plain three-season averages (MLB and minors); replacement level by start share; the staff
  optimizer's start penalty fitted on earlier seasons (bucco.models.innings).

No Marcel projection is involved. `ml_il_sim` runs them through the same lineup and staff
optimizers and learned injured-list draws as marcel_ml_il_sim (bucco.models.ml.injuries'
own-input fit).
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from bucco.config import DUCKDB_PATH
from bucco.models import marcel

FIRST_SEASON = 2012
POS_WEIGHTS = marcel.BATTER_WEIGHTS          # 5/4/3: the positional adjustment, as before


def _league(path=DUCKDB_PATH) -> pd.DataFrame:
    with duckdb.connect(str(path), read_only=True) as con:
        return con.sql("select * from marts.league_seasons").df()


def positional_rates(path=DUCKDB_PATH) -> pd.DataFrame:
    """season, mlbam_id, pos_rate (positional runs per PA, his last three MLB seasons weighted
    POS_WEIGHTS by PA) and has_position (any MLB positional history), as Marcel's defense."""
    with duckdb.connect(str(path), read_only=True) as con:
        f = con.sql("select * from marts.batter_projection_frame where not is_pitcher").df()
    pos = sum(w * f[f"y{k}_positional_runs"].fillna(0.0) for k, w in enumerate(POS_WEIGHTS, 1))
    pos_pa = sum(w * f[f"y{k}_pa"].where(f[f"y{k}_positional_runs"].notna(), 0.0)
                 for k, w in enumerate(POS_WEIGHTS, 1))
    return pd.DataFrame({"season": f["season"], "mlbam_id": f["mlbam_id"],
                         "pos_rate": (pos / pos_pa.where(pos_pa > 0)).fillna(0.0),
                         "has_position": (pos_pa > 0).to_numpy()})


def batter_frame(preds: pd.DataFrame, ids: pd.DataFrame, pos: pd.DataFrame,
                 league: pd.DataFrame) -> pd.DataFrame:
    """Hitter projections before outside defense: preds (season, mlbam_id, ml_pa, ml_off600), ids
    (season, mlbam_id, player_name, age, y1-y3_bsr600 and y1-y3_mlb_pa), pos (positional_rates)
    and league_seasons."""
    b = preds.dropna(subset=["ml_pa"]).merge(ids, on=["season", "mlbam_id"], how="left") \
        .merge(pos, on=["season", "mlbam_id"], how="left")
    b = b[b["season"] >= FIRST_SEASON].reset_index(drop=True)
    lg = marcel._prior_league(b, league)
    pa = b["ml_pa"].astype(float)
    w = sum(b[f"y{k}_mlb_pa"].where(b[f"y{k}_bsr600"].notna(), 0.0) for k in (1, 2, 3))
    bsr600 = sum(b[f"y{k}_bsr600"].fillna(0.0) * b[f"y{k}_mlb_pa"] for k in (1, 2, 3)) \
        / w.where(w > 0)
    out = pd.DataFrame({
        "season": b["season"], "mlbam_id": b["mlbam_id"], "player_name": b["player_name"],
        "age": b["age"], "pa": pa,
        "off_runs": b["ml_off600"].fillna(0.0) / 600.0 * pa,
        "def_runs": b["pos_rate"].fillna(0.0) * pa, "fld_runs": 0.0,
        "bsr": bsr600.fillna(0.0) / 600.0 * pa,
        "has_position": b["has_position"].fillna(False).astype(bool)})
    out["war"] = (out["off_runs"] + out["def_runs"]
                  + lg["batting_replacement_runs_per_pa"].to_numpy() * pa) \
        / lg["runs_per_win"].to_numpy()
    return out


def batter_projections(preds: pd.DataFrame | None = None, path=DUCKDB_PATH) -> pd.DataFrame:
    """Every rostered hitter with a learned PA (season, mlbam_id, player_name, age, pa, off_runs,
    def_runs, fld_runs, bsr, war, has_position)."""
    from bucco.models.ml import hitters as mlh
    from bucco.models.player_inputs import external_def_rates, statcast_fielding_rates

    preds = preds if preds is not None else mlh.load_predictions(mlh.PREDICTIONS_OWN)
    with duckdb.connect(str(path), read_only=True) as con:
        ids = con.sql("select season, mlbam_id, player_name, age, "
                      + ", ".join(f"y{k}_bsr600, y{k}_mlb_pa" for k in (1, 2, 3))
                      + " from marts.ml_batter_features").df()
    league = _league(path)
    out = batter_frame(preds, ids, positional_rates(path), league)
    out = marcel.apply_external_def(out, external_def_rates(path=path), league)
    return marcel.apply_fielding_rates(out, statcast_fielding_rates(path), league)


def pitcher_frame(preds: pd.DataFrame, ids: pd.DataFrame, league: pd.DataFrame) -> pd.DataFrame:
    """Pitcher projections before the start penalty: preds (season, mlbam_id, ml_ip, ml_runs9),
    ids (season, mlbam_id, player_name, age, avg3_gs_share, tot3_gs, tot3_ip, tot3_bf) and
    league_seasons."""
    p = preds.dropna(subset=["ml_ip"]).merge(ids, on=["season", "mlbam_id"], how="left")
    p = p[p["season"] >= FIRST_SEASON].reset_index(drop=True)
    lg = marcel._prior_league(p, league)
    ip = p["ml_ip"].astype(float)
    per_ip = p["tot3_ip"].where(p["tot3_ip"] > 0)
    share = p["avg3_gs_share"].fillna(0.0).clip(0.0, 1.0)
    rate = p["ml_runs9"].fillna(0.0) / 9.0
    out = pd.DataFrame({
        "season": p["season"], "mlbam_id": p["mlbam_id"], "player_name": p["player_name"],
        "age": p["age"], "role": np.where(share >= 0.5, "SP", "RP"), "ip": ip,
        "gs": (p["tot3_gs"] / per_ip).fillna(0.0) * ip,
        "bf": (p["tot3_bf"] / per_ip).fillna(4.3) * ip,
        "runs_per_ip": rate, "runs": rate * ip, "start_share": share,
        "sp_rep_per_ip": lg["sp_replacement_runs_per_ip"].to_numpy(),
        "rp_rep_per_ip": lg["rp_replacement_runs_per_ip"].to_numpy(),
        "runs_per_win": lg["runs_per_win"].to_numpy()})
    rep = out["rp_rep_per_ip"] + (out["sp_rep_per_ip"] - out["rp_rep_per_ip"]) * share
    out["war"] = (out["runs"] + rep * ip) / out["runs_per_win"]
    out["fip"] = lg["era"].to_numpy() - 9.0 * rate
    return out


def pitcher_projections(preds: pd.DataFrame | None = None, path=DUCKDB_PATH) -> pd.DataFrame:
    """Every rostered pitcher with learned innings (season, mlbam_id, player_name, age, ip, gs,
    bf, runs, runs_per_ip, war, fip, start_share, role and the league constants the staff
    optimizer needs: sp_rep_per_ip, rp_rep_per_ip, runs_per_win, start_penalty)."""
    from bucco.models import innings as inn
    from bucco.models.ml import pitchers as mlp

    preds = preds if preds is not None else mlp.load_predictions(path=mlp.PREDICTIONS_OWN)
    with duckdb.connect(str(path), read_only=True) as con:
        ids = con.sql("select season, mlbam_id, player_name, age, avg3_gs_share, tot3_gs, "
                      "tot3_ip, tot3_bf from marts.ml_pitcher_features").df()
        history = con.sql("select * from marts.player_pitching_seasons").df()
    out = pitcher_frame(preds, ids, _league(path))
    penalty = inn.start_penalties(history, "pitching_runs_neutral", out["season"])
    out["start_penalty"] = out["season"].map(penalty)
    return out


def load_ml_data(injury_sims: int, path=DUCKDB_PATH):
    """PlayerData for `ml_il_sim`: the learned projections on each team's Opening Day 40-man
    roster, both optimizers, the learned injured-list draws (`injury_sims` per team-season), each
    batter capped at his drawn PA anchor, aging hitters credited at DH, reliever leverage."""
    from bucco.models import lineup_optimizer as lo
    from bucco.models import staff_optimizer as so
    from bucco.models.depth_chart_model import PlayerData
    from bucco.models.ml import injuries
    from bucco.models.player_inputs import _optimizer_options, marcel_rosters, on_rosters

    roster = marcel_rosters("mlb", path)
    with duckdb.connect(str(path), read_only=True) as con:
        positions = con.sql("select season, mlbam_id, position, games "
                            "from marts.player_position_games").df()
        matchups = con.sql("select season, team_id, opponent_id, games "
                           "from marts.team_matchups").df()
    batters = on_rosters(batter_projections(path=path), roster, "batter")
    pitchers = on_rosters(pitcher_projections(path=path), roster, "pitcher")
    return PlayerData(batters, pitchers, positions, source="learned", playing_time="optimized",
                      matchups=matchups, pitcher_playing_time="optimized",
                      optimizer_options=_optimizer_options(True, lo.DH_AGE_CREDIT, None),
                      injury_sims=injury_sims, leverage=so.LEVERAGE,
                      injury_probs=injuries.load_predictions(injuries.PREDICTIONS_OWN),
                      sim_cap=1.0)


def make_ml_il_sim_model():
    """Factory for the registry: `marcel_ml_il_sim` with no Marcel projection: the learned
    models' playing time and rates fitted from history alone (bucco.models.ml), defense as
    before. From 2012."""
    from bucco.models.depth_chart_model import DepthChartModel
    from bucco.models.player_inputs import IL_SIMS

    return DepthChartModel(load_ml_data(IL_SIMS), name="ml_il_sim")
