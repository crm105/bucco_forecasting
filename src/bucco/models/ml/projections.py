"""Player projections from the learned models alone, and the frontier's player data.

Every player on an Opening Day 40-man roster from FIRST_SEASON gets:

* hitters: PA and offense runs per 600 PA from the learned models (bucco.models.ml.hitters);
  defense: the positional adjustment from his last three MLB seasons (weighted 5/4/3 by PA),
  replaced by the mean of Steamer's and ZiPS's projected Def per PA where they have one, then
  our Statcast fielding where he has some, half of it from Defensive Runs Saved for
  non-catchers (bucco.models.player_value); baserunning (shown only:
  offense already includes it) his plain three-season average per 600 PA. WAR = (offense +
  defense + replacement runs) / runs per win, at the league constants of the season before.
* pitchers: innings and FIP-based runs above average per 9 from the learned models
  (bucco.models.ml.pitchers); start share his starts over games, the last three seasons weighted
  5/4/3, each start counted by its length so an opener's one-inning start is not a start
  (ml_pitcher_features.start_share_w3); starts and batters faced per inning his three-season
  totals (MLB and minors); replacement level by start share; the staff
  optimizer's start penalty fitted on earlier seasons (bucco.models.innings).

`load_ml_data` runs them through the lineup and staff optimizers over learned injured-list
draws (bucco.models.ml.injuries) for the frontier, ml_il_sim_depth.

Players on no preseason roster get the same rates (the learned rate models cover everyone with a
history) and no playing time: they stay out of the forecast and are scored by `bucco evaluate`
(`off_roster_rates`, PlayerData.rates). Rostered players with no MLB or minor-league line in the
four seasons before get no projection (replacement level fills their time), except
international signings (bucco.models.ml.international).
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from bucco.config import DUCKDB_PATH
from bucco.models import player_value as pv

FIRST_SEASON = 2012
POS_WEIGHTS = pv.POS_WEIGHTS                # 5/4/3: the positional adjustment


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
    """Hitter projections before outside defense (with an approximate wRC+): preds (season,
    mlbam_id, ml_pa, ml_off600), ids
    (season, mlbam_id, player_name, age, y1-y3_bsr600 and y1-y3_mlb_pa), pos (positional_rates)
    and league_seasons."""
    b = preds.dropna(subset=["ml_pa"]).merge(ids, on=["season", "mlbam_id"], how="left") \
        .merge(pos, on=["season", "mlbam_id"], how="left")
    b = b[b["season"] >= FIRST_SEASON].reset_index(drop=True)
    lg = pv.prior_league(b, league)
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
    # approximate, as Marcel's: 100 x (1 + batting runs per PA / league runs per PA), no park
    bat_rate = (out["off_runs"] - out["bsr"]) / pa.where(pa > 0)
    out["wrc_plus"] = 100.0 * (1.0 + bat_rate / lg["runs_per_pa"].to_numpy())
    return out


def batter_projections(preds: pd.DataFrame | None = None, path=DUCKDB_PATH,
                       drs_weight: float | None = None,
                       play_outfield: bool = False) -> pd.DataFrame:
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
    out = pv.apply_external_def(out, external_def_rates(path=path), league)
    out = pv.apply_fielding_rates(out, statcast_fielding_rates(path), league)
    out = _with_drs(out, drs_weight, league, path)
    return _with_play(out, league, path) if play_outfield else out


def _with_drs(batters: pd.DataFrame, weight: float, league: pd.DataFrame,
              path=DUCKDB_PATH) -> pd.DataFrame:
    """batters with `weight` of non-catchers' fielding from Defensive Runs Saved
    (player_value.apply_drs_blend; None: player_inputs.DRS_WEIGHT; unchanged when 0)."""
    from bucco.models.player_inputs import DRS_WEIGHT, drs_fielding_rates

    weight = DRS_WEIGHT if weight is None else weight
    if not weight:
        return batters

    return pv.apply_drs_blend(batters, drs_fielding_rates(path), league, weight)


def _with_play(batters: pd.DataFrame, league: pd.DataFrame, path=DUCKDB_PATH) -> pd.DataFrame:
    """batters with the outfield part of non-catchers' fielding from the play-level measure
    (player_value.apply_play_outfield; candidate, docs/R&D/fielding_play_model.md)."""
    from bucco.models.player_inputs import drs_fielding_rates, play_fielding_rates

    rates = play_fielding_rates(path, reg_pa=1000.0).merge(
        drs_fielding_rates(path)[["season", "mlbam_id", "is_catcher"]],
        on=["season", "mlbam_id"], how="left")
    return pv.apply_play_outfield(batters, rates, league)


def pitcher_frame(preds: pd.DataFrame, ids: pd.DataFrame, league: pd.DataFrame) -> pd.DataFrame:
    """Pitcher projections before the start penalty: preds (season, mlbam_id, ml_ip, ml_runs9),
    ids (season, mlbam_id, player_name, age, start_share_w3, tot3_start_eq, tot3_ip, tot3_bf) and
    league_seasons."""
    p = preds.dropna(subset=["ml_ip"]).merge(ids, on=["season", "mlbam_id"], how="left")
    p = p[p["season"] >= FIRST_SEASON].reset_index(drop=True)
    lg = pv.prior_league(p, league)
    ip = p["ml_ip"].astype(float)
    per_ip = p["tot3_ip"].where(p["tot3_ip"] > 0)
    share = p["start_share_w3"].fillna(0.0).clip(0.0, 1.0)
    rate = p["ml_runs9"].fillna(0.0) / 9.0
    out = pd.DataFrame({
        "season": p["season"], "mlbam_id": p["mlbam_id"], "player_name": p["player_name"],
        "age": p["age"], "role": np.where(share >= 0.5, "SP", "RP"), "ip": ip,
        "gs": (p["tot3_start_eq"] / per_ip).fillna(0.0) * ip,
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
        ids = con.sql("select season, mlbam_id, player_name, age, start_share_w3, tot3_start_eq, "
                      "tot3_ip, tot3_bf from marts.ml_pitcher_features").df()
        history = con.sql("select * from marts.player_pitching_seasons").df()
    out = pitcher_frame(preds, ids, _league(path))
    penalty = inn.start_penalties(history, "pitching_runs_neutral", out["season"])
    out["start_penalty"] = out["season"].map(penalty)
    return out


NOMINAL = {"batting": 600.0, "pitching": 180.0}     # playing time a rate is computed at


def off_roster_rates(roster: pd.DataFrame, path=DUCKDB_PATH,
                     drs_weight: float | None = None,
                     play_outfield: bool = False) -> dict[str, pd.DataFrame]:
    """PlayerData.rates: every player with a learned rate who is on no preseason roster (season,
    mlbam_id, rate: WAR per PA or inning, runs_rate: offense runs per PA or runs above average per
    inning), computed as for a rostered player at a nominal playing time. Players the learned
    rate models do not cover (no history) get none."""
    from bucco.models.ml import hitters as mlh
    from bucco.models.ml import pitchers as mlp
    from bucco.models.player_inputs import external_def_rates, statcast_fielding_rates

    keys = ["season", "mlbam_id"]

    def off(frame, kind):
        on = roster.loc[roster["player_type"] == kind, keys].drop_duplicates().assign(_on=True)
        x = frame.merge(on, on=keys, how="left")
        return x[x["_on"].isna()].drop(columns="_on")

    league = _league(path)
    with duckdb.connect(str(path), read_only=True) as con:
        bids = con.sql("select season, mlbam_id, player_name, age, "
                       + ", ".join(f"y{k}_bsr600, y{k}_mlb_pa" for k in (1, 2, 3))
                       + " from marts.ml_batter_features").df()
        pids = con.sql("select season, mlbam_id, player_name, age, start_share_w3, tot3_start_eq, "
                       "tot3_ip, tot3_bf from marts.ml_pitcher_features").df()
    off_b = off(mlh.load_offense_all().dropna(subset=["ml_off600"]), "batter") \
        .assign(ml_pa=NOMINAL["batting"])
    b = batter_frame(off_b, bids, positional_rates(path), league)
    b = pv.apply_external_def(b, external_def_rates(path=path), league)
    b = pv.apply_fielding_rates(b, statcast_fielding_rates(path), league)
    b = _with_drs(b, drs_weight, league, path)
    if play_outfield:
        b = _with_play(b, league, path)
    off_p = off(mlp.load_rate_all(mlp.PREDICTIONS_OWN)
                .dropna(subset=["ml_runs9"]), "pitcher") \
        .assign(ml_ip=NOMINAL["pitching"])
    p = pitcher_frame(off_p, pids, league)
    return {"batting": pd.DataFrame({"season": b["season"], "mlbam_id": b["mlbam_id"],
                                     "rate": b["war"] / b["pa"],
                                     "runs_rate": b["off_runs"] / b["pa"]}),
            "pitching": pd.DataFrame({"season": p["season"], "mlbam_id": p["mlbam_id"],
                                      "rate": p["war"] / p["ip"],
                                      "runs_rate": p["runs_per_ip"]})}


def placed_predictions(roster: pd.DataFrame, path=DUCKDB_PATH
                       ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The saved learned predictions (hitters, pitchers), plus learned playing time for anyone on
    `roster` in the upcoming season the saved ones leave out, such as a player put on a team by
    a what-if roster move (bucco.models.ml.signings, placed on his roster team)."""
    from bucco.models.ml import hitters as mlh
    from bucco.models.ml import pitchers as mlp
    from bucco.models.ml import signings

    out = []
    for kind, preds, col, predict in (
            ("batter", mlh.load_predictions(mlh.PREDICTIONS_OWN), "ml_pa", signings.hitter_pa),
            ("pitcher", mlp.load_predictions(path=mlp.PREDICTIONS_OWN), "ml_ip",
             signings.pitcher_ip)):
        season = int(preds["season"].max())
        have = set(preds.loc[(preds["season"] == season) & preds[col].notna(), "mlbam_id"])
        r = roster[(roster["season"] == season) & (roster["player_type"] == kind)]
        missing = r[~r["mlbam_id"].isin(have)][["mlbam_id", "team_id"]] \
            .drop_duplicates("mlbam_id")
        if len(missing) and signings.model_path(kind).exists():
            placed = predict(season, missing, roster, path).drop(columns="team_id")
            preds = pd.concat([preds[~((preds["season"] == season)
                                       & preds["mlbam_id"].isin(set(placed["mlbam_id"])))],
                               placed.assign(season=season)], ignore_index=True)
        out.append(preds)
    return out[0], out[1]


def load_ml_data(injury_sims: int, path=DUCKDB_PATH, drs_weight: float | None = None,
                 play_outfield: bool = False):
    """PlayerData for the frontier (ml_il_sim_depth): the learned projections on each team's
    Opening Day 40-man roster, international signings' first season from their contracts
    (bucco.models.ml.international), both optimizers re-run over the learned injured-list draws
    (`injury_sims` per team-season), each batter capped at his drawn PA anchor, aging hitters
    credited at DH, reliever leverage, each team's replacement-level innings valued by its
    organization's projected depth (bucco.models.depth_credit); anyone a roster move puts on a
    team gets learned playing time there (`placed_predictions`); rates for players on no roster
    (`off_roster_rates`). Non-catchers' fielding is half Statcast, half Defensive Runs Saved
    (`drs_weight`, default player_inputs.DRS_WEIGHT; docs/R&D/fielding.md). `play_outfield`
    (candidate): the outfield part from the play-level measure (`_with_play`)."""
    from bucco.models import depth_credit
    from bucco.models import lineup_optimizer as lo
    from bucco.models import staff_optimizer as so
    from bucco.models.depth_chart_model import PlayerData
    from bucco.models.ml import injuries
    from bucco.models.ml import international as intl
    from bucco.models.player_inputs import on_rosters, preseason_rosters

    roster = preseason_rosters("mlb", path)
    with duckdb.connect(str(path), read_only=True) as con:
        positions = con.sql("select season, mlbam_id, position, games "
                            "from marts.player_position_games").df()
        matchups = con.sql("select season, team_id, opponent_id, games "
                           "from marts.team_matchups").df()
    bat_preds, pit_preds = placed_predictions(roster, path)
    bat_preds, pit_preds = intl.adjust(bat_preds, pit_preds, path)
    batters = on_rosters(batter_projections(bat_preds, path, drs_weight, play_outfield), roster,
                         "batter")
    pitchers = on_rosters(pitcher_projections(pit_preds, path), roster, "pitcher")
    rates = off_roster_rates(roster, path, drs_weight, play_outfield)
    return PlayerData(batters, pitchers, positions, source="learned", matchups=matchups,
                      optimizer_options={**lo.RELATIVE, "dh_age": lo.DH_AGE_CREDIT},
                      injury_sims=injury_sims, leverage=so.LEVERAGE,
                      injury_probs=injuries.load_predictions(injuries.PREDICTIONS_OWN),
                      sim_cap=1.0, rates=rates,
                      depth_credit=depth_credit.credit(rates["pitching"], path))


def make_ml_il_sim_depth_model():
    """Factory for the registry: the frontier (see `load_ml_data`). From 2012."""
    from bucco.models.depth_chart_model import DepthChartModel
    from bucco.models.player_inputs import IL_SIMS

    return DepthChartModel(load_ml_data(IL_SIMS), name="ml_il_sim_depth")


def make_ml_il_sim_depth_play_model():
    """Factory for the registry: candidate, the frontier with the outfield part of fielding from
    the play-level measure (docs/R&D/fielding_play_model.md)."""
    from bucco.models.depth_chart_model import DepthChartModel
    from bucco.models.player_inputs import IL_SIMS

    return DepthChartModel(load_ml_data(IL_SIMS, play_outfield=True), name="ml_il_sim_depth_play")
