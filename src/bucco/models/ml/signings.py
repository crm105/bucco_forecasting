"""Learned playing time for a player on a team he is not on: free agents in the outlook, roster
moves in a what-if forecast.

The learned playing-time models (hitters' PA, pitchers' innings) predict rostered players, whose
team context (rank on the team and at his position, share of its role) comes from the team's
Opening Day 40-man roster. Here a player is placed on a team: his inputs are his own history and
learned rate, Opening Day status on the 40-man, and the team's roster with him on it for
the context; the upcoming season's fitted model (saved by `fit_and_save`) predicts. A player
already on a 40-man keeps his Opening Day injured-list status. Each
placement is scored on its own: candidates do not see each other.
"""

from __future__ import annotations

import duckdb
import joblib
import numpy as np
import pandas as pd

from bucco.config import DUCKDB_PATH
from bucco.models.ml import features as fx
from bucco.models.ml.core import opening_day


def model_path(kind: str):
    """Where the upcoming season's playing-time model of `kind` ("batter", "pitcher") is saved,
    next to the history-only predictions."""
    from bucco.models.ml import hitters as mlh
    from bucco.models.ml import pitchers as mlp

    base = mlh.PREDICTIONS_OWN if kind == "batter" else mlp.PREDICTIONS_OWN
    return base.with_name(base.stem + "_playing_time_model.joblib")


def save_model(kind: str, season: int, model, new_bat_slope: float = 0.0, path=None) -> None:
    """Save `model` (core.Fitted), the playing-time model for `season`, and for hitters the
    new-to-the-majors correction's PA per run (hitters.correct_new_bats)."""
    out = path or model_path(kind)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"season": int(season), "model": model, "new_bat_slope": float(new_bat_slope)},
                out)


def load_model(kind: str, path=None) -> dict:
    p = path or model_path(kind)
    if not p.exists():
        raise RuntimeError(f"{p} not found. Run `bucco fit-ml` first.")
    return joblib.load(p)


def _placed_rows(kind: str, season: int, placements: pd.DataFrame, roster: pd.DataFrame,
                 path) -> pd.DataFrame:
    """Model rows for every placement (mlbam_id, team_id) and its team's other rostered players,
    each placement its own group (`group`), with Opening Day flags; the placed player is marked
    `placed`."""
    with duckdb.connect(str(path), read_only=True) as con:
        status = con.sql("select season, mlbam_id, il_group "
                         "from marts.player_preseason_status").df()
    f = fx.load(kind, path)
    f = f[f["season"] == season]
    team = roster[(roster["season"] == season) & (roster["player_type"] == kind)]
    team = f.merge(team[["mlbam_id", "team_id"]], on="mlbam_id")
    groups = []
    for g, p in enumerate(placements.itertuples(index=False)):
        me = f[f["mlbam_id"] == p.mlbam_id]
        if me.empty:
            continue
        mates = team[(team["team_id"] == p.team_id) & (team["mlbam_id"] != p.mlbam_id)]
        both = pd.concat([mates, me.assign(team_id=p.team_id)], ignore_index=True)
        groups.append(both.assign(group=g, placed=(both["mlbam_id"] == p.mlbam_id).to_numpy()))
    if not groups:
        return pd.DataFrame()
    rows = opening_day(pd.concat(groups, ignore_index=True), status)
    placed = rows["placed"].to_numpy()
    rows.loc[placed, "on_40"] = 1.0       # injured-list flags as of Opening Day: none if unsigned
    # roster context groups by (season, team_id): one pseudo-team per placement
    rows["real_team_id"] = rows["team_id"]
    rows["team_id"] = rows["group"]
    return rows


def hitter_pa(season: int, placements: pd.DataFrame, roster: pd.DataFrame | None = None,
              path=DUCKDB_PATH, model: dict | None = None) -> pd.DataFrame:
    """Learned PA for each placement (mlbam_id, team_id) of a hitter on a team in `season`:
    mlbam_id, team_id, ml_pa, ml_off600. `roster` (preseason_rosters "mlb" by default): the teams'
    other hitters."""
    from bucco.models.ml import hitters as mlh
    from bucco.models.player_inputs import preseason_rosters

    saved = model or load_model("batter")
    if saved["season"] != season:
        raise ValueError(f"the saved hitter PA model is for {saved['season']}, not {season}")
    roster = roster if roster is not None else preseason_rosters("mlb", path)
    rows = _placed_rows("batter", season, placements, roster, path)
    if rows.empty:
        return pd.DataFrame(columns=["mlbam_id", "team_id", "ml_pa", "ml_off600"])
    off = mlh.load_offense_all()
    off = off[off["season"] == season].rename(columns={"ml_off600": "pred"})
    rows["mlb_prev"] = rows["y1_mlb_pa"]
    rows = mlh.pa_rows(rows, off, path)
    me = rows[rows["placed"]].reset_index(drop=True)
    pa = saved["model"].predict(me).clip(min=0.0)
    pa = np.clip(pa + saved["new_bat_slope"] * mlh._new_bat(me), 0.0, None)
    return pd.DataFrame({"mlbam_id": me["mlbam_id"], "team_id": me["real_team_id"],
                         "ml_pa": pa, "ml_off600": me["ml_off600"]})


def pitcher_ip(season: int, placements: pd.DataFrame, roster: pd.DataFrame | None = None,
               path=DUCKDB_PATH, model: dict | None = None) -> pd.DataFrame:
    """Learned innings for each placement (mlbam_id, team_id) of a pitcher on a team in
    `season`: mlbam_id, team_id, ml_ip, ml_runs9."""
    from bucco.models.ml import pitchers as mlp
    from bucco.models.ml import staff
    from bucco.models.player_inputs import preseason_rosters

    saved = model or load_model("pitcher")
    if saved["season"] != season:
        raise ValueError(f"the saved pitcher innings model is for {saved['season']}, not {season}")
    roster = roster if roster is not None else preseason_rosters("mlb", path)
    rows = _placed_rows("pitcher", season, placements, roster, path)
    if rows.empty:
        return pd.DataFrame(columns=["mlbam_id", "team_id", "ml_ip", "ml_runs9"])
    runs9 = mlp.load_rate_all()
    runs9 = runs9[runs9["season"] == season].rename(columns={"ml_runs9": "pred"})
    rows = mlp.innings_rows(rows, runs9)
    me = rows[rows["placed"]].reset_index(drop=True)
    groups = staff.groups_of(getattr(saved["model"], "cols", ()))
    if groups:                          # staff context on the new team (bucco.models.ml.staff)
        ctx = staff.placed(season, placements, groups, path).rename(
            columns={"team_id": "real_team_id"})
        me = me.drop(columns=[c for c in staff.names(groups) if c in me]).merge(
            ctx, on=["mlbam_id", "real_team_id"], how="left")
    me = _with_recent_form(me, season, getattr(saved["model"], "cols", ()))
    ip = saved["model"].predict(me).clip(min=0.0)
    return pd.DataFrame({"mlbam_id": me["mlbam_id"], "team_id": me["real_team_id"],
                         "ml_ip": ip, "ml_runs9": me["ml_runs9"]})


def _with_recent_form(me: pd.DataFrame, season: int, cols) -> pd.DataFrame:
    """The pitcher's late-season stuff (bucco.models.ml.recent_form) when the saved model takes
    it: his own, so it does not depend on the team."""
    from bucco.models.ml import recent_form

    if not set(recent_form.FEATURES) & set(cols):
        return me
    rf = recent_form.features()
    rf = rf[rf["season"] == season].drop(columns="season")
    return me.drop(columns=[c for c in recent_form.FEATURES if c in me]).merge(
        rf, on="mlbam_id", how="left")
