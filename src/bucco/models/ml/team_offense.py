"""The pitcher's team's projected offense as a pitcher input, for experiments
(docs/R&D/staff_effect.md, "Projected team batting explains most of the compression").

No mechanism: hitter projections carry nothing about a team's pitchers. Team offense stands in
for whatever good organizations do (payroll, front office, contention); the test is whether the
rate model can use the proxy.

team_off: for each pitcher and target season t, his Opening Day team's (od_team_id) projected
offense in wins, centered by season: the batters on its Opening Day 40-man roster, each one's
learned offense runs per 600 PA (bucco.models.ml.hitters' walk-forward predictions) times his
learned PA, summed. Frozen first stage: the hitter predictions are copied to FIRST_STAGE once, so
hitter refits do not change it. From 2012 (the first season of learned PA); missing before and
for pitchers without an Opening Day team. No look-ahead: preseason rosters and predictions made
before each season.
"""

from __future__ import annotations

import shutil

import duckdb
import pandas as pd

from bucco.config import CACHE_DIR, DUCKDB_PATH

FIRST_STAGE = CACHE_DIR / "derived" / "team_offense_first_stage.parquet"
FEATURES = ["team_off"]
RUNS_PER_WIN = 10.0


def first_stage() -> pd.DataFrame:
    """season, mlbam_id, ml_off600, ml_pa: the frozen hitter predictions."""
    if not FIRST_STAGE.exists():
        from bucco.models.ml import hitters

        shutil.copy(hitters.PREDICTIONS_OWN, FIRST_STAGE)
    return pd.read_parquet(FIRST_STAGE)


def team_offense(rosters: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """season, team_id, team_off (wins, centered by season) from preseason batter rosters
    (season, team_id, mlbam_id) and hitter predictions (season, mlbam_id, ml_off600, ml_pa)."""
    r = rosters[["season", "team_id", "mlbam_id"]].drop_duplicates().merge(
        pred, on=["season", "mlbam_id"])
    r["off"] = r["ml_off600"].fillna(0.0) * r["ml_pa"].fillna(0.0) / 600 / RUNS_PER_WIN
    t = r.groupby(["season", "team_id"])["off"].sum().rename("team_off").reset_index()
    t["team_off"] -= t.groupby("season")["team_off"].transform("mean")
    return t


def features(path=DUCKDB_PATH) -> pd.DataFrame:
    """season, mlbam_id, team_off for each pitcher with an Opening Day team."""
    with duckdb.connect(str(path), read_only=True) as con:
        status = con.sql("select season, mlbam_id, team_id, position "
                         "from marts.player_preseason_status").df()
        od = con.sql("select season, mlbam_id, od_team_id from marts.ml_pitcher_features "
                     "where od_team_id is not null").df()
    batters = status[status["position"] != "P"]
    t = team_offense(batters, first_stage())
    out = od.drop_duplicates(["season", "mlbam_id"]).merge(
        t, left_on=["season", "od_team_id"], right_on=["season", "team_id"])
    return out[["season", "mlbam_id", *FEATURES]]
