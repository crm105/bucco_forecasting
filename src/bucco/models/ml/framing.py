"""Catcher framing as a pitcher input (baseline: framing is also credited to catchers' fielding,
so the team total counts it twice; see the framing-neutral alternative in the R&D note).

For each pitcher and target season t, in runs per 9 innings:

* fr_team9: the framing of the catchers on his Opening Day team (od_team_id): each catcher on
  that team's preseason roster with catching innings in t-1 or t-2, his framing runs per out
  over those seasons shrunk by SHRINK_OUTS outs of average (0), weighted by those innings;
* fr_past9: the framing behind his own innings in t-1 to t-3: each team-season he pitched for,
  that team's catchers' framing per out that season (weighted by their catching innings), times
  27, averaged over his innings;
* fr_delta9: fr_team9 minus fr_past9, the change his strikeouts and walks should see.

Savant framing starts in 2016 (fielding run value from 2018, the older leaderboard for 2016-17),
so the inputs exist for targets from 2017 (fr_team9) and are missing before. No look-ahead:
preseason rosters and seasons before t only.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from bucco.config import DUCKDB_PATH

SHRINK_OUTS = 3000.0
FEATURES = ["fr_team9", "fr_past9", "fr_delta9"]


def _load(path):
    from bucco.models.player_inputs import marcel_rosters

    with duckdb.connect(str(path), read_only=True) as con:
        frame = con.sql("select season, mlbam_id, framing_runs, outs_c from "
                        "staging.stg_savant__fielding where outs_c > 0 "
                        "and framing_runs is not null").df()
        caught = con.sql("select season, team_id, mlbam_id, sum(innings) as innings "
                         "from staging.stg_mlb__fielding where position = 'C' and innings > 0 "
                         "group by all").df()
        pitched = con.sql("select season, team_id, mlbam_id, playing_time as ip "
                          "from marts.player_team_seasons where part = 'pitching' "
                          "and playing_time > 0").df()
        od = con.sql("select season, mlbam_id, od_team_id from marts.ml_pitcher_features "
                     "where od_team_id is not null").df()
    rosters = marcel_rosters("mlb", path)
    return frame, caught, pitched, od, rosters[rosters["player_type"] == "batter"]


def team_actual(frame: pd.DataFrame, caught: pd.DataFrame) -> pd.DataFrame:
    """season, team_id, fr9: the team's catchers' framing that season, runs per 9 innings."""
    c = caught.merge(frame, on=["season", "mlbam_id"])
    c["per_out"] = c["framing_runs"] / c["outs_c"]
    t = c.groupby(["season", "team_id"]).apply(
        lambda g: np.average(g["per_out"], weights=g["innings"]) * 27, include_groups=False)
    return t.rename("fr9").reset_index()


def team_upcoming(frame: pd.DataFrame, caught: pd.DataFrame, rosters: pd.DataFrame
                  ) -> pd.DataFrame:
    """season, team_id, fr_team9 from the preseason roster's catchers (seasons before only)."""
    f = frame.set_index(["season", "mlbam_id"])
    inn = caught.groupby(["season", "mlbam_id"])["innings"].sum()
    r = rosters[["season", "team_id", "mlbam_id"]].drop_duplicates().copy()
    runs = outs = innings = 0.0
    for k in (1, 2):
        idx = pd.MultiIndex.from_arrays([r["season"] - k, r["mlbam_id"]])
        p = f.reindex(idx)
        runs = runs + p["framing_runs"].fillna(0).to_numpy()
        outs = outs + p["outs_c"].fillna(0).to_numpy()
        innings = innings + inn.reindex(idx).fillna(0).to_numpy()
    r["rate"] = runs / (outs + SHRINK_OUTS) * 27
    r["w"] = innings
    r = r[r["w"] > 0]
    t = r.groupby(["season", "team_id"]).apply(
        lambda g: np.average(g["rate"], weights=g["w"]), include_groups=False)
    return t.rename("fr_team9").reset_index()


def features(path=DUCKDB_PATH) -> pd.DataFrame:
    """season, mlbam_id and FEATURES for each pitcher with an Opening Day team or a history."""
    frame, caught, pitched, od, rosters = _load(path)
    actual = team_actual(frame, caught)
    p = pitched.merge(actual, on=["season", "team_id"])
    past = []
    for k in (1, 2, 3):
        q = p.assign(season=p["season"] + k)
        past.append(q[["season", "mlbam_id", "ip", "fr9"]])
    past = pd.concat(past).groupby(["season", "mlbam_id"]).apply(
        lambda g: np.average(g["fr9"], weights=g["ip"]), include_groups=False)
    past = past.rename("fr_past9").reset_index()
    up = od.merge(team_upcoming(frame, caught, rosters),
                  left_on=["season", "od_team_id"], right_on=["season", "team_id"])
    out = up[["season", "mlbam_id", "fr_team9"]].merge(past, on=["season", "mlbam_id"],
                                                        how="outer")
    out["fr_delta9"] = out["fr_team9"] - out["fr_past9"]
    return out[["season", "mlbam_id", *FEATURES]]
