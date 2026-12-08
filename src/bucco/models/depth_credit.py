"""Value a team's replacement-level pitching innings by its organization's depth.

The staff optimizer leaves the innings no rostered pitcher covers (about 240 a team) to a
replacement-level placeholder (mlbam_id -1) at 0 WAR. The pitchers who really throw them,
call-ups and depth, do better by an amount that varies by organization. This values them by
what we project for that depth:

* depth quality q: the mean projected WAR per inning of the organization's ten best depth
  pitchers (marts.organization_depth, rated by the learned models' off-roster rates), minus
  that season's mean over teams;
* slope b, fitted on the seasons before (walk-forward), on what happened: each team's WAR per
  inning from pitchers who were not on its Opening Day 40-man roster, season-centered, against
  q, weighted by those innings (MIN_SEASONS seasons needed; 0 before), and not below 0;
* credit per placeholder inning: b x q. Centered by season, so it reorders teams and leaves the
  league total as it was.

No look-ahead: preseason rosters and projections for q, earlier seasons for b.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from bucco.config import DUCKDB_PATH

TOP = 10
MIN_SEASONS = 3
SHORTENED = {2020}


def depth_quality(rates: pd.DataFrame, path=DUCKDB_PATH) -> pd.DataFrame:
    """season, team_id, q (season-centered) from off-roster rates (season, mlbam_id, rate: WAR
    per inning) of each organization's depth pitchers."""
    with duckdb.connect(str(path), read_only=True) as con:
        depth = con.sql("select season, team_id, mlbam_id from marts.organization_depth "
                        "where player_type = 'pitcher'").df()
    pool = depth.merge(rates.drop_duplicates(["season", "mlbam_id"])[
        ["season", "mlbam_id", "rate"]], on=["season", "mlbam_id"])
    q = pool.groupby(["season", "team_id"])["rate"].apply(
        lambda r: r.nlargest(TOP).mean()).rename("q").reset_index()
    q["q"] = q["q"] - q.groupby("season")["q"].transform("mean")
    return q


def fill_in_rates(path=DUCKDB_PATH) -> pd.DataFrame:
    """season, team_id, fill_ip, fill_rate (season-centered WAR per inning) of each team's
    pitchers who were not on its Opening Day 40-man roster."""
    from bucco.models.player_inputs import preseason_rosters

    with duckdb.connect(str(path), read_only=True) as con:
        act = con.sql("select season, team_id, mlbam_id, playing_time as ip, war from "
                      "marts.player_team_seasons where part = 'pitching' "
                      "and playing_time > 0").df()
    roster = preseason_rosters("mlb", path)[["season", "team_id", "mlbam_id"]].drop_duplicates()
    x = act.merge(roster.assign(on=1), on=["season", "team_id", "mlbam_id"], how="left")
    x = x[x["on"].isna()]
    t = x.groupby(["season", "team_id"])[["ip", "war"]].sum().reset_index()
    t["fill_rate"] = t["war"] / t["ip"]
    lg = t.groupby("season").apply(lambda g: g["war"].sum() / g["ip"].sum(),
                                   include_groups=False)
    t["fill_rate"] = t["fill_rate"] - t["season"].map(lg)
    return t.rename(columns={"ip": "fill_ip"})[["season", "team_id", "fill_ip", "fill_rate"]]


def slopes(q: pd.DataFrame, fill: pd.DataFrame, seasons) -> dict[int, float]:
    """season -> b fitted on the seasons before it (weighted least squares through 0, floored
    at 0)."""
    x = q.merge(fill, on=["season", "team_id"])
    x = x[~x["season"].isin(SHORTENED)]
    out = {}
    for s in seasons:
        h = x[x["season"] < s]
        if h["season"].nunique() < MIN_SEASONS:
            out[s] = 0.0
            continue
        w = h["fill_ip"]
        b = float(np.sum(w * h["q"] * h["fill_rate"]) / np.sum(w * h["q"] ** 2))
        out[s] = max(b, 0.0)            # better depth never counts against a team
    return out


def credit(rates: pd.DataFrame, path=DUCKDB_PATH) -> pd.DataFrame:
    """season, team_id, war_per_ip: the WAR to credit per placeholder inning."""
    q = depth_quality(rates, path)
    b = slopes(q, fill_in_rates(path), sorted(q["season"].unique()))
    q["b"] = q["season"].map(b)
    q["war_per_ip"] = q["b"] * q["q"]
    return q[["season", "team_id", "war_per_ip", "b", "q"]]


def apply(pitching: pd.DataFrame, team_pit: pd.Series, table: pd.DataFrame, season: int
          ) -> tuple[pd.DataFrame, pd.Series]:
    """(pitching allocations with the placeholder's WAR credited, team pitching WAR plus the
    credit). pitching: team_id, mlbam_id, ip, war; team_pit: pitching WAR per team_id."""
    rate = table[table["season"] == season].set_index("team_id")["war_per_ip"]
    out = pitching.copy()
    ph = out["mlbam_id"] == -1
    add = out.loc[ph, "ip"] * out.loc[ph, "team_id"].map(rate).fillna(0.0)
    out.loc[ph, "war"] = out.loc[ph, "war"] + add
    by_team = add.groupby(out.loc[ph, "team_id"]).sum()
    return out, team_pit.add(by_team, fill_value=0.0).reindex(team_pit.index)
