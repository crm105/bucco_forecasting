"""An organization pitching effect: a team-level component of team pitching, outside the pitcher
models (docs/R&D/staff_effect.md).

With actual innings, pitchers' errors are shared within a staff and a team's error carries into
the next season, while a pitcher's own error doesn't. The per-pitcher rate model sees a
team-level input only as noise in each pitcher's row and shrinks it, so the effect is fitted
where it lives, on teams:

* team error e9: actual minus projected pitching runs per 9 over the innings the team's pitchers
  threw for it (each pitcher's out-of-sample projected rate; unprojected pitchers count 0),
  centered by season;
* slope b, fitted on the seasons before (walk-forward), of a team's e9 on its e9 the season before
  (MIN_PAIRS pairs needed; 0 before), not below 0;
* effect in season t: b x e9 last full season, in runs per 9, credited as WAR on every inning the
  team's pitchers are allocated (runs_per_win of t). Centered by season, so it reorders teams and
  leaves the league total as it was.

The projected rates must be those of the pitcher fit in use, so the effect corrects that fit's
own persistent error. No look-ahead: last season's results and earlier seasons' slopes.
"""

from __future__ import annotations

import duckdb
import pandas as pd

from bucco.config import DUCKDB_PATH

MIN_PAIRS = 3
SHORTENED = {2020}


def previous(season: int) -> int:
    s = season - 1
    while s in SHORTENED:
        s -= 1
    return s


def team_error(rates: pd.DataFrame, pitched: pd.DataFrame) -> pd.DataFrame:
    """season, team_id, e9. rates: season, mlbam_id, ml_runs9; pitched: season, team_id,
    mlbam_id, ip, runs (actual runs above average)."""
    x = pitched[(pitched["ip"] > 0) & ~pitched["season"].isin(SHORTENED)].merge(
        rates.drop_duplicates(["season", "mlbam_id"]), on=["season", "mlbam_id"], how="left")
    x["err"] = x["runs"] - x["ip"] * x["ml_runs9"].fillna(0.0) / 9
    x = x[x["season"] >= int(rates["season"].min())]
    t = x.groupby(["season", "team_id"]).agg(err=("err", "sum"), ip=("ip", "sum")).reset_index()
    t["e9"] = t["err"] / t["ip"] * 9
    t["e9"] -= t.groupby("season")["e9"].transform("mean")
    return t[["season", "team_id", "e9"]]


def slopes(err: pd.DataFrame, targets) -> dict[int, float]:
    """target season -> b, from (e9 in s, e9 in previous(s)) pairs with s before the target."""
    lag = err.assign(season=err["season"].map(
        lambda s: s + 1 + (s + 1 in SHORTENED)))
    pairs = err.merge(lag, on=["season", "team_id"], suffixes=("", "_prev"))
    out = {}
    for t in targets:
        p = pairs[pairs["season"] < t]
        if p["season"].nunique() < MIN_PAIRS:
            out[t] = 0.0
            continue
        out[t] = max(0.0, float((p["e9"] * p["e9_prev"]).sum() / (p["e9_prev"] ** 2).sum()))
    return out


def table(rates: pd.DataFrame, path=DUCKDB_PATH) -> pd.DataFrame:
    """season, team_id, war_per_ip, b, e9_prev for every season with a previous one in `rates`
    (season, mlbam_id, ml_runs9: the pitcher fit's out-of-sample rates), through the upcoming."""
    with duckdb.connect(str(path), read_only=True) as con:
        pitched = con.sql("select season, team_id, mlbam_id, playing_time as ip, runs "
                          "from marts.player_team_seasons where part = 'pitching'").df()
        league = con.sql("select season, runs_per_win from marts.league_seasons").df()
    err = team_error(rates, pitched)
    targets = sorted(s for s in rates["season"].unique() if s not in SHORTENED)
    b = slopes(err, targets)
    prev = err.rename(columns={"e9": "e9_prev"})
    rows = []
    for t in targets:
        e = prev[prev["season"] == previous(t)]
        if e.empty:
            continue
        rows.append(e.assign(season=t, b=b[t]))
    out = pd.concat(rows, ignore_index=True).merge(league, on="season", how="left")
    if out["runs_per_win"].isna().any():          # the upcoming season: last known value
        out["runs_per_win"] = out["runs_per_win"].fillna(
            league.sort_values("season")["runs_per_win"].iloc[-1])
    u9 = out["b"] * out["e9_prev"]
    out["war_per_ip"] = (u9 - u9.groupby(out["season"]).transform("mean")) / 9 \
        / out["runs_per_win"]
    return out[["season", "team_id", "war_per_ip", "b", "e9_prev"]]


def apply(pitching: pd.DataFrame, team_pit: pd.Series, table_: pd.DataFrame, season: int
          ) -> tuple[pd.DataFrame, pd.Series]:
    """(pitching allocations with the effect credited per inning, team pitching WAR plus it).
    pitching: team_id, mlbam_id, ip, war; team_pit: pitching WAR per team_id."""
    rate = table_[table_["season"] == season].set_index("team_id")["war_per_ip"]
    out = pitching.copy()
    add = out["ip"] * out["team_id"].map(rate).fillna(0.0)
    out["war"] = out["war"] + add
    by_team = add.groupby(out["team_id"]).sum()
    return out, team_pit.add(by_team, fill_value=0.0).reindex(team_pit.index)
