"""Pitching value beyond FIP, the first three tests (docs/R&D/pitching_value_beyond_fip.md).

Each measure is pitching runs saved against the season's league (positive is good, summing to
zero over the league), from MLB Statcast plate appearances (regular season, 2016-26 without
2020; data/cache/savant/pitches) and the marts:

* fip: FIP-based pitching runs as now (pitching_runs, and pitching_runs_neutral, park-neutral);
* xfip: fip with home runs replaced by fly balls and pop-ups x the league's home runs per fly
  ball and pop-up;
* xwoba: Statcast expected wOBA against (actual strikeouts, walks, hit batters; each batted ball
  the league's value for its exit speed and launch angle), in runs: -(xwOBA - league) / wOBA
  scale per plate appearance;
* woba: the same with actual outcomes (includes his fielders and luck on balls in play);
* ra9: actual runs allowed against the league's per inning (includes fielding and sequencing).

1. Description: team-season wins (centered) on the team's batting WAR and each measure's team
   pitching runs / runs per win, both centered. Batting WAR includes fielding runs, so for woba
   and ra9 (which also carry fielding) a second fit uses batting without fielding.
2. Stability: each measure per 100 batters faced, this season against the next for pitchers with
   MIN_PA+ in both, weighted.
3. Prediction: each measure this season against next season's runs allowed per 100 batters
   faced (ra9), and against next season's xwoba.

    uv run python scripts/pitching_value_metrics.py
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from bucco.config import DUCKDB_PATH

PITCHES = "data/cache/savant/pitches/*.parquet"
SEASONS = [s for s in range(2016, 2027) if s != 2020]
MIN_PA = 200
MEASURES = ["fip", "fip_neutral", "xfip", "xwoba", "woba", "ra9"]


def statcast() -> pd.DataFrame:
    """Plate appearances summed by season, pitcher and fielding team."""
    q = f"""
        select game_year as season, pitcher as mlbam_id,
               case when inning_topbot = 'Top' then home_team else away_team end as team_abbr,
               sum(woba_denom) as pa, sum(woba_value) as woba,
               sum(case when woba_denom = 1 then coalesce(estimated_woba_using_speedangle,
                   woba_value) end) as xwoba,
               sum(case when bb_type in ('fly_ball', 'popup') then 1 else 0 end) as fbpu,
               sum(case when events = 'home_run' then 1 else 0 end) as hr
        from '{PITCHES}'
        where game_type = 'R' and events is not null and game_year <> 2020
        group by 1, 2, 3"""
    return duckdb.sql(q).df()


def load():
    pa = statcast()
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        lg = con.sql("select season, woba_scale, runs_per_win, ra9 from marts.league_seasons").df()
        ps = con.sql("select season, mlbam_id, sum(ip) as ip, sum(runs) as runs, sum(hr) as hr_m, "
                     "sum(pitching_runs) as fip, sum(pitching_runs_neutral) as fip_neutral "
                     "from marts.player_pitching_seasons group by 1, 2").df()
        teams = con.sql("select t.season, t.team_id, t.team_abbr, t.win_pct * 162 as wins, "
                        "t.runs_allowed, w.batting_war, w.pitching_war "
                        "from marts.team_seasons t join marts.team_war_seasons w "
                        "using (season, team_id)").df()
        fld = con.sql("select season, team_id, sum(fielding_runs) as fld from "
                      "marts.player_team_seasons where part = 'batting' group by 1, 2").df()
        share = con.sql("select season, team_id, mlbam_id, share from marts.player_team_seasons "
                        "where part = 'pitching'").df()
    return pa, lg, ps, teams, fld, share


def pitcher_measures(pa, lg, ps) -> pd.DataFrame:
    """Per pitcher-season: pa and each measure in runs saved, centered to zero per season."""
    p = pa.groupby(["season", "mlbam_id"])[["pa", "woba", "xwoba", "fbpu", "hr"]].sum() \
        .reset_index().merge(ps, on=["season", "mlbam_id"]).merge(lg, on="season")
    p = p[p["season"].isin(SEASONS) & (p["pa"] > 0)].copy()
    tot = p.groupby("season")[["pa", "woba", "xwoba", "fbpu", "hr", "ip", "runs"]].transform("sum")
    p["woba"] = -(p["woba"] - tot["woba"] / tot["pa"] * p["pa"]) / p["woba_scale"]
    p["xwoba"] = -(p["xwoba"] - tot["xwoba"] / tot["pa"] * p["pa"]) / p["woba_scale"]
    p["xfip"] = p["fip"] + 13 / 9 * (p["hr"] - tot["hr"] / tot["fbpu"] * p["fbpu"])
    p["ra9"] = tot["runs"] / tot["ip"] * p["ip"] - p["runs"]
    for m in MEASURES:                                  # each sums to zero per season
        p[m] -= p.groupby("season")[m].transform("sum") * p["pa"] / tot["pa"]
    return p


def wls(y, X, w=None):
    X = np.column_stack([np.ones(len(y)), X])
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    sw = np.sqrt(w / w.sum())
    b = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    r = y - X @ b
    r2 = 1 - np.average(r ** 2, weights=w) / np.average((y - np.average(y, weights=w)) ** 2,
                                                         weights=w)
    return b, r2, float(np.sqrt(np.average(r ** 2, weights=w)))


def describe(p, teams, fld, share, lg) -> None:
    t = teams[teams["season"].isin(SEASONS)].merge(fld, on=["season", "team_id"], how="left") \
        .merge(lg[["season", "runs_per_win"]], on="season")
    t["fld"] = t["fld"].fillna(0.0) / t["runs_per_win"]
    sh = share.merge(p[["season", "mlbam_id", *MEASURES]], on=["season", "mlbam_id"])
    for m in MEASURES:
        sh[m] = sh[m] * sh["share"]
    tm = sh.groupby(["season", "team_id"])[MEASURES].sum().reset_index()
    t = t.merge(tm, on=["season", "team_id"])
    for m in MEASURES:
        t[m] = t[m] / t["runs_per_win"]
    t["bat_nofld"] = t["batting_war"] - t["fld"]
    t["ra_team"] = -(t["runs_allowed"] - t.groupby("season")["runs_allowed"].transform("mean")) \
        / t["runs_per_win"]
    cols = ["wins", "batting_war", "bat_nofld", "pitching_war", "ra_team", *MEASURES]
    for c in cols:
        t[c] = t[c] - t.groupby("season")[c].transform("mean")
    print(f"1. Same-season team wins ({len(t)} team-seasons, {SEASONS[0]}-{SEASONS[-1]}): wins on "
          "batting WAR + pitching runs saved / runs per win\n")
    print(f"   {'pitching measure':<26}{'batting':<12}{'R²':>7}{'RMSE':>7}{'b bat':>7}{'b pit':>7}")
    y = t["wins"].to_numpy()
    rows = [("pitching WAR (FIP, as now)", "batting_war", "pitching_war")]
    rows += [(m, "batting_war", m) for m in MEASURES]
    rows += [(m, "bat_nofld", m) for m in ("woba", "ra9", "ra_team")]
    rows += [("team runs allowed", "batting_war", "ra_team")]
    for name, bat, pit in rows:
        b, r2, e = wls(y, t[[bat, pit]].to_numpy())
        label = "with fielding" if bat == "batting_war" else "no fielding"
        print(f"   {name:<26}{label:<12}{r2:>7.3f}{e:>7.2f}{b[1]:>7.2f}{b[2]:>7.2f}")


def nxt(s):
    return s + 1 + (s + 1 == 2020)


def stability(p) -> None:
    rate = p[["season", "mlbam_id", "pa"]].copy()
    for m in MEASURES:
        rate[m] = p[m] / p["pa"] * 100
    a = rate[rate["pa"] >= MIN_PA]
    b = a.assign(season=a["season"].map(nxt))
    x = a.merge(b, on=["season", "mlbam_id"], suffixes=("_t1", "_t0"))
    w = 2 / (1 / x["pa_t0"] + 1 / x["pa_t1"])
    print(f"\n2-3. Pitchers with {MIN_PA}+ batters faced in consecutive seasons ({len(x)} pairs),"
          " runs saved per 100 batters, weighted\n")
    print(f"   {'measure this season':<22}{'sd':>6}{'r same, next':>14}{'R² next ra9':>13}"
          f"{'R² next xwoba':>15}{'R² next fip':>13}")
    for m in MEASURES:
        r = np.corrcoef(x[f"{m}_t0"] * np.sqrt(w), x[f"{m}_t1"] * np.sqrt(w))[0, 1]
        out = []
        for target in ("ra9", "xwoba", "fip"):
            _, r2, _ = wls(x[f"{target}_t1"].to_numpy(), x[[f"{m}_t0"]].to_numpy(), w)
            out.append(r2)
        sd = np.sqrt(np.average((x[f"{m}_t0"] - np.average(x[f"{m}_t0"], weights=w)) ** 2,
                                weights=w))
        print(f"   {m:<22}{sd:>6.2f}{r:>14.3f}{out[0]:>13.3f}{out[1]:>15.3f}{out[2]:>13.3f}")


def main() -> None:
    pa, lg, ps, teams, fld, share = load()
    p = pitcher_measures(pa, lg, ps)
    describe(p, teams, fld, share, lg)
    stability(p)


if __name__ == "__main__":
    main()
