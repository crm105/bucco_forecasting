"""Where the remaining team pitching error lives, and whether organizations' pitcher development,
measured in stuff rather than runs, persists and predicts it (docs/R&D/staff_effect.md).

1. Components. Each pitcher's surprise per component (strikeouts, walks, home runs, other: park-
   neutral runs from marts.player_pitching_seasons) against his own expectation: the previous
   three seasons' runs per inning (weights 5/4/3) with PRIOR_IP innings of league average (0)
   added. Summed to teams by innings thrown for them, in wins, centered by season. Reported: each
   component's spread, share of the total surprise's variance, correlation with the frontier's
   team pitching error (actual innings, eval_staff_team.py) and next-season persistence.

2. Development. Per pitcher, the change from last season in stuff (pitch_value v2's stuff runs per
   100 pitches) and primary fastball speed, less the league's mean change at his age; per team
   (his main team this season), the pitch-weighted mean over pitchers who stayed and pitchers who
   arrived. Reported: persistence of the team means, and whether last season's predict this
   season's frontier team pitching error (the frontier already uses last season's team error).

2015-2026 without 2020 (stuff grades from 2015).

    uv run python scripts/diagnose_org_development.py
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
from catcher_calling import team_error

from bucco.config import DUCKDB_PATH
from bucco.models.ml import pitch_value_v2 as v2

PITCHES = "data/cache/savant/pitches/*.parquet"
PRIOR_IP = 150.0
RUNS_PER_WIN = 10.0
PARTS = ["k", "bb", "hr", "other"]
KEY = ["season", "team_id"]


def prev(s: int) -> int:
    return s - 1 - (s - 1 == 2020)


def c(s: pd.Series, season: pd.Series) -> pd.Series:
    return s - s.groupby(season).transform("mean")


def persistence(t: pd.DataFrame, col: str) -> tuple[float, int]:
    lag = t.assign(season=t["season"].map(lambda s: s + 1 + (s + 1 == 2020)))[KEY + [col]]
    m = t.merge(lag, on=KEY, suffixes=("", "_p")).dropna(subset=[col, f"{col}_p"])
    return float(np.corrcoef(m[col], m[f"{col}_p"])[0, 1]), len(m)


def components() -> pd.DataFrame:
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        ps = con.sql("select season, mlbam_id, ip, k_runs_neutral as k, bb_runs_neutral as bb, "
                     "hr_runs_neutral as hr, other_runs_neutral as other "
                     "from marts.player_pitching_seasons where ip > 0").df()
        team_ip = con.sql("select season, team_id, mlbam_id, playing_time as ip "
                          "from marts.player_team_seasons where part = 'pitching' "
                          "and playing_time > 0").df()
    ps = ps.groupby(["season", "mlbam_id"], as_index=False).sum()
    exp = []
    for s in sorted(ps["season"].unique()):
        if s < 2015 or s == 2020:
            continue
        lags, w, acc = [], [5.0, 4.0, 3.0], None
        t = s
        for k in range(3):
            t = prev(t)
            lags.append(ps[ps["season"] == t].assign(wt=w[k]))
        h = pd.concat(lags)
        for p in PARTS:
            h[p] = h[p] * h["wt"]
        h["ipw"] = h["ip"] * h["wt"]
        acc = h.groupby("mlbam_id")[[*PARTS, "ipw"]].sum()
        e = acc[PARTS].div(acc["ipw"] + PRIOR_IP * 4.0, axis=0)     # runs per inning
        exp.append(e.add_suffix("_exp").assign(season=s).reset_index())
    exp = pd.concat(exp, ignore_index=True)
    x = ps.merge(exp, on=["season", "mlbam_id"], how="left").fillna(0.0)
    for p in PARTS:
        x[f"{p}_s"] = x[p] / x["ip"] - x[f"{p}_exp"]                 # surprise per inning
    t = team_ip[team_ip["season"].isin(exp["season"].unique())].merge(
        x[["season", "mlbam_id", *[f"{p}_s" for p in PARTS]]], on=["season", "mlbam_id"])
    for p in PARTS:
        t[p] = t[f"{p}_s"] * t["ip"]
    t = t.groupby(KEY)[PARTS].sum().reset_index()
    for p in PARTS:
        t[p] = c(t[p], t["season"]) / RUNS_PER_WIN
    t["total"] = t[PARTS].sum(axis=1)
    return t


def development() -> pd.DataFrame:
    g = v2.load_grades()[["season", "mlbam_id", "pv_n", "pv_stuff_rv100"]]
    velo = duckdb.sql(f"""
        with fb as (select game_year as season, pitcher as mlbam_id, pitch_type,
                           avg(release_speed) v, count(*) n
                    from '{PITCHES}' where game_type = 'R' and pitch_type in ('FF', 'SI')
                    group by all)
        select season, mlbam_id, arg_max(v, n) as velo from fb group by all""").df()
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        age = con.sql("select season, mlbam_id, age from marts.player_pitching_seasons").df()
        team = con.sql("select season, team_id, mlbam_id, playing_time as ip "
                       "from marts.player_team_seasons where part = 'pitching'").df()
    main = team.sort_values("ip").drop_duplicates(["season", "mlbam_id"], keep="last")
    x = g.merge(velo, on=["season", "mlbam_id"], how="left") \
        .merge(age.drop_duplicates(["season", "mlbam_id"]), on=["season", "mlbam_id"]) \
        .merge(main[["season", "mlbam_id", "team_id"]], on=["season", "mlbam_id"])
    last = x.assign(season=x["season"].map(lambda s: s + 1 + (s + 1 == 2020)))[
        ["season", "mlbam_id", "pv_n", "pv_stuff_rv100", "velo", "team_id"]]
    d = x.merge(last, on=["season", "mlbam_id"], suffixes=("", "_p"))
    d["w"] = np.minimum(d["pv_n"], d["pv_n_p"])
    d = d[d["w"] >= 200]
    d["age_b"] = d["age"].clip(21, 37).round()
    for col in ("pv_stuff_rv100", "velo"):
        ch = d[col] - d[f"{col}_p"]
        d[f"d_{col}"] = ch - ch.groupby([d["season"], d["age_b"]]).transform("mean")
    d["group"] = np.where(d["team_id"] == d["team_id_p"], "stayed", "arrived")
    rows = []
    for grp, sub in (("all", d), ("stayed", d[d["group"] == "stayed"]),
                     ("arrived", d[d["group"] == "arrived"])):
        for col in ("d_pv_stuff_rv100", "d_velo"):
            s = sub.dropna(subset=[col])
            t = (s[col] * s["w"]).groupby([s["season"], s["team_id"]]).sum() \
                / s["w"].groupby([s["season"], s["team_id"]]).sum()
            rows.append(t.rename(f"{col}:{grp}"))
    return pd.concat(rows, axis=1).reset_index()


def main() -> None:
    err = team_error()
    comp = components().merge(err, on=KEY)
    print(f"1. Team surprise against pitchers' own prior rates, by component ({len(comp)} "
          "team-seasons, wins)")
    var = (comp["total"] ** 2).sum()
    for p in [*PARTS, "total"]:
        r, n = persistence(comp, p)
        print(f"  {p:>5}: sd {comp[p].std():.2f}; share of total variance "
              f"{(comp[p] * comp['total']).sum() / var:+.2f}; corr with frontier team error "
              f"{np.corrcoef(comp[p], comp['err'])[0, 1]:+.2f}; next-season corr {r:+.2f} ({n})")
    dev = development().merge(err, on=KEY)
    print("\n2. Organization development (change in stuff runs per 100 and fastball speed, "
          "age-adjusted)")
    lag = dev.assign(season=dev["season"].map(lambda s: s + 1 + (s + 1 == 2020)))
    m = dev[KEY + ["err"]].merge(lag.drop(columns="err"), on=KEY)
    for col in [c_ for c_ in dev.columns if ":" in c_]:
        r, n = persistence(dev, col)
        same = dev[[col, "err"]].dropna()
        nxt = m[[col, "err"]].dropna()
        print(f"  {col:>26}: next-season corr {r:+.2f} ({n}); corr with team error same "
              f"season {np.corrcoef(same[col], same['err'])[0, 1]:+.2f}, next season "
              f"{np.corrcoef(nxt[col], nxt['err'])[0, 1]:+.2f} ({len(nxt)})")


if __name__ == "__main__":
    main()
