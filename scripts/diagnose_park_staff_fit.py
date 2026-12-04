"""Park x pitcher type: do park-neutral numbers mis-state pitchers whose type a park helps or hurts
more than average (a fly-ball pitcher in a home-run park)? (docs/R&D/staff_effect.md)

Park factors are league averages per event, so a fly-ball pitcher's home runs are inflated more
than the factor says in a home-run park, and his neutral line is still too high there. A
pitcher who stays has the same bias in his history and his outcome, so it should show mainly
when his home park changes.

Per pitcher-season (30+ IP, the frontier's out-of-sample rate, 2016-26):
* type, before the season: fly-ball share air_outs / (ground_outs + air_outs) and strikeout rate,
  pooled over his previous three seasons (batters faced weighted), centered by season;
* park: log HR factor (marts.park_factors) of his main team this season, and its change from
  his main team's the season before (0 if he stayed);
* error: actual minus predicted runs saved per 9 (centered, innings-weighted).
Regressions of the error on type x park, with t robust to pitcher clustering ignored (shown as
a guide). Then the same at team level: the frontier's team error (actual innings) on the staff's
innings-weighted type x its park's HR factor.

    PYTHONPATH=scripts uv run python scripts/diagnose_park_staff_fit.py
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
from catcher_calling import team_error
from eval_recent_grades import EXP, wls

from bucco.config import DUCKDB_PATH


def prev(s: int) -> int:
    return s - 1 - (s - 1 == 2020)


def load() -> pd.DataFrame:
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        ps = con.sql("select season, mlbam_id, bf, so, ground_outs, air_outs "
                     "from marts.player_pitching_seasons").df()
        team = con.sql("select season, team_id, mlbam_id, playing_time as ip "
                       "from marts.player_team_seasons where part = 'pitching' "
                       "and playing_time > 0").df()
        pf = con.sql("select season, team_id, ln(pf_hr) as lpf_hr from marts.park_factors").df()
    ps = ps.groupby(["season", "mlbam_id"], as_index=False).sum()
    hist = []
    for s in range(2016, 2027):
        if s == 2020:
            continue
        lags, t = [], s
        for _ in range(3):
            t = prev(t)
            lags.append(ps[ps["season"] == t])
        h = pd.concat(lags).groupby("mlbam_id")[["bf", "so", "ground_outs", "air_outs"]].sum()
        h = h[h["bf"] >= 100]
        hist.append(pd.DataFrame({
            "season": s, "fb": h["air_outs"] / (h["ground_outs"] + h["air_outs"]),
            "k": h["so"] / h["bf"]}).reset_index())
    hist = pd.concat(hist, ignore_index=True)
    for c in ("fb", "k"):
        hist[c] -= hist.groupby("season")[c].transform("mean")
    main = team.sort_values("ip").drop_duplicates(["season", "mlbam_id"], keep="last") \
        .merge(pf, on=["season", "team_id"], how="left")
    last = main.assign(season=main["season"].map(lambda s: s + 1 + (s + 1 == 2020)))[
        ["season", "mlbam_id", "lpf_hr", "team_id"]].rename(
        columns={"lpf_hr": "lpf_prev", "team_id": "team_prev"})
    x = hist.merge(main[["season", "mlbam_id", "team_id", "lpf_hr"]], on=["season", "mlbam_id"]) \
        .merge(last, on=["season", "mlbam_id"], how="left")
    x["moved"] = x["team_prev"].notna() & (x["team_prev"] != x["team_id"])
    x["dpf"] = (x["lpf_hr"] - x["lpf_prev"]).where(x["moved"], 0.0).fillna(0.0)
    return x, team, pf


def pitcher_level(x: pd.DataFrame) -> None:
    rate = pd.read_parquet(EXP / "frontier_rate.parquet").merge(
        pd.read_parquet(EXP / "frontier_rate_rows.parquet")[["season", "mlbam_id", "y", "vol"]],
        on=["season", "mlbam_id"])
    rate = rate[(rate["vol"] >= 30) & rate["y"].notna()].copy()
    for c in ("y", "ml_runs9"):
        rate[c] = rate[c] - (rate[c] * rate["vol"]).groupby(rate["season"]).transform("sum") \
            / rate["vol"].groupby(rate["season"]).transform("sum")
    rate["err"] = rate["y"] - rate["ml_runs9"]
    d = x.merge(rate[["season", "mlbam_id", "err", "vol"]], on=["season", "mlbam_id"]).dropna(
        subset=["fb", "k", "lpf_hr", "err"])
    d["lpf_c"] = d["lpf_hr"] - d.groupby("season")["lpf_hr"].transform("mean")
    print(f"Pitcher level ({len(d)} pitcher-seasons, {int(d['moved'].sum())} moved teams); "
          "error in runs saved per 9")
    specs = {
        "fb x park HR factor": {"fb": d["fb"], "park": d["lpf_c"], "fb_x_park": d["fb"] * d["lpf_c"]},
        "fb x change in park (movers)": {"fb": d["fb"], "dpark": d["dpf"],
                                         "fb_x_dpark": d["fb"] * d["dpf"]},
        "k x change in park (movers)": {"k": d["k"], "dpark": d["dpf"],
                                        "k_x_dpark": d["k"] * d["dpf"]},
    }
    for name, cols in specs.items():
        X = pd.DataFrame(cols)
        r2, b, t = wls(d["err"].to_numpy(), X, d["vol"].to_numpy())
        last = X.columns[-1]
        print(f"  {name}: {last} b {b[-1]:+.2f} (t {t[-1]:+.1f}); R² {r2:.4f}")
    m = d[d["moved"]]
    s_fb = m["fb"].std()
    s_d = m["dpf"].std()
    print(f"  movers: sd fly-ball share {s_fb:.3f}, sd change in log HR factor {s_d:.3f}")


def team_level(x: pd.DataFrame, team: pd.DataFrame, pf: pd.DataFrame) -> None:
    t = team.merge(x[["season", "mlbam_id", "fb", "k"]], on=["season", "mlbam_id"])
    w = t.groupby(["season", "team_id"]).apply(
        lambda g: pd.Series({"fb": np.average(g["fb"], weights=g["ip"]),
                             "k": np.average(g["k"], weights=g["ip"])}), include_groups=False
    ).reset_index()
    e = team_error().merge(w, on=["season", "team_id"]).merge(pf, on=["season", "team_id"])
    e["lpf_c"] = e["lpf_hr"] - e.groupby("season")["lpf_hr"].transform("mean")
    for c in ("fb", "k"):
        e[c] -= e.groupby("season")[c].transform("mean")
    print(f"\nTeam level ({len(e)} team-seasons; error in wins, actual innings)")
    for typ in ("fb", "k"):
        X = pd.DataFrame({typ: e[typ], "park": e["lpf_c"], f"{typ}_x_park": e[typ] * e["lpf_c"]})
        r2, b, tt = wls(e["err"].to_numpy(), X, np.ones(len(e)))
        print(f"  {typ} x park HR factor: b {b[-1]:+.2f} (t {tt[-1]:+.1f}); R² {r2:.4f}")


def main() -> None:
    x, team, pf = load()
    pitcher_level(x)
    team_level(x, team, pf)


if __name__ == "__main__":
    main()
