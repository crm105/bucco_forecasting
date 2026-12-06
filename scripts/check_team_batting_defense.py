"""Is the team-batting signal in our team pitching error defense credited to the wrong side?
(docs/R&D/staff_effect.md, "Projected team batting explains most of the compression")

Pitcher runs here are FIP-based (strikeouts, walks and hit batters, home runs), so fielding on
balls in play (range, arm, double plays) cannot move them mechanically; framing can, through
strikeouts and walks. Team-seasons 2017-2026 without 2020 (prior-season Statcast fielding
starts 2016), frontier (ml_il_sim_depth) projections from the backtest cache:

* target: team pitching error with actual innings, actual minus projected pitching WAR (each
  pitcher's projected WAR per inning times his innings for the team; unprojected count 0);
* projected batting with actual PA, split: offense (the projection's offense runs per PA),
  non-framing fielding and framing (each batter's Statcast fielding runs per PA over the three
  seasons before, weighted 3:2:1 with 1,000 PA of zero added in, as the projection builds them),
  and the rest (positional adjustment, baserunning, replacement level), all in wins;
* same-season actual framing of the team's catchers.

Checks: 1. each part's correlation with the error and a joint regression; 2. which FIP part
(strikeouts, walks and hit batters, home runs, actual team runs above the league per inning,
in wins) each batting part predicts, with projected pitching as a control; 3. whether projected
batting's link survives with actual framing held fixed.

    uv run python scripts/check_team_batting_defense.py
"""

from __future__ import annotations

import pickle

import duckdb
import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR, DUCKDB_PATH

PROJ = CACHE_DIR / "derived" / "player_projections" / "ml_il_sim_depth.frontier.pkl"
RUNS_PER_WIN = 10.0
BALLAST_PA = 1000.0
WEIGHTS = {1: 3.0, 2: 2.0, 3: 1.0}
FIP = {"k": -2.0, "bb": 3.0, "hr": 13.0}       # FIP weights; hbp joins walks


def centered(s: pd.Series, season) -> pd.Series:
    return s - s.groupby(season).transform("mean")


def ols(y: pd.Series, x: pd.DataFrame) -> pd.DataFrame:
    """Coefficients, standard errors and t of y on x (with a constant)."""
    X = np.c_[np.ones(len(x)), x.to_numpy()]
    b, *_ = np.linalg.lstsq(X, y.to_numpy(), rcond=None)
    e = y.to_numpy() - X @ b
    cov = np.linalg.inv(X.T @ X) * (e @ e) / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(cov))
    return pd.DataFrame({"b": b, "se": se, "t": b / se}, index=["const", *x.columns]).iloc[1:]


def main() -> None:
    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    proj = pickle.load(open(PROJ, "rb"))  # noqa: SIM115
    pts = con.sql("select season, mlbam_id, team_id, part, share, playing_time pt, war "
                  "from marts.player_team_seasons").df()
    fld = con.sql("select season, mlbam_id, fielding_runs, framing_runs "
                  "from staging.stg_savant__fielding").df().fillna(0.0)
    pit = con.sql("select season, mlbam_id, outs, so as k, bb, hbp, hr "
                  "from marts.player_pitching_seasons").df()

    # pitching error with actual innings
    p = pts[pts["part"] == "pitching"].merge(
        proj["pitching"][["season", "mlbam_id", "rate"]], on=["season", "mlbam_id"], how="left")
    p["proj"] = p["rate"].fillna(0.0) * p["pt"]
    team = p.groupby(["season", "team_id"])[["proj", "war", "pt"]].sum().rename(
        columns={"proj": "pitch_proj", "war": "pitch_act", "pt": "ip"})
    team["error"] = team["pitch_act"] - team["pitch_proj"]

    # FIP parts, actual, by team (each pitcher's season split by his share with the team)
    pp = p[["season", "team_id", "mlbam_id", "share"]].merge(pit, on=["season", "mlbam_id"])
    pp["bb"] = pp["bb"] + pp["hbp"].fillna(0)
    for k in FIP:
        pp[k] = pp[k] * pp["share"]
    pp["ip"] = pp["outs"] * pp["share"] / 3
    tp = pp.groupby(["season", "team_id"])[[*FIP, "ip"]].sum()
    for k, c in FIP.items():
        lg = (tp[k].groupby("season").transform("sum") / tp["ip"].groupby("season")
              .transform("sum"))
        tp[f"{k}_runs"] = -c * (tp[k] - lg * tp["ip"]) / 9 / RUNS_PER_WIN
    team = team.join(tp[[f"{k}_runs" for k in FIP]])

    # batting parts with actual PA
    b = pts[pts["part"] == "batting"].merge(
        proj["batting"][["season", "mlbam_id", "rate", "runs_rate"]],
        on=["season", "mlbam_id"], how="left")
    pa = b.groupby(["season", "mlbam_id"])["pt"].sum().rename("pa").reset_index()
    f = fld.merge(pa, on=["season", "mlbam_id"], how="left").fillna({"pa": 0.0})
    f["nonframe"] = f["fielding_runs"] - f["framing_runs"]
    rows = []
    for lag, w in WEIGHTS.items():
        rows.append(f.assign(season=f["season"] + lag, w=w))
    pr = pd.concat(rows)
    pr = pr.assign(**{c: pr[c] * pr["w"] for c in ("nonframe", "framing_runs", "pa")})
    pr = pr.groupby(["season", "mlbam_id"])[["nonframe", "framing_runs", "pa"]].sum()
    pr = (pr[["nonframe", "framing_runs"]].div(pr["pa"] + BALLAST_PA, axis=0)
          .rename(columns={"nonframe": "nonframe_pa", "framing_runs": "framing_pa"})
          .reset_index())
    b = b.merge(pr, on=["season", "mlbam_id"], how="left")
    b = b.merge(fld[["season", "mlbam_id", "framing_runs"]], on=["season", "mlbam_id"],
                how="left")
    b["total"] = b["rate"].fillna(0.0) * b["pt"]
    b["offense"] = b["runs_rate"].fillna(0.0) * b["pt"] / RUNS_PER_WIN
    b["fielding"] = b["nonframe_pa"].fillna(0.0) * b["pt"] / RUNS_PER_WIN
    b["framing"] = b["framing_pa"].fillna(0.0) * b["pt"] / RUNS_PER_WIN
    b["framing_actual"] = b["framing_runs"].fillna(0.0) * b["share"] / RUNS_PER_WIN
    tb = b.groupby(["season", "team_id"])[["total", "offense", "fielding", "framing",
                                           "framing_actual"]].sum()
    tb["rest"] = tb["total"] - tb["offense"] - tb["fielding"] - tb["framing"]
    x = team.join(tb, how="inner").reset_index()
    x = x[(x["season"] >= 2017) & (x["season"] != 2020)]
    cols = ["error", "pitch_proj", "total", "offense", "fielding", "framing", "rest",
            "framing_actual", *[f"{k}_runs" for k in FIP]]
    for c in cols:
        x[c] = centered(x[c], x["season"])
    print(f"{len(x)} team-seasons, {x['season'].min()}-{x['season'].max()} without 2020")
    print("spread (sd, wins):", x[cols].std().round(2).to_dict())

    print("\n1. Correlation of each projected batting part with the pitching error:")
    parts = ["total", "offense", "fielding", "framing", "rest"]
    print({c: round(x[c].corr(x["error"]), 3) for c in parts})
    print("joint regression of the error on the parts (wins per win):")
    print(ols(x["error"], x[["offense", "fielding", "framing", "rest"]]).round(3).to_string())

    print("\n2. Which FIP part (actual, wins above league) each batting part predicts,"
          " projected pitching held fixed:")
    for k in FIP:
        r = ols(x[f"{k}_runs"], x[["pitch_proj", "offense", "fielding", "framing", "rest"]])
        print(f"  {k}:", {i: f"{r.loc[i, 'b']:+.3f} (t {r.loc[i, 't']:+.1f})"
                          for i in r.index})

    print("\n3. Projected batting with actual same-season framing held fixed:")
    print(ols(x["error"], x[["total"]]).round(3).to_string())
    print(ols(x["error"], x[["total", "framing_actual"]]).round(3).to_string())
    print(ols(x["error"], x[["offense", "fielding", "framing_actual"]]).round(3).to_string())


if __name__ == "__main__":
    main()
