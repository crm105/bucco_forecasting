"""Which team-level mechanisms explain the frontier's team pitching error?

scripts/diagnose_team_pitching.py: with actual innings, our pitcher rates are calibrated per
pitcher but compressed per team (slope 1.66), and the team error persists by organization.
Candidate mechanisms, each from prior seasons only, against that team error (projected minus
actual team pitching WAR, season-centered; 2012-2026 without 2020):

1. Organization track record, independent of any model: how much the organization's pitchers
   beat their own previous three seasons (rate in WAR per inning, centered by season, against
   the IP-weighted average of their prior three seasons shrunk by 100 innings), averaged over
   the organization's previous three seasons, times the team's innings that season.
2. Catcher framing: each catcher's framing runs per out over the two previous seasons (shrunk
   by 3,000 outs), times the innings he caught for the team that season, in wins (10 runs).

Reported per model: correlation with the team error, and the team error RMSE after a fitted
b x mechanism (fitted on half the team-seasons, scored on the other half; 200 splits), alone and
together.

    uv run python scripts/check_team_pitching_mechanisms.py
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
from diagnose_team_pitching import centered, rates

from bucco.config import DUCKDB_PATH
from bucco.evaluate import metrics, projection_report

MODELS = ["ml_il_sim", "steamer_optimized"]
PRIOR_SHRINK_IP = 100.0
FRAMING_SHRINK_OUTS = 3000.0
RUNS_PER_WIN = 10.0
SPLITS = 200


def pitching_actual() -> pd.DataFrame:
    act = projection_report.load_actual()
    return act[(act["part"] == "pitching") & (act["playing_time"] > 0)][
        ["season", "mlbam_id", "team_id", "playing_time", "war"]].rename(
        columns={"playing_time": "ip"})


def org_track_record(act: pd.DataFrame) -> pd.DataFrame:
    """season, team_id, org_t: the organization's pitchers' outperformance of their own prior
    seasons (WAR per inning), IP-weighted over the organization's three previous seasons."""
    per = act.groupby(["season", "mlbam_id"])[["ip", "war"]].sum().reset_index()
    per["rate"] = per["war"] / per["ip"]
    lg = per.groupby("season").apply(lambda g: np.average(g["rate"], weights=g["ip"]),
                                     include_groups=False)
    per["rate_c"] = per["rate"] - per["season"].map(lg)
    by = per.set_index(["season", "mlbam_id"])
    num = den = 0
    for k in (1, 2, 3):
        idx = pd.MultiIndex.from_arrays([per["season"] - k, per["mlbam_id"]])
        prior = by.reindex(idx)
        num = num + (prior["rate_c"] * prior["ip"]).fillna(0).to_numpy()
        den = den + prior["ip"].fillna(0).to_numpy()
    per["baseline"] = num / (den + PRIOR_SHRINK_IP)
    per["has_prior"] = den > 0
    rows = act.merge(per[["season", "mlbam_id", "rate_c", "baseline", "has_prior"]],
                     on=["season", "mlbam_id"])
    rows = rows[rows["has_prior"]]
    rows["out"] = rows["war"] / rows["ip"] - rows["season"].map(lg) - rows["baseline"]
    season_org = rows.groupby(["season", "team_id"]).apply(
        lambda g: pd.Series({"o": np.average(g["out"], weights=g["ip"]), "ip": g["ip"].sum()}),
        include_groups=False).reset_index()
    out = []
    for s in sorted(season_org["season"].unique()):
        prev = season_org[season_org["season"].between(s - 3, s - 1)]
        if prev.empty:
            continue
        t = prev.groupby("team_id").apply(
            lambda g: np.average(g["o"], weights=g["ip"]), include_groups=False)
        out.append(pd.DataFrame({"season": s, "team_id": t.index, "org_t": t.to_numpy()}))
    return pd.concat(out, ignore_index=True)


def framing(path=DUCKDB_PATH) -> pd.DataFrame:
    """season, team_id, framing_w: prior-season framing of the team's catchers, in wins."""
    with duckdb.connect(str(path), read_only=True) as con:
        f = con.sql("select season, mlbam_id, framing_runs, outs_c from "
                    "staging.stg_savant__fielding where outs_c > 0").df()
        c = con.sql("select season, team_id, mlbam_id, innings from staging.stg_mlb__fielding "
                    "where position = 'C' and innings > 0").df()
    by = f.set_index(["season", "mlbam_id"])
    runs = outs = 0
    for k in (1, 2):
        idx = pd.MultiIndex.from_arrays([c["season"] - k, c["mlbam_id"]])
        p = by.reindex(idx)
        runs = runs + p["framing_runs"].fillna(0).to_numpy()
        outs = outs + p["outs_c"].fillna(0).to_numpy()
    c["per_out"] = runs / (outs + FRAMING_SHRINK_OUTS)
    c["has"] = outs > 0
    c["runs"] = c["per_out"] * c["innings"] * 3
    t = c.groupby(["season", "team_id"]).agg(runs=("runs", "sum"), has=("has", "mean"))
    t = t[t["has"] > 0].reset_index()
    t["framing_w"] = t["runs"] / RUNS_PER_WIN
    return t[["season", "team_id", "framing_w"]]


def team_error(name: str, act: pd.DataFrame) -> pd.DataFrame:
    r = rates(name).drop_duplicates(["season", "mlbam_id"])
    x = act.merge(r, on=["season", "mlbam_id"], how="left")
    x = x[x["season"].isin(set(r["season"])) & ~x["season"].isin(metrics.SHORTENED_SEASONS)
          & (x["season"] >= 2012)]
    x["e"] = x["ip"] * x["rate"].fillna(0.0) - x["war"]
    t = x.groupby(["season", "team_id"]).agg(e=("e", "sum"), ip=("ip", "sum")).reset_index()
    t["e_c"] = centered(t["e"], t["season"])
    return t


def held_out(t: pd.DataFrame, cols: list[str], rng) -> tuple[float, float]:
    """(RMSE of the team error, RMSE after b x cols) on held-out halves."""
    y = t["e_c"].to_numpy()
    a = t[cols].to_numpy()
    base, after = [], []
    for _ in range(SPLITS):
        half = rng.random(len(t)) < 0.5
        b = np.linalg.lstsq(a[half], y[half], rcond=None)[0]
        base.append(np.sqrt(np.mean(y[~half] ** 2)))
        after.append(np.sqrt(np.mean((y[~half] - a[~half] @ b) ** 2)))
    return float(np.mean(base)), float(np.mean(after))


def main() -> None:
    act = pitching_actual()
    org = org_track_record(act)
    fr = framing()
    rng = np.random.default_rng(0)
    rows = []
    for name in MODELS:
        t = team_error(name, act).merge(org, on=["season", "team_id"], how="left") \
            .merge(fr, on=["season", "team_id"], how="left")
        t["org_w"] = t["org_t"] * t["ip"]                  # WAR scale: per inning x innings
        for c in ("org_w", "framing_w"):
            t[c] = centered(t[c], t["season"])
        sets = {"organization track record": ["org_w"], "catcher framing": ["framing_w"],
                "both": ["org_w", "framing_w"]}
        for label, cols in sets.items():
            s = t.dropna(subset=cols)
            base, after = held_out(s, cols, rng)
            rows.append({"model": name, "mechanism": label, "team-seasons": len(s),
                         "seasons": f"{s['season'].min()}-{s['season'].max()}",
                         "corr with team error": (float(s["e_c"].corr(s[cols[0]]))
                                                  if len(cols) == 1 else np.nan),
                         "team error": base, "after": after, "change": after - base})
    print("Team pitching error with actual innings (projected minus actual WAR, centered); "
          "negative correlation = more of the mechanism, staff beats its projection")
    print(pd.DataFrame(rows).set_index(["model", "mechanism"]).to_string(
        float_format=lambda v: f"{v:+.3f}" if abs(v) < 1 else f"{v:.2f}"))


if __name__ == "__main__":
    main()
