"""Teammate adjustment, offline (docs/R&D/calibration.md): shift each player's projected rate by
the projected quality of his teammates, b x (team's projected WAR without him), with b fitted
walk-forward on earlier seasons' rate errors. Does it cut player error and team wins error?

From the cached frontier projections (diagnose_calibration.py). Teammate quality, per player:
his main projected team's projected WAR without his own, centered by season; "batting" uses the
team's batting WAR, "total" batting plus pitching. Player rate error: actual minus projected
rate per 600 PA / 150 IP, centered by season, players with 100+ PA / 30+ IP, weighted by actual
playing time. Team wins: actual wins against total projected WAR (both centered by season), the
wins per WAR slope fitted on earlier seasons too, so baseline and adjusted are scored alike.
Seasons scored: FIRST_SCORED on (each fit uses only earlier seasons).

    PYTHONPATH=scripts uv run python scripts/eval_teammate_adjust.py
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
from diagnose_calibration import MIN_PT, UNIT, center, load, player_frame

from bucco.config import DUCKDB_PATH

FIRST_SCORED = 2015


def teammates(proj, side: str, quality: str) -> pd.DataFrame:
    """season, mlbam_id, team_id (main projected team), tm: teammates' projected WAR."""
    sides = ("batting", "pitching") if quality == "total" else (side,)
    team = sum(proj[f"{s}_team"].groupby(["season", "team_id"])["war"].sum() for s in sides)
    alloc = proj[f"{side}_team"]
    alloc = alloc[alloc["mlbam_id"] > 0]
    main = alloc.sort_values("pt").drop_duplicates(["season", "mlbam_id"], keep="last")
    own = alloc.groupby(["season", "mlbam_id", "team_id"])["war"].sum().rename("own")
    m = main[["season", "mlbam_id", "team_id"]].merge(own.reset_index(),
                                                      on=["season", "mlbam_id", "team_id"])
    m = m.merge(team.rename("team").reset_index(), on=["season", "team_id"])
    m["tm"] = m["team"] - m["own"]
    m["tm"] -= m.groupby("season")["tm"].transform("mean")
    return m[["season", "mlbam_id", "team_id", "tm"]]


def fit_b(d: pd.DataFrame) -> float:
    """Weighted slope (no intercept: both centered) of rate error on teammate quality."""
    w = d["pt"]
    return float((w * d["tm"] * d["err"]).sum() / (w * d["tm"] ** 2).sum())


def wrmse(e, w) -> float:
    return float(np.sqrt(np.average(np.square(e), weights=w)))


def evaluate(proj, act, wins, side: str, quality: str) -> dict:
    x = player_frame(proj, act, side).merge(teammates(proj, side, quality),
                                            on=["season", "mlbam_id"], how="left")
    x["tm"] = x["tm"].fillna(0.0)
    scored = x[x["pt"] >= MIN_PT[side]].copy()
    scored = center(scored, ["rate_proj", "rate_act"], "pt")
    scored["err"] = scored["rate_act"] - scored["rate_proj"]
    seasons = sorted(s for s in x["season"].unique() if s >= FIRST_SCORED)
    bs, rows = {}, []
    for s in seasons:
        bs[s] = fit_b(scored[scored["season"] < s])
        cur = scored[scored["season"] == s]
        rows.append(cur.assign(adj_err=cur["err"] - bs[s] * cur["tm"]))
    p = pd.concat(rows)
    out = {"b (last fit)": bs[seasons[-1]], "players": len(p),
           "player rate RMSE": wrmse(p["err"], p["pt"]),
           "adjusted": wrmse(p["adj_err"], p["pt"])}
    # team: adjusted projected WAR on this side, other side as projected
    alloc = proj[f"{side}_team"].merge(x[["season", "mlbam_id", "tm"]].drop_duplicates(
        ["season", "mlbam_id"]), on=["season", "mlbam_id"], how="left").fillna({"tm": 0.0})
    alloc["b"] = alloc["season"].map(bs).fillna(0.0)
    alloc["adj"] = alloc["war"] + alloc["b"] * alloc["tm"] * alloc["pt"] / UNIT[side]
    other = "pitching" if side == "batting" else "batting"
    t = pd.concat([alloc.groupby(["season", "team_id"])[["war", "adj"]].sum(),
                   proj[f"{other}_team"].groupby(["season", "team_id"])["war"].sum()
                   .rename("other")], axis=1).reset_index().merge(wins, on=["season", "team_id"])
    t["base"] = t["war"] + t["other"]
    t["adjusted"] = t["adj"] + t["other"]
    t = center(t, ["base", "adjusted", "w"])
    errs = {"base": [], "adjusted": []}
    for s in seasons:
        past, cur = t[t["season"] < s], t[t["season"] == s]
        for k, e in errs.items():
            k_slope = (past[k] * past["w"]).sum() / (past[k] ** 2).sum()
            e.append(cur["w"] - k_slope * cur[k])
    out["team wins RMSE"] = wrmse(pd.concat(errs["base"]), np.ones(len(pd.concat(errs["base"]))))
    out["adjusted wins"] = wrmse(pd.concat(errs["adjusted"]),
                                 np.ones(len(pd.concat(errs["adjusted"]))))
    out["teams"] = len(pd.concat(errs["base"]))
    return out


def main() -> None:
    proj, act, _, _ = load()
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        wins = con.sql("select season, team_id, win_pct * 162 as w from marts.team_seasons").df()
    rows = {}
    for side in ("batting", "pitching"):
        for quality in ("batting", "total") if side == "batting" else ("pitching", "total"):
            rows[f"{side}, teammates' {quality} WAR"] = evaluate(proj, act, wins, side, quality)
    pd.set_option("display.width", 200)
    print(f"Walk-forward, seasons {FIRST_SCORED}-2026 scored\n")
    print(pd.DataFrame(rows).T.round(4).to_string())


if __name__ == "__main__":
    main()
