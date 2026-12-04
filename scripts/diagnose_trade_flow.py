"""How much of team pitching error is in-season roster movement (trades, waivers, signings)?

No trade dates in the data: movement is read from preseason rosters. A pitcher who threw for team T
is an arrival if he was on neither T's Opening Day 40-man nor its minor-league depth
(marts.organization_depth, via player_inputs.marcel_rosters("mlb_org")). Arrivals who were on
another organization's preseason roster and also threw for it that season are "traded" (moved
mid-season between MLB clubs; mostly trades, some waiver claims); the rest are "other" (free
agents, released players, claims of players who hadn't thrown for their old club). A departure is
a pitcher on T's preseason roster who threw for another club; his WAR there is what T gave up.

1. Full forecast: team pitching WAR error (actual minus projected, centered by season) of a
   player-projection model's cached projections, against net flow (arrivals' WAR for T minus
   departures' WAR elsewhere, centered): sd of the flow, its share of error variance, RMSE with
   the flow taken out, and who buys (flow on preseason projected strength).
2. With actual innings (each pitcher's projected rate times his innings for T, as in
   eval_staff_team.py): the error split by stayers, organization call-ups and arrivals.

2012-2026 without 2020. Hitting is reported alongside for scale.

    uv run python scripts/diagnose_trade_flow.py [--model ml_il_sim_depth.frontier]
"""

from __future__ import annotations

import argparse

import duckdb
import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR, DUCKDB_PATH
from bucco.evaluate import metrics
from bucco.models.player_inputs import marcel_rosters

PROJ = CACHE_DIR / "derived" / "player_projections"
RATES = CACHE_DIR / "derived" / "arsenal_experiment"
KEY = ["season", "team_id"]
RUNS_PER_WIN = 10.0


def c(s: pd.Series, season: pd.Series) -> pd.Series:
    return s - s.groupby(season).transform("mean")


def load(part: str) -> pd.DataFrame:
    """season, team_id, mlbam_id, pt, war, runs (actual, per team stint), 2012-26 less 2020."""
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        x = con.sql(f"select season, team_id, mlbam_id, playing_time as pt, war, runs "
                    f"from marts.player_team_seasons where part = '{part}' "
                    f"and season between 2012 and 2026").df()
    return x[~x["season"].isin(metrics.SHORTENED_SEASONS)]


def classify(act: pd.DataFrame, kind: str) -> pd.DataFrame:
    """act with `group`: stayer (T's Opening Day 40-man), call-up (T's minor-league depth),
    traded or other (arrivals; see module doc)."""
    on40 = marcel_rosters("mlb")
    org = marcel_rosters("mlb_org")
    on40 = on40[on40["player_type"] == kind][["season", "mlbam_id", "team_id"]]
    org = org[org["player_type"] == kind][["season", "mlbam_id", "team_id"]]
    pre = pd.concat([on40.assign(level="40"), org.assign(level="depth")]) \
        .drop_duplicates(["season", "mlbam_id"]).rename(columns={"team_id": "pre_team"})
    x = act.merge(pre, on=["season", "mlbam_id"], how="left")
    threw_for_pre = set(map(tuple, x.loc[x["team_id"] == x["pre_team"],
                                         ["season", "mlbam_id"]].to_numpy()))
    home = x["team_id"] == x["pre_team"]
    moved = x["pre_team"].notna() & ~home & np.array(
        [(s, m) in threw_for_pre for s, m in zip(x["season"], x["mlbam_id"])])
    x["group"] = np.select([home & (x["level"] == "40"), home, moved],
                           ["stayer", "call-up", "traded"], "other")
    return x


def flow(x: pd.DataFrame) -> pd.DataFrame:
    """season, team_id, arr_traded, arr_other, dep (WAR), net."""
    arr = x[x["group"].isin(["traded", "other"])].pivot_table(
        index=KEY, columns="group", values="war", aggfunc="sum").reindex(
        columns=["traded", "other"]).fillna(0.0).add_prefix("arr_")
    d = x[x["pre_team"].notna() & (x["team_id"] != x["pre_team"])]
    dep = d.groupby(["season", "pre_team"])["war"].sum().rename("dep")
    dep.index = dep.index.set_names(KEY)
    out = arr.join(dep, how="outer").fillna(0.0).reset_index()
    out["net"] = out["arr_traded"] + out["arr_other"] - out["dep"]
    return out


def full_forecast(model: str, part: str, kind: str) -> None:
    proj = pd.read_pickle(PROJ / f"{model}.pkl")[f"{part}_team"]
    proj = proj[proj["team_id"] > 0].groupby(KEY)["war"].sum().rename("proj").reset_index()
    act = load(part)
    x = classify(act, kind)
    t = act.groupby(KEY)["war"].sum().rename("act").reset_index() \
        .merge(proj, on=KEY).merge(flow(x), on=KEY, how="left").fillna(0.0)
    t = t[t["season"] >= 2012]
    for col in ("act", "proj", "net", "arr_traded", "arr_other", "dep"):
        t[col] = c(t[col], t["season"])
    e = t["act"] - t["proj"]
    b = float((e * t["net"]).sum() / (t["net"] ** 2).sum())
    slope = float((t["proj"] * t["act"]).sum() / (t["proj"] ** 2).sum())
    slope_x = float((t["proj"] * (t["act"] - t["net"])).sum() / (t["proj"] ** 2).sum())
    buy = float((t["proj"] * t["net"]).sum() / (t["proj"] ** 2).sum())
    print(f"\n{part} ({model}), {len(t)} team-seasons, WAR:")
    print(f"  error RMSE {np.sqrt((e ** 2).mean()):.2f}; net in-season flow sd "
          f"{t['net'].std():.2f} (arrivals traded {t['arr_traded'].std():.2f}, other "
          f"{t['arr_other'].std():.2f}, departures {t['dep'].std():.2f})")
    print(f"  corr(error, flow) {np.corrcoef(e, t['net'])[0, 1]:+.2f}, b {b:+.2f}; "
          f"RMSE with flow removed {np.sqrt(((e - t['net']) ** 2).mean()):.2f}")
    print(f"  slope actual on projected {slope:.2f}; actual less flow on projected "
          f"{slope_x:.2f}; flow on projected (buyers) {buy:+.3f} per projected WAR")


def actual_innings(variant: str) -> None:
    act = load("pitching")
    x = classify(act, "pitcher")
    r = pd.read_parquet(RATES / f"{variant}_rate.parquet").drop_duplicates(["season",
                                                                            "mlbam_id"])
    x = x.merge(r, on=["season", "mlbam_id"], how="left")
    x["projd"] = x["ml_runs9"].notna()
    x["proj"] = x["pt"] * x["ml_runs9"].fillna(0.0) / 9
    x["err"] = (x["runs"] - x["proj"]) / RUNS_PER_WIN
    g = x.pivot_table(index=KEY, columns="group", values="err", aggfunc="sum").fillna(0.0)
    g = g.apply(lambda s: c(s, g.index.get_level_values("season")))
    tot = g.sum(axis=1)
    ip = x.groupby("group")["pt"].sum()
    print(f"\nWith actual innings ({variant} rates), team error {np.sqrt((tot ** 2).mean()):.2f}"
          " wins; share of error variance (cov with total / var) and of innings:")
    print(pd.DataFrame({"variance share": g.apply(lambda s: (s * tot).sum() / (tot ** 2).sum()),
                        "innings share": ip / ip.sum(),
                        "sd (wins)": g.std()}).round(3).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ml_il_sim")
    ap.add_argument("--variant", default="frontier")
    args = ap.parse_args()
    full_forecast(args.model, "pitching", "pitcher")
    full_forecast(args.model, "batting", "batter")
    actual_innings(args.variant)


if __name__ == "__main__":
    main()
