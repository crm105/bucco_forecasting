"""Why do our pitcher rates lose to Steamer's at the team level when they tie player by player?

`bucco evaluate`: pitcher rate error 1.60 WAR per 180 for both, but team pitching WAR error with
actual playing time ("perfect playing time": each pitcher's projected WAR rate times the innings
he really threw, for the team he threw them for) is 4.46 for ml_il_sim and 4.22 for Steamer.

Per model, on that counterfactual (2012-2026 without 2020; players a model did not project count
0, as in the evaluation):

A. how much of the team error is shared within teams (covariance of its pitchers' errors) and
   how much is independent player errors adding up;
B. team error from rotation pitchers (90+ IP for the team), middle (30-90) and the rest;
C. compression: the slope of actual team pitching WAR on projected (above 1: good staffs
   under-projected, bad over-projected) and the same for players (IP-weighted rate);
D. organization: the team error's correlation with the same team's next season, and the share
   of team-error variance explained by team identity (about 1/seasons with no effect);
E. where we lose to Steamer: our team error minus Steamer's against each of the above.

Projections are cached in data/cache/derived/team_pitching_diagnosis/.

    uv run python scripts/diagnose_team_pitching.py [--models ml_il_sim steamer_optimized]
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR
from bucco.evaluate import backtest, metrics, projection_report
from bucco.models import REGISTRY

OUT = CACHE_DIR / "derived" / "team_pitching_diagnosis"
ROLES = {"rotation (90+ IP)": (90, np.inf), "middle (30-90)": (30, 90), "rest (<30)": (0, 30)}


def rates(name: str) -> pd.DataFrame:
    """season, mlbam_id, rate (projected pitching WAR per inning), cached."""
    path = OUT / f"{name}_pitching.parquet"
    if not path.exists():
        team_seasons, features = backtest.load_inputs()
        seasons = backtest.supported_seasons(REGISTRY[name], team_seasons) or []
        proj = projection_report.collect(REGISTRY[name](), features, seasons)
        OUT.mkdir(parents=True, exist_ok=True)
        proj["pitching"][["season", "mlbam_id", "rate"]].to_parquet(path)
    return pd.read_parquet(path)


def centered(s: pd.Series, season) -> pd.Series:
    return s - s.groupby(season).transform("mean")


def slope(x: pd.Series, y: pd.Series, w=None) -> float:
    w = np.ones(len(x)) if w is None else w
    xc, yc = x - np.average(x, weights=w), y - np.average(y, weights=w)
    return float(np.sum(w * xc * yc) / np.sum(w * xc * xc))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["ml_il_sim", "steamer_optimized"])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    act = projection_report.load_actual()
    act = act[(act["part"] == "pitching") & ~act["season"].isin(metrics.SHORTENED_SEASONS)
              & (act["season"] >= 2012)][["season", "mlbam_id", "team_id", "playing_time", "war"]]
    act = act.rename(columns={"playing_time": "ip"})
    act["role"] = pd.cut(act["ip"], [-1, 30, 90, np.inf], labels=list(ROLES)[::-1]).astype(str)
    teams, summary, errs = {}, {}, {}
    for name in args.models:
        r = rates(name).drop_duplicates(["season", "mlbam_id"])
        x = act.merge(r, on=["season", "mlbam_id"], how="left")
        x = x[x["season"].isin(set(r["season"]))]
        x["proj"] = x["ip"] * x["rate"].fillna(0.0)
        x["e"] = x["proj"] - x["war"]
        key = ["season", "team_id"]
        t = x.groupby(key)[["proj", "war", "e"]].sum().reset_index()
        t["e_c"] = centered(t["e"], t["season"])
        t["proj_c"], t["war_c"] = centered(t["proj"], t["season"]), centered(t["war"], t["season"])
        rmse = float(np.sqrt((t["e_c"] ** 2).mean()))
        # A: each pitcher's error, centered so team sums are centered (season mean per inning)
        per_ip = x.groupby("season")["e"].transform("sum") / x.groupby("season")["ip"].transform("sum")
        x["e_c"] = x["e"] - x["ip"] * per_ip
        own = x.groupby(key)["e_c"].apply(lambda v: float((v ** 2).sum())).mean()
        shared = 1 - own / float((t["e_c"] ** 2).mean())
        # B: roles
        role = {k: float(np.sqrt((centered(g.groupby(key)["e"].sum(), g.groupby(key)["e"].sum()
                                           .index.get_level_values("season")) ** 2).mean()))
                for k, g in x.groupby("role")}
        # C: compression
        p = x[x["rate"].notna()].groupby(["season", "mlbam_id"]).agg(
            ip=("ip", "sum"), war=("war", "sum"), rate=("rate", "first")).reset_index()
        p = p[p["ip"] >= 30]
        p["act_rate"] = p["war"] / p["ip"]
        p_rate_c, a_rate_c = centered(p["rate"], p["season"]), centered(p["act_rate"], p["season"])
        # D: organization
        nxt = t[key + ["e_c"]].assign(season=t["season"] - 1).rename(columns={"e_c": "e_next"})
        tt = t.merge(nxt, on=key)
        between = t.groupby("team_id")["e_c"].transform("mean")
        summary[name] = {
            "team error (perfect playing time)": rmse,
            "A. share from errors shared within teams": shared,
            **{f"B. team error from {k}": v for k, v in role.items()},
            "C. slope actual on projected, teams": slope(t["proj_c"], t["war_c"]),
            "C. slope actual on projected, pitchers (30+ IP, IP-weighted)": slope(
                p_rate_c, a_rate_c, p["ip"]),
            "C. projected rate spread / actual (pitchers)": float(
                np.sqrt(np.average(p_rate_c ** 2, weights=p["ip"])
                        / np.average(a_rate_c ** 2, weights=p["ip"]))),
            "D. team error, corr with next season": float(tt["e_c"].corr(tt["e_next"])),
            "D. share of team-error variance from team identity": float(
                (between ** 2).mean() / (t["e_c"] ** 2).mean()),
            "D. expected share with no team effect": float(1 / t.groupby("team_id").size().mean()),
        }
        teams[name] = t.set_index(key)
        errs[name] = x
    print(pd.DataFrame(summary).to_string(float_format=lambda v: f"{v:.3f}"))

    if len(args.models) == 2:
        a, b = args.models
        d = teams[a]["e_c"] - teams[b]["e_c"]
        j = teams[a].assign(diff=d, quality=teams[a]["war_c"]).reset_index()
        print(f"\nE. {a} team error minus {b}'s (positive: {a} projects the staff higher)")
        print(f"   corr with actual staff quality (centered team pitching WAR): "
              f"{j['diff'].corr(j['quality']):+.3f}")
        print(f"   corr with the same team's next-season difference: "
              f"{j.merge(j[['season', 'team_id', 'diff']].assign(season=j['season'] - 1), on=['season', 'team_id'], suffixes=('', '_n'))[['diff', 'diff_n']].corr().iloc[0, 1]:+.3f}")
        by_team = j.groupby("team_id")[["diff", "e_c"]].mean().sort_values("e_c")
        print("   mean team error by organization, ours (most under-projected and most over-projected 5):")
        print(pd.concat([by_team.head(5), by_team.tail(5)]).round(2).to_string())
        both = errs[a].merge(errs[b][["season", "mlbam_id", "team_id", "rate"]],
                             on=["season", "mlbam_id", "team_id"], suffixes=("", "_b"))
        both["gap"] = both["ip"] * (both["rate"].fillna(0) - both["rate_b"].fillna(0))
        print("\n   difference in projected team WAR (ours minus Steamer), RMSE by role:")
        for k, g in both.groupby("role"):
            s = g.groupby(["season", "team_id"])["gap"].sum()
            print(f"   {k}: {float(np.sqrt((centered(s, s.index.get_level_values('season')) ** 2).mean())):.2f}")


if __name__ == "__main__":
    main()
