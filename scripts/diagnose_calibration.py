"""Calibration of extremes: are the frontier's projections too close to average, and where?
(docs/R&D/calibration.md)

From the cached walk-forward projections of the frontier (data/cache/derived/player_projections,
ml_il_sim_depth.frontier.pkl: per player-season projected playing time `pt`, WAR per unit of
playing time `rate`, and each team's allocation, replacement level as mlbam_id -1) against
actual WAR (marts.player_team_seasons, the same park-neutral WAR the backtest scores). Every
slope is actual on projected, both centered by season: 1 is calibrated, above 1 projections
are too compressed (their spread too small), below 1 too spread.

1. Team: slope of actual team WAR on projected, per side, and the same with each piece swapped
   for its actual value, to split the compression into rates, playing time and the rest:
     proj      = sum over the team allocation of projected pt x projected rate
     act_pt    = sum over who actually played of actual pt x projected rate (0 if unprojected)
     actual    = actual WAR
   actual on act_pt isolates rates (playing time fixed at what happened); act_pt on proj is
   playing time and who played.
2. Players: rate calibration, actual WAR per PA / IP on projected, by bins of the projection
   and by subgroup; weighted by actual playing time, and by projected playing time as a check
   (players who play well get more time, which tilts actual-time weights toward over-
   performers).
3. Playing time: actual on projected pt, and whether the miss depends on the projected rate
   (good players playing more than projected would compress teams with calibrated rates).
4. Misweighting: at a fixed projected rate, which of last season's stats still predict the
   rate error.
5. Team-shared rate error: each team's average player rate error, weighted by its projected
   (not actual) playing time, so no in-season selection, against its projected team WAR. With
   calibrated players, it should not depend on the team.

    PYTHONPATH=scripts uv run python scripts/diagnose_calibration.py
"""

from __future__ import annotations

import pickle

import duckdb
import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR, DUCKDB_PATH

PROJ = CACHE_DIR / "derived" / "player_projections" / "ml_il_sim_depth.frontier.pkl"
MIN_PT = {"batting": 100.0, "pitching": 30.0}
UNIT = {"batting": 600.0, "pitching": 150.0}       # rates shown per 600 PA / 150 IP


def wslope(y, x, w) -> tuple[float, float]:
    """Weighted least-squares slope of y on x (with intercept) and its t."""
    y, x, w = (np.asarray(a, float) for a in (y, x, w))
    X = np.column_stack([np.ones_like(x), x])
    W = w / w.sum()
    beta = np.linalg.solve(X.T @ (X * W[:, None]), X.T @ (y * W))
    r = y - X @ beta
    n = len(y)
    s2 = (W * r**2).sum() * n / (n - 2)
    cov = np.linalg.inv(X.T @ (X * W[:, None])) * s2 / n
    return beta[1], (beta[1] - 1.0) / np.sqrt(cov[1, 1])


def center(df, cols, w=None):
    for c in cols:
        if w is None:
            df[c] = df[c] - df.groupby("season")[c].transform("mean")
        else:
            m = (df[c] * df[w]).groupby(df["season"]).transform("sum") \
                / df[w].groupby(df["season"]).transform("sum")
            df[c] = df[c] - m
    return df


def load():
    with open(PROJ, "rb") as f:
        proj = pickle.load(f)
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        act = con.sql("select season, team_id, mlbam_id, part, playing_time as pt, war "
                      "from marts.player_team_seasons where playing_time > 0").df()
        bat = con.sql("select season, mlbam_id, age, pa, k_rate, bb_rate, iso, "
                      "batting_runs_neutral / nullif(pa, 0) * 600 as bat600, "
                      "baserunning_runs, def_runs from marts.player_batting_seasons").df()
        pit = con.sql("select season, mlbam_id, max(age) as age, sum(bf) as bf, sum(ip) as ip, "
                      "sum(so) / nullif(sum(bf), 0) as k_rate, "
                      "sum(bb) / nullif(sum(bf), 0) as bb_rate, "
                      "sum(hr) / nullif(sum(bf), 0) as hr_rate, "
                      "sum(gs) / nullif(sum(games), 0) as gs_share "
                      "from marts.player_pitching_seasons group by 1, 2").df()
    return proj, act, bat, pit


def prev(s):
    return s - 1 - (s - 1 == 2020)


def team_part(proj, act, side) -> dict:
    p = proj[side][["season", "mlbam_id", "rate"]]
    alloc = proj[f"{side}_team"]
    seasons = set(alloc["season"])
    a = act[(act["part"] == side) & act["season"].isin(seasons)]
    t_proj = alloc.groupby(["season", "team_id"])["war"].sum().rename("proj")
    x = a.merge(p, on=["season", "mlbam_id"], how="left")
    x["pr"] = x["pt"] * x["rate"].fillna(0.0)
    t = pd.concat([t_proj,
                   x.groupby(["season", "team_id"])["pr"].sum().rename("act_pt"),
                   a.groupby(["season", "team_id"])["war"].sum().rename("actual")],
                  axis=1).dropna().reset_index()
    t = center(t, ["proj", "act_pt", "actual"])
    one = np.ones(len(t))
    out = {"teams": len(t), "sd_proj": t["proj"].std(), "sd_actual": t["actual"].std()}
    out["actual~proj"] = wslope(t["actual"], t["proj"], one)
    out["actual~act_pt"] = wslope(t["actual"], t["act_pt"], one)
    out["act_pt~proj"] = wslope(t["act_pt"], t["proj"], one)
    # unprojected players' share of actual playing time, by projected quality tercile
    x["unproj"] = x["rate"].isna()
    share = x.groupby(["season", "team_id"]).apply(
        lambda g: (g["pt"] * g["unproj"]).sum() / g["pt"].sum(), include_groups=False)
    t = t.merge(share.rename("unproj_share").reset_index(), on=["season", "team_id"])
    t["tier"] = pd.qcut(t["proj"], 3, labels=["bottom third", "middle", "top third"])
    out["unproj_by_tier"] = t.groupby("tier", observed=True)["unproj_share"].mean()
    out["frame"] = t
    return out


def player_frame(proj, act, side):
    p = proj[side][["season", "mlbam_id", "pt", "rate"]].rename(
        columns={"pt": "pt_proj", "rate": "rate_proj"})
    a = act[act["part"] == side].groupby(["season", "mlbam_id"])[["pt", "war"]].sum() \
        .reset_index()
    x = p.merge(a, on=["season", "mlbam_id"], how="left").fillna({"pt": 0.0, "war": 0.0})
    x["rate_act"] = x["war"] / x["pt"].where(x["pt"] > 0)
    u = UNIT[side]
    x["rate_proj"] *= u
    x["rate_act"] *= u
    return x


def rate_table(x, side) -> None:
    d = x[x["pt"] >= MIN_PT[side]].copy()
    d = center(d, ["rate_proj", "rate_act"], "pt")
    b_act, t_act = wslope(d["rate_act"], d["rate_proj"], d["pt"])
    b_prj, t_prj = wslope(d["rate_act"], d["rate_proj"], d["pt_proj"].clip(lower=1))
    print(f"  rate slope, actual on projected ({len(d)} player-seasons, {MIN_PT[side]:.0f}+): "
          f"{b_act:.2f} (t vs 1: {t_act:+.1f}) weighted by actual time; "
          f"{b_prj:.2f} ({t_prj:+.1f}) by projected time")
    d["bin"] = pd.qcut(d["rate_proj"], 10, labels=False, duplicates="drop")
    g = d.groupby("bin").apply(lambda g: pd.Series({
        "players": len(g),
        "projected": np.average(g["rate_proj"], weights=g["pt"]),
        "actual": np.average(g["rate_act"], weights=g["pt"])}), include_groups=False)
    g["actual - projected"] = g["actual"] - g["projected"]
    unit = "600 PA" if side == "batting" else "150 IP"
    print(f"  by tenth of the projected rate (WAR per {unit}, centered):")
    print(g.round(2).to_string().replace("\n", "\n    ").join(["    ", ""]))
    return d


def subgroups(d, groups: dict, side) -> None:
    print("  rate slope by subgroup (actual-time weights):")
    for name, mask in groups.items():
        s = d[mask.reindex(d.index).fillna(False).astype(bool)]
        if len(s) < 100:
            continue
        b, t = wslope(s["rate_act"], s["rate_proj"], s["pt"])
        print(f"    {name:<28} {len(s):>6}  {b:.2f} ({t:+.1f})")


def pt_table(x, side) -> None:
    d = x[x["pt_proj"] > 0].copy()
    d = center(d, ["rate_proj"], "pt_proj")
    b, t = wslope(d["pt"], d["pt_proj"], np.ones(len(d)))
    d["miss"] = d["pt"] - d["pt_proj"]
    d = center(d, ["miss"])
    rel = d[d["pt_proj"] >= MIN_PT[side]]
    X = np.column_stack([np.ones(len(rel)), rel["rate_proj"]])
    beta, res, *_ = np.linalg.lstsq(X, rel["miss"], rcond=None)
    se = np.sqrt(res[0] / (len(rel) - 2) * np.linalg.inv(X.T @ X)[1, 1])
    unit = "PA" if side == "batting" else "IP"
    print(f"  playing time: actual on projected {b:.2f} (t vs 1: {t:+.1f}); among projected "
          f"{MIN_PT[side]:.0f}+ {unit}, each projected WAR per {UNIT[side]:.0f} {unit} adds "
          f"{beta[1]:+.1f} {unit} beyond projection (t {beta[1] / se:+.1f})")
    rel = rel.assign(tier=pd.qcut(rel["rate_proj"], 5, labels=False))
    g = rel.groupby("tier").agg(players=("pt", "size"), rate=("rate_proj", "mean"),
                                proj_pt=("pt_proj", "mean"), act_pt=("pt", "mean"))
    g["miss"] = g["act_pt"] - g["proj_pt"]
    print(f"  by fifth of the projected rate ({unit}):")
    print(g.round(1).to_string().replace("\n", "\n    ").join(["    ", ""]))


def misweight(d, hist, cols, side) -> None:
    h = hist.assign(season=hist["season"].map(lambda s: s + 1 + (s + 1 == 2020)))
    z = d.merge(h[["season", "mlbam_id", *cols]], on=["season", "mlbam_id"]).dropna(
        subset=cols)
    z["err"] = z["rate_act"] - z["rate_proj"]
    z = center(z, cols, "pt")
    print(f"  rate error on last season's stats, projection held fixed ({len(z)} rows):")
    for c in cols:
        X = np.column_stack([np.ones(len(z)), z["rate_proj"], z[c]])
        W = z["pt"].to_numpy() / z["pt"].sum()
        A = X.T @ (X * W[:, None])
        beta = np.linalg.solve(A, X.T @ (z["err"].to_numpy() * W))
        r = z["err"].to_numpy() - X @ beta
        s2 = (W * r**2).sum() * len(z) / (len(z) - 3)
        se = np.sqrt(np.linalg.inv(A)[2, 2] * s2 / len(z))
        sd = np.sqrt(np.average(z[c] ** 2, weights=z["pt"]))
        print(f"    {c:<18} one sd ({sd:.3f}) -> {beta[2] * sd:+.3f} WAR per "
              f"{UNIT[side]:.0f} (t {beta[2] / se:+.1f})")


def team_rate(proj, act, side) -> None:
    x = player_frame(proj, act, side)
    x["err"] = (x["rate_act"] - x["rate_proj"]).where(x["pt"] >= MIN_PT[side] / 3)
    x = center(x, ["err"], "pt")
    alloc = proj[f"{side}_team"]
    team_proj = alloc.groupby(["season", "team_id"])["war"].sum().rename("proj")
    al = alloc[alloc["mlbam_id"] > 0].merge(x[["season", "mlbam_id", "err"]],
                                             on=["season", "mlbam_id"]).dropna(subset=["err"])
    al["we"] = al["err"] * al["pt"]
    t = al.groupby(["season", "team_id"])[["we", "pt"]].sum()
    t = t.assign(err=t["we"] / t["pt"]).join(team_proj).reset_index()
    t = center(t, ["err", "proj"])
    X = np.column_stack([np.ones(len(t)), t["proj"]])
    b, res, *_ = np.linalg.lstsq(X, t["err"], rcond=None)
    se = np.sqrt(res[0] / (len(t) - 2) * np.linalg.inv(X.T @ X)[1, 1])
    third = t.groupby(pd.qcut(t["proj"], 3, labels=["bottom", "middle", "top"]),
                      observed=True)["err"].mean()
    print(f"  team-shared rate error on projected team WAR: {b[1]:+.3f} WAR per "
          f"{UNIT[side]:.0f} per team WAR (t {b[1] / se:+.1f}); by third of projected teams: "
          + ", ".join(f"{k} {v:+.3f}" for k, v in third.items()))


def main() -> None:
    pd.set_option("display.width", 200)
    proj, act, bat, pit = load()
    print("1. Team WAR: slope of actual on projected, centered by season (1 = calibrated)\n")
    for side in ("batting", "pitching"):
        o = team_part(proj, act, side)
        print(f"{side} ({o['teams']} team-seasons): sd projected {o['sd_proj']:.2f}, "
              f"actual {o['sd_actual']:.2f}")
        for k in ("actual~proj", "actual~act_pt", "act_pt~proj"):
            b, t = o[k]
            print(f"  {k:<14} {b:.2f} (t vs 1: {t:+.1f})")
        print("  unprojected players' share of actual playing time, by projected tier: "
              + ", ".join(f"{k} {v:.1%}" for k, v in o["unproj_by_tier"].items()))
    for side, hist, cols in (("batting", bat, ["k_rate", "bb_rate", "iso", "bat600",
                                               "baserunning_runs", "def_runs"]),
                             ("pitching", pit, ["k_rate", "bb_rate", "hr_rate", "gs_share"])):
        print(f"\n2-4. {side} players")
        x = player_frame(proj, act, side)
        d = rate_table(x, side)
        info = (bat if side == "batting" else pit)[["season", "mlbam_id", "age"]] \
            .drop_duplicates(["season", "mlbam_id"])
        d = d.merge(info, on=["season", "mlbam_id"], how="left")
        played = act[act["part"] == side][["season", "mlbam_id"]].drop_duplicates()
        played["season"] = played["season"].map(lambda s: s + 1 + (s + 1 == 2020))
        d = d.merge(played.assign(prior=True), on=["season", "mlbam_id"], how="left")
        d["prior"] = d["prior"].fillna(False).astype(bool)
        heavy = d["pt_proj"] >= d["pt_proj"].median()
        groups = {
            "MLB time last season": d["prior"],
            "no MLB time last season": ~d["prior"],
            "age 27 or under": d["age"] <= 27,
            "age 28-31": d["age"].between(28, 31),
            "age 32+": d["age"] >= 32,
            "projected time above median": heavy,
            "projected time below median": ~heavy,
            "2016-2021": d["season"] <= 2021,
            "2022-2026": d["season"] >= 2022,
        }
        if side == "pitching":
            gs = pit.assign(season=pit["season"].map(lambda s: s + 1 + (s + 1 == 2020)))[
                ["season", "mlbam_id", "gs_share"]]
            d = d.merge(gs, on=["season", "mlbam_id"], how="left")
            groups["starter last season"] = d["gs_share"] >= 0.5
            groups["reliever last season"] = d["gs_share"] < 0.5
        subgroups(d, groups, side)
        pt_table(x, side)
        misweight(d.drop(columns=[c for c in ("gs_share",) if c in d]), hist, cols, side)
        team_rate(proj, act, side)


if __name__ == "__main__":
    main()
