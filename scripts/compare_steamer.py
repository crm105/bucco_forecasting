"""Where Steamer beats the frontier and where the frontier beats Steamer, player by player.

From the cached projections (data/cache/derived/player_projections): the frontier
(ml_il_sim_depth.frontier.pkl) and Steamer through our optimizers (steamer_optimized.pkl), against
actual values (marts.player_team_seasons), seasons 2012-26 without 2020.

Rates are scored on the players both projected who played enough (100+ PA, 30+ IP), each
centered by season and weighted by actual playing time:
* hitters: offense runs per 600 PA (both project offense; WAR adds fielding, which Steamer takes
  from FanGraphs and we do not measure the same way), and WAR per 600 as a check;
* pitchers: runs above average per 9 (FIP-based for both) and WAR per 180.

For each segment: n, each model's RMSE, and the weight on ours when actual is regressed on both
(actual - steamer on ours - steamer): 1 means ours holds all the information, 0 Steamer's,
0.5 an even blend. Playing time is scored on everyone either model gave time to or who played.

    uv run python scripts/compare_steamer.py
"""

from __future__ import annotations

import pickle

import duckdb
import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR, DUCKDB_PATH

DIR = CACHE_DIR / "derived" / "player_projections"
MODELS = {"ours": "ml_il_sim_depth.frontier.pkl", "steamer": "steamer_optimized.pkl"}
SIDES = {"batting": ("pa", 100.0, 600.0, "off600"), "pitching": ("ip", 30.0, 9.0, "runs9")}


def prev(s):
    return s - 1 - (s - 1 == 2020)


def wrmse(e, w):
    return float(np.sqrt(np.average(np.square(e), weights=w)))


def center(x, season, w):
    return x - (x * w).groupby(season).transform("sum") / w.groupby(season).transform("sum")


def load():
    proj = {}
    for k, f in MODELS.items():
        with open(DIR / f, "rb") as fh:
            proj[k] = pickle.load(fh)
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        act = con.sql("select season, mlbam_id, part, sum(playing_time) as pt, sum(war) as war, "
                      "sum(runs) as runs from marts.player_team_seasons "
                      "group by all").df()
        bat = con.sql("select season, mlbam_id, max(age) as age, sum(pa) as pa "
                      "from marts.player_batting_seasons group by 1, 2").df()
        pit = con.sql("select season, mlbam_id, max(age) as age, sum(ip) as ip, "
                      "sum(gs) / nullif(sum(games), 0) as gs_share "
                      "from marts.player_pitching_seasons group by 1, 2").df()
        fip = con.sql("select season, mlbam_id, avg(fip) as fip from marts.player_projections "
                      "where source = 'steamer' and player_type = 'pitcher' and fip is not null "
                      "group by 1, 2").df()
    # Steamer's pitcher runs rate is not cached: runs saved per inning from its FIP (centered
    # by season later, so the league constant drops out)
    p = proj["steamer"]["pitching"].drop(columns="runs_rate").merge(
        fip, on=["season", "mlbam_id"], how="left")
    proj["steamer"]["pitching"] = p.assign(runs_rate=-p.pop("fip") / 9)
    return proj, act, bat, pit


def history(stats: pd.DataFrame, vol: str) -> pd.DataFrame:
    """Per season and player: MLB volume over the previous three seasons, age this season."""
    rows = []
    for s in range(2012, 2027):
        if s == 2020:
            continue
        p1 = prev(s)
        p3 = [p1, prev(p1), prev(prev(p1))]
        h = stats[stats["season"].isin(p3)].groupby("mlbam_id")[vol].sum().rename("hist")
        last = stats[stats["season"] == p1].set_index("mlbam_id")
        cols = {"age": last["age"] + (s - p1)}
        if "gs_share" in last:
            cols["gs_last"] = last["gs_share"]
        f = pd.concat([h, pd.DataFrame(cols)], axis=1).reset_index()
        rows.append(f.assign(season=s))
    return pd.concat(rows, ignore_index=True)


def frame(proj, act, hist, side):
    a = act[act["part"] == side].drop(columns="part")
    x = None
    for k, p in proj.items():
        q = p[side][["season", "mlbam_id", "rate", "runs_rate", "pt", "rostered"]].rename(
            columns={"rate": f"war_{k}", "runs_rate": f"runs_{k}", "pt": f"pt_{k}",
                     "rostered": f"rost_{k}"})
        x = q if x is None else x.merge(q, on=["season", "mlbam_id"], how="outer")
    x = x[(x["season"] != 2020) & (x["season"] <= 2026)].merge(a, on=["season", "mlbam_id"],
                                                                how="left")
    x = x.merge(hist, on=["season", "mlbam_id"], how="left")
    x[["pt", "war", "runs"]] = x[["pt", "war", "runs"]].fillna(0.0)
    x["hist"] = x["hist"].fillna(0.0)
    return x


def rate_sample(x, side):
    _, min_pt, scale, _ = SIDES[side]
    per = 600.0 if side == "batting" else 180.0
    r = x[(x["pt"] >= min_pt) & x["war_ours"].notna() & x["war_steamer"].notna()
          & x["runs_ours"].notna() & x["runs_steamer"].notna()
          & x["rost_ours"].fillna(False).astype(bool)
          & x["rost_steamer"].fillna(False).astype(bool)].copy()
    w = r["pt"]
    # runs: offense runs per PA (both); pitchers runs above average per inning, sign: saved
    r["a_runs"] = center(r["runs"] / w * scale, r["season"], w)
    for k in ("ours", "steamer"):
        r[f"p_runs_{k}"] = center(r[f"runs_{k}"] * scale, r["season"], w)
        r[f"p_war_{k}"] = center(r[f"war_{k}"] * per, r["season"], w)
    r["a_war"] = center(r["war"] / w * per, r["season"], w)
    return r


def table(r, groups: dict[str, pd.Series], measure: str) -> pd.DataFrame:
    out = {}
    for name, mask in groups.items():
        g = r[mask.reindex(r.index).fillna(False).astype(bool)]
        if len(g) < 60:
            continue
        w = g["pt"]
        eo = g[f"a_{measure}"] - g[f"p_{measure}_ours"]
        es = g[f"a_{measure}"] - g[f"p_{measure}_steamer"]
        d = g[f"p_{measure}_ours"] - g[f"p_{measure}_steamer"]
        y = g[f"a_{measure}"] - g[f"p_{measure}_steamer"]
        X = np.column_stack([np.ones(len(g)), d])
        W = (w / w.sum()).to_numpy()
        XtX = X.T @ (X * W[:, None])
        b = np.linalg.solve(XtX, X.T @ (y.to_numpy() * W))
        res = y.to_numpy() - X @ b
        se = np.sqrt((W * res ** 2).sum() * len(g) / (len(g) - 2) * np.linalg.inv(XtX)[1, 1]
                     / len(g))
        out[name] = {"n": len(g), "ours": wrmse(eo, w), "steamer": wrmse(es, w),
                     "ours - steamer": wrmse(eo, w) - wrmse(es, w),
                     "50/50 blend": wrmse((eo + es) / 2, w),
                     "bias ours": np.average(eo, weights=w),
                     "bias steamer": np.average(es, weights=w),
                     "weight on ours": b[1], "± se": se,
                     "sd disagreement": float(np.sqrt(np.average(d ** 2, weights=w)))}
    return pd.DataFrame(out).T


def groups_for(r, side):
    g = {"all": r["pt"] > 0}
    h = r["hist"]
    if side == "batting":
        g |= {"no MLB PA last 3 yrs": h == 0, "1-599 MLB PA": h.between(1, 599),
              "600-1499": h.between(600, 1499), "1500+": h >= 1500}
    else:
        g |= {"no MLB IP last 3 yrs": h == 0, "1-149 IP": h.between(0.1, 149.9),
              "150-399 IP": h.between(150, 399.9), "400+ IP": h >= 400,
              "starter last season": r["gs_last"] >= 0.5, "reliever last season":
              r["gs_last"] < 0.5}
    g |= {"age <=25": r["age"] <= 25, "age 26-29": r["age"].between(26, 29),
          "age 30-33": r["age"].between(30, 33), "age 34+": r["age"] >= 34,
          "2012-16": r["season"] <= 2016, "2017-21": r["season"].between(2017, 2021),
          "2022-26": r["season"] >= 2022}
    avg = (r["p_runs_ours"] + r["p_runs_steamer"]) / 2
    q = pd.qcut(avg, 5, labels=False, duplicates="drop")
    g |= {f"consensus fifth {i + 1}": q == i for i in range(5)}
    return g


def playing_time(x, side):
    played = (x["pt"] > 0) | (x["pt_ours"].fillna(0) > 0) | (x["pt_steamer"].fillna(0) > 0)
    y = x[played].copy()
    out = {}
    for name, mask in {"all": y["pt"] >= 0, "played": y["pt"] > 0,
                       "no MLB last 3 yrs": y["hist"] == 0,
                       "regulars (hist top half)": y["hist"] >= y["hist"].median()}.items():
        g = y[mask]
        row = {"n": len(g)}
        for k in ("ours", "steamer"):
            e = g[f"pt_{k}"].fillna(0.0) - g["pt"]
            row[f"RMSE {k}"] = float(np.sqrt((e ** 2).mean()))
            row[f"bias {k}"] = float(e.mean())
        out[name] = row
    return pd.DataFrame(out).T


def sign_check(r) -> None:
    for k in ("ours", "steamer"):
        c = np.corrcoef(r["a_runs"], r[f"p_runs_{k}"])[0, 1]
        print(f"   corr actual with {k}: {c:+.3f}")


def main() -> None:
    proj, act, bat, pit = load()
    pd.set_option("display.width", 220)
    for side, stats, vol in (("batting", bat, "pa"), ("pitching", pit, "ip")):
        x = frame(proj, act, history(stats, vol), side)
        r = rate_sample(x, side)
        sign_check(r)
        g = groups_for(r, side)
        unit = "offense runs per 600 PA" if side == "batting" else "runs saved per 9"
        print(f"\n=== {side}: rate, {unit} ===")
        print(table(r, g, "runs").round(3).to_string())
        print(f"\n=== {side}: rate, WAR per {'600 PA' if side == 'batting' else '180 IP'} ===")
        print(table(r, {k: v for k, v in g.items() if k in ("all", "2022-26")}, "war")
              .round(3).to_string())
        print(f"\n=== {side}: playing time ({vol.upper()}) ===")
        print(playing_time(x, side).round(1).to_string())


if __name__ == "__main__":
    main()
