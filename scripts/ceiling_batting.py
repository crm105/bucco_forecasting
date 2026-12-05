"""Ceiling checks for three batting ideas (docs/R&D/calibration.md), before any refit.

From the frontier's cached walk-forward projections (diagnose_calibration.py) against actual
park-neutral WAR. Rate error is actual minus projected WAR per 600 PA, centered by season,
hitters with 100+ PA. Team wins are scored as in eval_teammate_adjust.py: actual wins on total
projected WAR, the slope fitted on earlier seasons, seasons 2015-26.

1. Thin-history hitters (no MLB time last season; below-median projected PA): their slope of
   actual on projected rate, weighted by projected PA (no in-season selection) and by actual
   PA. Then the best case: each group's projection rescaled by its slope fitted on earlier
   seasons (projected-PA weights), applied to the team allocation, and scored on player error
   and team wins.
2. Platoon advantage: each team's share of plate appearances with the platoon advantage (batter
   opposite the pitcher's hand; switch hitters always), from MLB Statcast, against the team's
   batting WAR error. Same-season, so an upper bound on what any platoon-aware lineup could
   gain: the share of team batting error variance it explains, and the team wins RMSE with it
   added to the walk-forward fit.
3. Swing path (bat tracking not yet in the models: swing length, swing path tilt, attack
   direction, contact point depth), last season's averages against this season's rate error,
   2025-26: the share of variance explained, out of sample by leaving one season out.

    PYTHONPATH=scripts uv run python scripts/ceiling_batting.py
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
from diagnose_calibration import center, load, player_frame, wslope

from bucco.config import DUCKDB_PATH

PITCHES = "data/cache/savant/pitches/*.parquet"
FIRST_SCORED = 2015
MIN_PA = 100.0
SWING = ["swing_length", "swing_path_tilt", "attack_direction",
         "intercept_ball_minus_batter_pos_y_inches"]


def wrmse(e, w=None) -> float:
    return float(np.sqrt(np.average(np.square(e), weights=w)))


def nxt(s):
    return s + 1 + (s + 1 == 2020)


def team_wins_rmse(t: pd.DataFrame, cols: list[str], seasons) -> float:
    """Walk-forward: wins on cols (centered by season), fitted on earlier seasons."""
    errs = []
    for s in seasons:
        past, cur = t[t["season"] < s], t[t["season"] == s]
        b = np.linalg.lstsq(past[cols].to_numpy(), past["w"].to_numpy(), rcond=None)[0]
        errs.append(cur["w"] - cur[cols].to_numpy() @ b)
    return wrmse(pd.concat(errs))


def team_frame(proj, wins, bat_war) -> pd.DataFrame:
    t = pd.concat([bat_war.rename("bat"),
                   proj["pitching_team"].groupby(["season", "team_id"])["war"].sum()
                   .rename("pit")], axis=1).reset_index().merge(wins, on=["season", "team_id"])
    t["tot"] = t["bat"] + t["pit"]
    return center(t, ["bat", "pit", "tot", "w"])


def thin_history(proj, act, wins) -> None:
    x = player_frame(proj, act, "batting")
    played = act[act["part"] == "batting"][["season", "mlbam_id"]].drop_duplicates()
    played["season"] = played["season"].map(nxt)
    played = played.drop_duplicates()                 # 2019 and 2020 both lead to 2021
    x = x.merge(played.assign(prior=True), on=["season", "mlbam_id"], how="left")
    x["prior"] = x["prior"].fillna(False).astype(bool)
    med = x.groupby("season")["pt_proj"].transform("median")
    x["group"] = np.where(~x["prior"], "no MLB last season",
                          np.where(x["pt_proj"] < med, "part-timer", "regular"))
    x["group"] = x["group"].where(x["group"] != "part-timer", "regular")  # 0 with 100+ PA
    d = x[x["pt"] >= MIN_PA].copy()
    d = center(d, ["rate_proj", "rate_act"], "pt")
    d["err"] = d["rate_act"] - d["rate_proj"]
    print("1. Thin-history hitters: slope of actual on projected rate (t vs 1)\n")
    print(f"   {'group':<22}{'n':>6}{'actual-PA wts':>16}{'projected-PA wts':>19}")
    for g, s in d.groupby("group"):
        a = wslope(s["rate_act"], s["rate_proj"], s["pt"])
        p = wslope(s["rate_act"], s["rate_proj"], s["pt_proj"].clip(lower=1))
        print(f"   {g:<22}{len(s):>6}{a[0]:>10.2f} ({a[1]:+.1f}){p[0]:>13.2f} ({p[1]:+.1f})")

    seasons = sorted(s for s in d["season"].unique() if s >= FIRST_SCORED)
    adj = []
    for s in seasons:
        past = d[d["season"] < s]
        k, c = {"regular": 1.0}, {"regular": 0.0}
        for g, p in past.groupby("group"):
            if g == "regular":
                continue
            w = p["pt_proj"].clip(lower=1)
            k[g] = wslope(p["rate_act"], p["rate_proj"], w)[0]
            c[g] = np.average(p["rate_act"] - k[g] * p["rate_proj"], weights=w)
        cur = x[x["season"] == s]
        r = cur[cur["pt"] >= MIN_PA]
        m = np.average(r["rate_proj"], weights=r["pt"])   # the season center used for d
        adj.append(cur.assign(rate_new=cur["rate_proj"] + cur["group"].map(c)
                              + (cur["group"].map(k) - 1) * (cur["rate_proj"] - m)))
    a = pd.concat(adj)
    sc = a[a["pt"] >= MIN_PA].copy()
    for c in ("rate_proj", "rate_new", "rate_act"):
        sc[c] = sc[c] - (sc[c] * sc["pt"]).groupby(sc["season"]).transform("sum") \
            / sc["pt"].groupby(sc["season"]).transform("sum")
    print(f"\n   best case, each thin group rescaled by its earlier-season slope "
          f"(last fit: {', '.join(f'{g} {v:.2f}' for g, v in k.items() if g != 'regular')})")
    for wname, w in (("actual PA", sc["pt"]), ("projected PA", sc["pt_proj"].clip(lower=1))):
        b, n = wrmse(sc["rate_act"] - sc["rate_proj"], w), wrmse(sc["rate_act"] - sc["rate_new"], w)
        print(f"   player rate RMSE per 600 PA, {wname} weights: {b:.4f} -> {n:.4f} "
              f"({n / b - 1:+.2%})")
    alloc = proj["batting_team"].merge(a[["season", "mlbam_id", "rate_proj", "rate_new"]],
                                       on=["season", "mlbam_id"], how="left")
    alloc["war_new"] = alloc["war"] + (alloc["rate_new"] - alloc["rate_proj"]).fillna(0.0) \
        * alloc["pt"] / 600
    base = team_frame(proj, wins, alloc.groupby(["season", "team_id"])["war"].sum())
    new = team_frame(proj, wins, alloc.groupby(["season", "team_id"])["war_new"].sum())
    print(f"   team wins RMSE: {team_wins_rmse(base, ['tot'], seasons):.3f} -> "
          f"{team_wins_rmse(new, ['tot'], seasons):.3f}")


def platoon(proj, act, wins) -> None:
    q = f"""
        select game_year as season,
               case when inning_topbot = 'Top' then away_team else home_team end as team_abbr,
               count(*) as pa,
               avg(case when stand <> p_throws then 1.0 else 0.0 end) as adv
        from '{PITCHES}'
        where game_type = 'R' and events is not null and game_year <> 2020
        group by 1, 2"""
    pl = duckdb.sql(q).df()
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        ids = con.sql("select distinct season, team_id, team_abbr from marts.team_seasons").df()
    pl = pl.merge(ids, on=["season", "team_abbr"])
    a = act[act["part"] == "batting"].groupby(["season", "team_id"])["war"].sum()
    t = team_frame(proj, wins, proj["batting_team"].groupby(["season", "team_id"])["war"].sum())
    t = t.merge(a.rename("bat_act").reset_index(), on=["season", "team_id"]) \
        .merge(pl[["season", "team_id", "adv"]], on=["season", "team_id"])
    t = center(t, ["bat_act", "adv"])
    seasons = sorted(s for s in t["season"].unique() if s >= FIRST_SCORED)
    # batting error after the walk-forward compression slope
    X = np.column_stack([t["bat"], t["adv"]])
    b = np.linalg.lstsq(X, t["bat_act"], rcond=None)[0]
    r0 = t["bat_act"] - np.polyfit(t["bat"], t["bat_act"], 1)[0] * t["bat"]
    r1 = t["bat_act"] - X @ b
    sd = t["adv"].std()
    print(f"\n2. Platoon advantage ({len(t)} team-seasons; sd of share {sd:.3f}, "
          f"range {t['adv'].min():+.3f} to {t['adv'].max():+.3f})")
    print(f"   team batting WAR per +1 sd of platoon share, same season: {b[1] * sd:+.2f}; "
          f"error variance explained {1 - (r1 ** 2).sum() / (r0 ** 2).sum():.1%}")
    t["prev_adv"] = t.set_index(["season", "team_id"])["adv"].rename(None).reindex(
        list(zip(t["season"].map(lambda s: s - 1 - (s - 1 == 2020)), t["team_id"],
                 strict=True))).to_numpy()
    print(f"   year-to-year r of a team's platoon share: "
          f"{t[['adv', 'prev_adv']].corr().iloc[0, 1]:.2f}")
    print(f"   team wins RMSE, walk-forward: {team_wins_rmse(t, ['tot'], seasons):.3f}; "
          f"with same-season platoon share (upper bound) "
          f"{team_wins_rmse(t, ['tot', 'adv'], seasons):.3f}")


def swing_path(proj, act) -> None:
    cols = ", ".join(f"avg({c}) as {c}" for c in SWING)
    q = f"""select game_year as season, batter as mlbam_id, count(bat_speed) as swings, {cols}
            from '{PITCHES}' where game_type = 'R' and bat_speed is not null
            and game_year >= 2024 group by 1, 2 having count(bat_speed) >= 200"""
    sw = duckdb.sql(q).df()
    sw["season"] = sw["season"].map(nxt)
    x = player_frame(proj, act, "batting")
    d = x[x["pt"] >= MIN_PA].copy()
    d = center(d, ["rate_proj", "rate_act"], "pt")
    d["err"] = d["rate_act"] - d["rate_proj"]
    d = d.merge(sw, on=["season", "mlbam_id"])
    d = center(d, SWING, "pt")
    pred = pd.Series(0.0, index=d.index)
    for s in d["season"].unique():
        tr, te = d[d["season"] != s], d["season"] == s
        X = np.column_stack([np.ones(len(tr)), tr[SWING]])
        W = np.sqrt(tr["pt"] / tr["pt"].sum())
        b = np.linalg.lstsq(X * W.to_numpy()[:, None], tr["err"] * W, rcond=None)[0]
        pred[te] = b[0] + d.loc[te, SWING].to_numpy() @ b[1:]
    base, new = wrmse(d["err"], d["pt"]), wrmse(d["err"] - pred, d["pt"])
    print(f"\n3. Swing path, last season ({len(d)} hitters, seasons "
          f"{d['season'].min()}-{d['season'].max()}): rate RMSE {base:.4f} -> {new:.4f} "
          f"({new / base - 1:+.2%}) out of sample; in-sample t:")
    for c in SWING:
        X = np.column_stack([np.ones(len(d)), d[c]])
        W = d["pt"].to_numpy() / d["pt"].sum()
        XtX = X.T @ (X * W[:, None])
        b = np.linalg.solve(XtX, X.T @ (d["err"].to_numpy() * W))
        r = d["err"].to_numpy() - X @ b
        se = np.sqrt((W * r ** 2).sum() * len(d) / (len(d) - 2) * np.linalg.inv(XtX)[1, 1]
                     / len(d))
        print(f"   {c:<42} t {b[1] / se:+.1f}")


def main() -> None:
    proj, act, _, _ = load()
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        wins = con.sql("select season, team_id, win_pct * 162 as w from marts.team_seasons").df()
    thin_history(proj, act, wins)
    platoon(proj, act, wins)
    swing_path(proj, act)


if __name__ == "__main__":
    main()
