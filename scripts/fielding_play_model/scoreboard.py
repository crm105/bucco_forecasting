"""Scoreboard for a play-level fielding measure (docs/R&D/fielding_play_model.md).

    uv run python scripts/fielding_play_model/scoreboard.py

Scores each measure in MEASURES on:
1. validity: season runs against Savant range runs; year-to-year reliability; spread
2. park signature: does a team's home-minus-road gap repeat next season (IF / OF)?
3. team outcome, 2017-2026 without 2020, correlation with the preseason projection (3:2:1 per PA,
   ballast 2,000 PA, times the player's PA with the team; non-catchers):
   - road: the team fielding away from home (park averages out: skill)
   - home vs visitors: the team fielding at home minus visiting teams fielding in the same park
     that season, per ball (park main effect removed: skill plus fit to the park)
   Each also blended in thirds with Statcast and DRS (the measure rescaled to Statcast's spread),
   against production (Statcast and DRS, half each).
4. each outcome also in run values (" runs": season mean Statcast delta_run_exp of what happened,
   so a triple costs more than a single) as well as outs (every hit 0.8 runs).
5. the same team outcomes split infield / outfield: ground balls and popups against air balls
   (fly balls and line drives). Each player's projection is split by his share of opportunities
   at infield and outfield positions that season, the same split for every measure.
"""
import duckdb
import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR, DUCKDB_PATH
from bucco.models.player_inputs import drs_fielding_rates, statcast_fielding_rates

PITCHES_DIR = CACHE_DIR / "savant" / "pitches"
DERIVED = CACHE_DIR / "derived"
RUNS_PER_OUT = 0.8
SEASONS = [s for s in range(2017, 2027) if s != 2020]
GROUP = {3: "IF", 4: "IF", 5: "IF", 6: "IF", 7: "OF", 8: "OF", 9: "OF"}
OUTS = {"field_out", "force_out", "grounded_into_double_play", "double_play", "sac_fly",
        "fielders_choice_out", "fielders_choice", "sac_fly_double_play", "triple_play"}
NOT = {"single", "double", "triple", "field_error"}


def load_v1():
    p = pd.read_parquet(DERIVED / "fielding_plays.parquet")
    return p[["season", "mlbam_id", "pos", "home", "credit", "opp"]]


def load_v2(col, file="fielding_plays_v2.parquet", teammate_outs=False):
    """Credit made - q. With teammate_outs, a teammate's out costs a fielder nothing: on an out
    the fielder who started it gets 1 - P(out) and the rest 0; on a hit each gets -q (still zero
    on average for every fielder)."""
    def f():
        p = pd.read_parquet(DERIVED / file)
        credit = p["made"] - p[col]
        if teammate_outs:
            pout = p[col.replace("q_", "pout_")]
            credit = np.where(p["out"] == 1, p["made"] * (1 - pout), -p[col])
        return p.assign(credit=credit)[["season", "mlbam_id", "pos", "home", "credit", "opp"]]
    return f


def load_v3(model="park"):
    """Run-value credit (plays_v3.py): team runs saved on the ball, ev - rv, all to the fielder
    who started an out (teammates 0); on a hit shared by q[j] / P(out). Returned in outs
    (divided by RUNS_PER_OUT) so the scoreboard's runs conversion gives runs back."""
    def f():
        p = pd.read_parquet(DERIVED / "fielding_plays_v3.parquet")
        saved = p[f"ev_{model}"] - p["rv"]
        share = p[f"q_{model}"] / p[f"pout_{model}"].clip(lower=1e-6)
        credit = np.where(p["out"] == 1, p["made"] * saved, share * saved) / RUNS_PER_OUT
        return p.assign(credit=credit)[["season", "mlbam_id", "pos", "home", "credit", "opp"]]
    return f


MEASURES = {}
if (DERIVED / "fielding_plays_v2.parquet").exists():
    MEASURES["v2 + park, teammate outs free"] = load_v2("q_park", teammate_outs=True)
if (DERIVED / "fielding_plays_v3.parquet").exists():
    MEASURES["v3 run values, park, teammate outs free"] = load_v3("park")

with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
    pa = con.sql("select season, mlbam_id, pa, last_team_id as team_id, num_teams "
                 "from marts.player_batting_seasons where not is_pitcher and pa > 0").df()
    pts = con.sql("select season, mlbam_id, team_id, playing_time as pa_team "
                  "from marts.player_team_seasons where part = 'batting'").df()
    teams = con.sql("select team_id, team_abbr, aliases from seeds.teams").df()
sav = pd.concat(pd.read_parquet(f) for f in sorted((CACHE_DIR / "savant" / "fielding").glob("*.parquet")))
sav = sav[sav["outs_2"] < 0.5 * sav["outs_total"]]

# ---- outcomes ---------------------------------------------------------------------------
abbr = {}
for r in teams.itertuples():
    abbr[r.team_abbr] = r.team_id
    for a in str(r.aliases).split("|"):
        if a and a != "nan":
            abbr[a] = r.team_id
rows = []
for s in SEASONS:
    d = pd.read_parquet(PITCHES_DIR / f"season={s}.parquet",
                        columns=["type", "events", "des", "home_team", "away_team", "inning_topbot",
                                 "bb_type", "delta_run_exp"])
    d = d[(d["type"] == "X") & d["events"].isin(OUTS | NOT)
          & ~d["des"].str.contains("bunt", case=False, na=False)]
    home_fields = (d["inning_topbot"] == "Top").to_numpy()
    kind = np.where(d["events"].isin(OUTS), "out", d["events"])
    rv = d.groupby(kind)["delta_run_exp"].transform("mean")    # season mean run value by outcome
    rows.append(pd.DataFrame({"season": s, "park": d["home_team"].map(abbr).to_numpy(),
                              "team_id": np.where(home_fields, d["home_team"], d["away_team"]),
                              "home": home_fields, "hit": d["events"].isin(NOT).to_numpy(),
                              "bb_type": d["bb_type"].to_numpy(), "rv": rv.to_numpy()}))
bip = pd.concat(rows)
bip["team_id"] = bip["team_id"].map(abbr)
bip["grp"] = bip["bb_type"].map({"ground_ball": "IF", "popup": "IF",
                                 "fly_ball": "OF", "line_drive": "OF"})


bip["cost_outs"] = RUNS_PER_OUT * bip["hit"]        # every hit costs the same
bip["cost_runs"] = bip["rv"]                         # run value of what happened


def outcomes(b, sfx="", cost="cost_outs"):
    lg = b.groupby("season")[cost].mean()
    road = b[~b["home"]].groupby(["season", "team_id"])[cost].agg(["sum", "count"])
    road["road" + sfx] = road["count"] * road.index.get_level_values(0).map(lg) - road["sum"]
    h = b.groupby(["season", "park", "home"])[cost].agg(["mean", "count"]).unstack("home")
    hv = pd.DataFrame({"home_vs_visitors" + sfx: h[("count", True)]
                       * (h[("mean", False)] - h[("mean", True)])})
    hv.index = hv.index.set_names(["season", "team_id"])
    return road[["road" + sfx]].join(hv)


parts = []
for cost, tag in (("cost_outs", ""), ("cost_runs", " runs")):
    parts += [outcomes(bip, tag, cost), outcomes(bip[bip["grp"] == "IF"], f"{tag} IF", cost),
              outcomes(bip[bip["grp"] == "OF"], f"{tag} OF", cost)]
outcome = pd.concat(parts, axis=1).reset_index()
YS = [c for c in outcome.columns if c not in ("season", "team_id")]

S = statcast_fielding_rates()
D = drs_fielding_rates()


def project(plays, k=2000.0):
    hb = plays.groupby(["season", "mlbam_id"], as_index=False)["credit"].sum().merge(
        pa[["season", "mlbam_id", "pa"]])
    hb["runs"] = RUNS_PER_OUT * hb["credit"]
    parts = [hb.assign(season=hb["season"] + i, r=w * hb["runs"], p=w * hb["pa"])
             for i, w in enumerate((3, 2, 1), 1)]
    t = pd.concat(parts).groupby(["season", "mlbam_id"], as_index=False)[["r", "p"]].sum()
    return t.assign(H=t["r"] / (t["p"] + k))[["season", "mlbam_id", "H"]]


def team_table(plays, grp=None):
    """Team projection against outcomes; grp 'IF' or 'OF' weights each player's projected runs
    by his share of opportunities at that group's positions in the season."""
    P = pts[pts["season"].isin(SEASONS)].merge(S, how="left").merge(D, how="left") \
        .merge(project(plays), how="left")
    P = P[~P["is_catcher"].fillna(False).astype(bool)].fillna({"fld_rate": 0, "drs_rate": 0, "H": 0})
    w = P["pa_team"]
    if grp is not None:
        o = plays.groupby(["season", "mlbam_id", "grp"])["opp"].sum().unstack("grp", fill_value=0)
        share = (o[grp] / o.sum(axis=1)).rename("share").reset_index()
        w = w * P[["season", "mlbam_id"]].merge(share, how="left")["share"].fillna(0).to_numpy()
    for c in ("fld_rate", "drs_rate", "H"):
        P[c] = P[c] * w
    T = P.groupby(["season", "team_id"], as_index=False)[["fld_rate", "drs_rate", "H"]].sum() \
        .merge(outcome, on=["season", "team_id"])
    for c in ("fld_rate", "drs_rate", "H", *YS):
        T[c] = T[c] - T.groupby("season")[c].transform("mean")
    T["Hs"] = T["H"] * T["fld_rate"].std() / T["H"].std()
    return T


def corrs(T, x, y, base=None):
    per = pd.DataFrame({"x": x, "y": T[y], "s": T["season"]}).groupby("s").apply(
        lambda q: q["x"].corr(q["y"]), include_groups=False)
    better = "" if base is None else f" ({(per > base).sum()}/{len(per)})"
    return np.corrcoef(x, T[y])[0, 1], per, better


report = []
for name, loader in MEASURES.items():
    plays = loader()
    plays["grp"] = plays["pos"].map(GROUP)
    ps = plays.groupby(["season", "mlbam_id"], as_index=False)[["credit", "opp"]].sum()
    v = ps.merge(sav, on=["season", "mlbam_id"])
    v = v[v["outs_total"] >= 1500]
    a = ps.merge(ps.assign(season=ps["season"] - 1), on=["season", "mlbam_id"], suffixes=("", "_n"))
    a = a[(a["opp"] > 200) & (a["opp_n"] > 200)]
    yty = (a["credit"] / a["opp"]).corr(a["credit_n"] / a["opp_n"])
    # park signature
    g = plays.groupby(["season", "mlbam_id", "grp", "home"])[["credit", "opp"]].sum().unstack("home")
    g.columns = ["c_road", "c_home", "o_road", "o_home"]
    g = g.reset_index().merge(pa[pa["num_teams"] == 1][["season", "mlbam_id", "team_id"]])
    tg = g.groupby(["season", "team_id", "grp"])[["c_road", "c_home", "o_road", "o_home"]].sum()
    tg["gap"] = 100 * (tg["c_home"] / tg["o_home"] - tg["c_road"] / tg["o_road"])
    tg = tg.reset_index()
    sig = {}
    for grp in ("IF", "OF"):
        x = tg[tg["grp"] == grp]
        m = x.merge(x.assign(season=x["season"] - 1), on=["season", "team_id", "grp"],
                    suffixes=("", "_n"))
        m = m[~m["season"].isin([2019, 2020])]
        sig[grp] = m["gap"].corr(m["gap_n"])
    row = {"measure": name, "vs Savant range": v["credit"].corr(v["range_runs"]),
           "year-to-year": yty, "sd runs": RUNS_PER_OUT * v["credit"].std(),
           "park sig IF": sig["IF"], "park sig OF": sig["OF"]}
    for grp in (None, "IF", "OF"):
        T = team_table(plays, grp)
        prod = 0.5 * T["fld_rate"] + 0.5 * T["drs_rate"]
        thirds = (T["fld_rate"] + T["drs_rate"] + T["Hs"]) / 3
        for y in ("road", "home_vs_visitors", "road runs", "home_vs_visitors runs"):
            y = y if grp is None else f"{y} {grp}"
            rp, base, _ = corrs(T, prod, y)
            rh, _, bh = corrs(T, T["H"], y, base)
            rt, _, bt = corrs(T, thirds, y, base)
            row[f"{y}: production"] = f"{rp:.3f}"
            row[f"{y}: alone"] = f"{rh:.3f}{bh}"
            row[f"{y}: thirds"] = f"{rt:.3f}{bt}"
    report.append(row)
    print(f"scored {name}", flush=True)

r = pd.DataFrame(report).set_index("measure").T
print(r.to_string(float_format=lambda x: f"{x:.3f}"))
print("\n(n/9: seasons better than production. Park sig: lower means less park in the measure.)")
