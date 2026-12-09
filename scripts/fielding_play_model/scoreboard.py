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


def load_v2(col):
    def f():
        p = pd.read_parquet(DERIVED / "fielding_plays_v2.parquet")
        return p.assign(credit=p["made"] - p[col])[["season", "mlbam_id", "pos", "home", "credit",
                                                    "opp"]]
    return f


MEASURES = {"v1": load_v1}
if (DERIVED / "fielding_plays_v2.parquet").exists():
    MEASURES["v2 speed+base-out"] = load_v2("q_nopark")
    MEASURES["v2 + park (skill)"] = load_v2("q_park")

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
                        columns=["type", "events", "des", "home_team", "away_team", "inning_topbot"])
    d = d[(d["type"] == "X") & d["events"].isin(OUTS | NOT)
          & ~d["des"].str.contains("bunt", case=False, na=False)]
    home_fields = (d["inning_topbot"] == "Top").to_numpy()
    rows.append(pd.DataFrame({"season": s, "park": d["home_team"].map(abbr).to_numpy(),
                              "team_id": np.where(home_fields, d["home_team"], d["away_team"]),
                              "home": home_fields, "hit": d["events"].isin(NOT).to_numpy()}))
bip = pd.concat(rows)
bip["team_id"] = bip["team_id"].map(abbr)
lg = bip.groupby("season")["hit"].mean()
road = bip[~bip["home"]].groupby(["season", "team_id"])["hit"].agg(["sum", "count"])
road["road"] = RUNS_PER_OUT * (road["count"] * road.index.get_level_values(0).map(lg) - road["sum"])
h = bip.groupby(["season", "park", "home"])["hit"].agg(["mean", "count"]).unstack("home")
hv = pd.DataFrame({"home_vs_visitors": RUNS_PER_OUT * h[("count", True)]
                   * (h[("mean", False)] - h[("mean", True)])})
hv.index = hv.index.set_names(["season", "team_id"])
outcome = road[["road"]].join(hv).reset_index()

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


def team_table(plays):
    P = pts[pts["season"].isin(SEASONS)].merge(S, how="left").merge(D, how="left") \
        .merge(project(plays), how="left")
    P = P[~P["is_catcher"].fillna(False).astype(bool)].fillna({"fld_rate": 0, "drs_rate": 0, "H": 0})
    for c in ("fld_rate", "drs_rate", "H"):
        P[c] = P[c] * P["pa_team"]
    T = P.groupby(["season", "team_id"], as_index=False)[["fld_rate", "drs_rate", "H"]].sum() \
        .merge(outcome, on=["season", "team_id"])
    for c in ("fld_rate", "drs_rate", "H", "road", "home_vs_visitors"):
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
    T = team_table(plays)
    prod = 0.5 * T["fld_rate"] + 0.5 * T["drs_rate"]
    thirds = (T["fld_rate"] + T["drs_rate"] + T["Hs"]) / 3
    row = {"measure": name, "vs Savant range": v["credit"].corr(v["range_runs"]),
           "year-to-year": yty, "sd runs": RUNS_PER_OUT * v["credit"].std(),
           "park sig IF": sig["IF"], "park sig OF": sig["OF"]}
    for y in ("road", "home_vs_visitors"):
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
