"""Home vs road fielding credit, infield (1B, 2B, 3B, SS) vs outfield.

1. Team-level park signature: each team's home-minus-road credit rate per season, and whether it
   repeats year to year (a park effect repeats; noise does not).
2. Player level: does a player's home-minus-road gap repeat for players who stay on the same team
   (park or adaptation) and for players who move (a skill he carries)?
3. Team outcome on road ground balls / road fly balls: infield (outfield) projection from all plays
   vs road plays only, against production's Statcast + DRS.
"""

import duckdb
import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR, DUCKDB_PATH
from bucco.models.player_inputs import drs_fielding_rates, statcast_fielding_rates

PITCHES_DIR = CACHE_DIR / "savant" / "pitches"
PLAYS_PATH = CACHE_DIR / "derived" / "fielding_plays.parquet"     # written by plays.py

PLAYS, PITCHES = PLAYS_PATH, PITCHES_DIR
GROUP = {3: "IF", 4: "IF", 5: "IF", 6: "IF", 7: "OF", 8: "OF", 9: "OF"}
pl = pd.read_parquet(PLAYS)
pl["grp"] = pl["pos"].map(GROUP)
with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
    team = con.sql("select season, mlbam_id, last_team_id as team_id, num_teams, pa "
                   "from marts.player_batting_seasons where not is_pitcher").df()
    pts = con.sql("select season, mlbam_id, team_id, playing_time as pa_team "
                  "from marts.player_team_seasons where part = 'batting'").df()
    teams = con.sql("select team_id, team_abbr, aliases from seeds.teams").df()

ps = pl.groupby(["season", "mlbam_id", "grp", "home"], as_index=False)[["credit", "opp"]].sum()
w = ps.pivot_table(index=["season", "mlbam_id", "grp"], columns="home",
                   values=["credit", "opp"]).reset_index()
w.columns = ["season", "mlbam_id", "grp", "c_road", "c_home", "o_road", "o_home"]
w = w.merge(team, on=["season", "mlbam_id"])
w = w[(w["num_teams"] == 1) & (w["o_home"] >= 60) & (w["o_road"] >= 60)]
w["gap"] = 100 * (w["c_home"] / w["o_home"] - w["c_road"] / w["o_road"])  # per 100 chances

print("1. TEAM PARK SIGNATURE: home-minus-road credit per 100 chances, one team's fielders")
t = w.groupby(["season", "team_id", "grp"]).apply(
    lambda g: 100 * (g["c_home"].sum() / g["o_home"].sum() - g["c_road"].sum() / g["o_road"].sum()),
    include_groups=False).rename("tgap").reset_index()
for g in ("IF", "OF"):
    x = t[t["grp"] == g]
    nxt = x.assign(season=x["season"] - 1)
    m = x.merge(nxt, on=["season", "team_id", "grp"], suffixes=("", "_next"))
    m = m[~m["season"].isin([2019, 2020])]
    print(f"   {g}: sd across team-seasons {x['tgap'].std():.2f}; year-to-year corr "
          f"{m['tgap'].corr(m['tgap_next']):.2f} (n={len(m)})")
    top = x.groupby("team_id")["tgap"].mean().sort_values()
    ab = teams.set_index("team_id")["team_abbr"]
    print(f"      most negative at home: {', '.join(f'{ab[i]} {v:+.1f}' for i, v in top.head(3).items())};"
          f" most positive: {', '.join(f'{ab[i]} {v:+.1f}' for i, v in top.tail(3).items())}")

print("\n2. PLAYER home-minus-road gap: does it repeat next season? (players with 60+ chances "
      "home and road both seasons)")
nxt = w.assign(season=w["season"] - 1)
m = w.merge(nxt, on=["season", "mlbam_id", "grp"], suffixes=("", "_n"))
m = m[~m["season"].isin([2019, 2020])]
for g in ("IF", "OF"):
    for name, mask in {"stayed": m["team_id"] == m["team_id_n"],
                       "moved": m["team_id"] != m["team_id_n"]}.items():
        x = m[(m["grp"] == g) & mask]
        print(f"   {g} {name:<6}: corr {x['gap'].corr(x['gap_n']):+.2f}  (n={len(x)})")
    x = w[w["grp"] == g]
    # how much of a player's gap is his team's park: share of variance explained by team-season mean
    tm = x.merge(t[t["grp"] == g], on=["season", "team_id", "grp"])
    print(f"   {g} player gap sd {x['gap'].std():.2f}; corr with his team-season gap "
          f"{tm['gap'].corr(tm['tgap']):.2f}")

# ---- 3. road outcome by batted-ball type -------------------------------------------------
abbr = {}
for r in teams.itertuples():
    abbr[r.team_abbr] = r.team_id
    for a in str(r.aliases).split("|"):
        if a and a != "nan":
            abbr[a] = r.team_id
OUTS = {"field_out", "force_out", "grounded_into_double_play", "double_play", "sac_fly",
        "fielders_choice_out", "fielders_choice", "sac_fly_double_play", "triple_play"}
NOT = {"single", "double", "triple", "field_error"}
SEASONS = [s for s in range(2017, 2027) if s != 2020]
rows = []
for s in SEASONS:
    d = pd.read_parquet(PITCHES / f"season={s}.parquet",
                        columns=["type", "events", "des", "away_team", "inning_topbot", "bb_type"])
    d = d[(d["type"] == "X") & d["events"].isin(OUTS | NOT) & (d["inning_topbot"] == "Bot")
          & ~d["des"].str.contains("bunt", case=False, na=False)]
    d["grp"] = np.where(d["bb_type"].eq("ground_ball").fillna(False).to_numpy(bool), "IF", "OF")
    g = d.assign(non_out=d["events"].isin(NOT)).groupby(["away_team", "grp"])["non_out"] \
        .agg(["sum", "count"]).reset_index()
    rate = g.groupby("grp")[["sum", "count"]].transform("sum")
    g["saved"] = 0.8 * (rate["sum"] / rate["count"] * g["count"] - g["sum"])
    g["team_id"] = g["away_team"].map(abbr)
    rows.append(g.assign(season=s))
out = pd.concat(rows)

pa = team[["season", "mlbam_id", "pa"]]
S = statcast_fielding_rates()
D = drs_fielding_rates()


def proj(sub, k=2000.0, scale=1.0):
    hb = sub.groupby(["season", "mlbam_id"], as_index=False)["credit"].sum().merge(pa)
    hb["runs"] = 0.8 * scale * hb["credit"]
    parts = [hb.assign(season=hb["season"] + i, r=wt * hb["runs"], p=wt * hb["pa"])
             for i, wt in enumerate((3, 2, 1), 1)]
    t = pd.concat(parts).groupby(["season", "mlbam_id"], as_index=False)[["r", "p"]].sum()
    return t.assign(H=t["r"] / (t["p"] + k))[["season", "mlbam_id", "H"]]


print("\n3. TEAM OUTCOME, road balls in play only (fielding team away): correlation with projection")
print("   (each fielder's projection times his PA with the team; non-catchers)")
for g, bb in (("IF", "ground balls"), ("OF", "air balls")):
    sub = pl[pl["grp"] == g]
    P = pts[pts["season"].isin(SEASONS)].merge(S, how="left").merge(D, how="left")
    P = P[~P["is_catcher"].fillna(False).astype(bool)]
    P = P.merge(proj(sub).rename(columns={"H": "H_all"}), how="left") \
         .merge(proj(sub[~sub["home"]], scale=2.0).rename(columns={"H": "H_road"}), how="left")
    P = P.fillna({"fld_rate": 0, "drs_rate": 0, "H_all": 0, "H_road": 0})
    for c in ("fld_rate", "drs_rate", "H_all", "H_road"):
        P[c] = P[c] * P["pa_team"]
    T = P.groupby(["season", "team_id"], as_index=False)[["fld_rate", "drs_rate", "H_all", "H_road"]] \
        .sum().merge(out[out["grp"] == g][["season", "team_id", "saved"]])
    for c in ("fld_rate", "drs_rate", "H_all", "H_road", "saved"):
        T[c] = T[c] - T.groupby("season")[c].transform("mean")
    sd = T["fld_rate"].std()
    for c in ("H_all", "H_road"):
        T[c + "_s"] = T[c] * sd / T[c].std()
    cands = {"Production (Statcast + DRS)": 0.5 * T["fld_rate"] + 0.5 * T["drs_rate"],
             "Homebrew, all plays": T["H_all"], "Homebrew, road plays only": T["H_road"],
             "Thirds, homebrew all plays": (T["fld_rate"] + T["drs_rate"] + T["H_all_s"]) / 3,
             "Thirds, homebrew road only": (T["fld_rate"] + T["drs_rate"] + T["H_road_s"]) / 3}
    base = None
    print(f"   {g} (outcome: road {bb}, {len(T)} team-seasons)")
    for name, x in cands.items():
        per = pd.DataFrame({"x": x, "y": T["saved"], "s": T["season"]}).groupby("s").apply(
            lambda q: q["x"].corr(q["y"]), include_groups=False)
        if base is None:
            base = per
        print(f"     {name:<30} {np.corrcoef(x, T['saved'])[0, 1]:.3f}   better than production "
              f"in {(per > base).sum()}/{len(per)}")
