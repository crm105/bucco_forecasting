"""Project play-level fielding per chance, by position, instead of per PA (fielding_play_model.md).

    uv run python scripts/fielding_play_model/chances.py [plays file]

Plays file default fielding_plays_v4.parquet (credit: the ballpark in, teammates' outs free).
Per chance: for each position, the player's credit per chance over the three seasons before
(3:2:1, weights scaled so last season counts 1), shrunk by k chances of zero. k per position
comes from its split-half reliability (odd vs even games), not from outcomes: a half season of n
chances with reliability r implies k = n (1 - r) / r. Projected runs = sum over positions of
rate x projected chances, where projected chances = his chances per PA at that position (3:2:1)
x PA. Per PA (current): credit per PA, 3:2:1, 1,000 PA of zero, x PA.
Scored three ways, seasons 2017-2026 without 2020, non-catchers:
1. player level against measured fielding next season (Statcast, DRS, play), as
   cross_yardstick.py, 200+ PA, by outfielders / infielders
2. team: correlation with team runs saved on balls in play (run values, park-neutral)
3. wins proxy: frontier error + 0.098 x (team projection - production)
Sensitivity: k halved and doubled; and pooled, one rate per chance across his positions.
"""
import sys

import duckdb
import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR, DUCKDB_PATH
from bucco.evaluate.backtest import load_results
from bucco.models.player_inputs import (
    drs_fielding_rates,
    play_fielding_rates,
    statcast_fielding_rates,
)

FILE = sys.argv[1] if len(sys.argv) > 1 else "fielding_plays_v4.parquet"
SEASONS = [s for s in range(2017, 2027) if s != 2020]
W = (1.0, 2 / 3, 1 / 3)
OUTS = {"field_out", "force_out", "grounded_into_double_play", "double_play", "sac_fly",
        "fielders_choice_out", "fielders_choice", "sac_fly_double_play", "triple_play"}
NOT = {"single", "double", "triple", "field_error"}

plays = pd.read_parquet(CACHE_DIR / "derived" / FILE,
                        columns=["season", "game_pk", "mlbam_id", "pos", "made", "out", "q_park",
                                 "pout_park", "opp"])
plays["runs"] = 0.8 * (plays["made"] * (1 - plays["pout_park"])).where(plays["out"] == 1,
                                                                       -plays["q_park"])
with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
    pa = con.sql("select season, mlbam_id, pa from marts.player_batting_seasons "
                 "where not is_pitcher and pa > 0").df()
    m = con.sql("select b.season, b.mlbam_id, b.pa, f.fielding_runs as m_statcast, "
                "d.drs_runs as drs from marts.player_batting_seasons b "
                "left join staging.stg_savant__fielding f using (season, mlbam_id) "
                "left join staging.stg_bref__fielding d using (season, mlbam_id) "
                "where not b.is_pitcher and b.pa > 0").df()
    pts = con.sql("select season, mlbam_id, team_id, playing_time as pa_team "
                  "from marts.player_team_seasons where part = 'batting'").df()
    teams = con.sql("select team_id, team_abbr, aliases from seeds.teams").df()

# ---- k per position from split-half reliability ------------------------------------------
plays["half"] = plays["game_pk"] % 2
h = plays.groupby(["season", "mlbam_id", "pos", "half"])[["runs", "opp"]].sum().unstack("half")
h.columns = ["r0", "r1", "o0", "o1"]
h = h[(h["o0"] >= 40) & (h["o1"] >= 40)].reset_index()
K = {}
for j, x in h.groupby("pos"):
    r = (x["r0"] / x["o0"]).corr(x["r1"] / x["o1"])
    n = 0.5 * (x["o0"] + x["o1"]).mean()
    K[j] = n * (1 - r) / r
    print(f"position {j}: half-season chances {n:.0f}, split-half r {r:.3f}, k {K[j]:.0f}")


def per_chance(scale=1.0):
    s = plays.groupby(["season", "mlbam_id", "pos"], as_index=False)[["runs", "opp"]].sum() \
        .merge(pa, on=["season", "mlbam_id"])
    parts = [s.assign(season=s["season"] + i, r=w * s["runs"], o=w * s["opp"], p=w * s["pa"])
             for i, w in enumerate(W, 1)]
    t = pd.concat(parts).groupby(["season", "mlbam_id", "pos"], as_index=False)[
        ["r", "o", "p"]].sum()
    # chances per PA at this position: over all his PA in those seasons
    pa_w = pd.concat([pa.assign(season=pa["season"] + i, p=w * pa["pa"])
                      for i, w in enumerate(W, 1)]).groupby(["season", "mlbam_id"])["p"].sum()
    t["rate"] = t["r"] / (t["o"] + scale * t["pos"].map(K))
    t["cpp"] = t["o"] / t.set_index(["season", "mlbam_id"]).index.map(pa_w).to_numpy()
    t["runs_per_pa"] = t["rate"] * t["cpp"]
    return t.groupby(["season", "mlbam_id"], as_index=False)["runs_per_pa"].sum()


def pooled(scale=1.0):
    """One rate per chance across his positions, k the chance-weighted mean of theirs."""
    s = plays.groupby(["season", "mlbam_id", "pos"], as_index=False)[["runs", "opp"]].sum() \
        .merge(pa, on=["season", "mlbam_id"])
    s["ko"] = s["opp"] * s["pos"].map(K)
    parts = [s.assign(season=s["season"] + i, r=w * s["runs"], o=w * s["opp"], ko=w * s["ko"])
             for i, w in enumerate(W, 1)]
    t = pd.concat(parts).groupby(["season", "mlbam_id"], as_index=False)[["r", "o", "ko"]].sum()
    pa_w = pd.concat([pa.assign(season=pa["season"] + i, p=w * pa["pa"])
                      for i, w in enumerate(W, 1)]).groupby(["season", "mlbam_id"])["p"].sum()
    t["rate"] = t["r"] / (t["o"] + scale * t["ko"] / t["o"])
    t["cpp"] = t["o"] / t.set_index(["season", "mlbam_id"]).index.map(pa_w).to_numpy()
    t["runs_per_pa"] = t["rate"] * t["cpp"]
    return t[["season", "mlbam_id", "runs_per_pa"]]


PROJ_PLAY = {"play per PA": play_fielding_rates(reg_pa=1000.0, plays=plays)
             .rename(columns={"play_rate": "runs_per_pa"})[["season", "mlbam_id", "runs_per_pa"]],
             "play per chance": per_chance(1.0),
             "play per chance, k/2": per_chance(0.5),
             "play per chance, 2k": per_chance(2.0),
             "play per chance, pooled": pooled(1.0)}

# ---- 1. player level ---------------------------------------------------------------------
lg = m.groupby("season")["drs"].sum() / m.groupby("season")["pa"].sum()
m["m_drs"] = m["drs"] - m["pa"] * m["season"].map(lg)
pl = plays.assign(of=plays["opp"].where(plays["pos"] >= 7, 0.0)) \
    .groupby(["season", "mlbam_id"], as_index=False)[["runs", "opp", "of"]].sum()
pl["of_share_now"] = pl["of"] / pl["opp"]
m = m.merge(pl.rename(columns={"runs": "m_play"})[["season", "mlbam_id", "m_play",
                                                   "of_share_now"]])
S, D = statcast_fielding_rates(), drs_fielding_rates()
m = m.merge(S, how="left").merge(D, how="left")
for name, t in PROJ_PLAY.items():
    m = m.merge(t.rename(columns={"runs_per_pa": name}), how="left")
m = m[m["season"].isin(SEASONS) & (m["pa"] >= 200) & ~m["is_catcher"].fillna(False)]
m = m.dropna(subset=["m_statcast", "drs", "m_play", "fld_rate", "drs_rate", *PROJ_PLAY])
proj = {"statcast": m["fld_rate"], "drs": m["drs_rate"],
        "production": 0.5 * (m["fld_rate"] + m["drs_rate"]),
        **{k: m[k] for k in PROJ_PLAY}}
YARD = {"statcast": "m_statcast", "drs": "m_drs", "play": "m_play"}
for k, v in proj.items():
    m["p_" + k] = v * m["pa"]
for c in [*YARD.values(), *["p_" + k for k in proj]]:
    m[c] = m[c] - m.groupby("season")[c].transform("mean")
for label, x in (("all", m), ("outfielders", m[m["of_share_now"] >= 0.5]),
                 ("infielders", m[m["of_share_now"] < 0.5])):
    t = pd.DataFrame({k: {y: x["p_" + k].corr(x[c]) for y, c in YARD.items()} for k in proj}).T
    print(f"\n1. {label}: {len(x):,} player-seasons; projection x measured next season")
    print(t.round(3).to_string())

# ---- 2 and 3. team and wins proxy --------------------------------------------------------
abbr = {}
for r in teams.itertuples():
    abbr[r.team_abbr] = r.team_id
    for a in str(r.aliases).split("|"):
        if a and a != "nan":
            abbr[a] = r.team_id
rows = []
for s in SEASONS:
    d = pd.read_parquet(CACHE_DIR / "savant" / "pitches" / f"season={s}.parquet",
                        columns=["type", "events", "des", "home_team", "away_team",
                                 "inning_topbot", "delta_run_exp"])
    d = d[(d["type"] == "X") & d["events"].isin(OUTS | NOT)
          & ~d["des"].str.contains("bunt", case=False, na=False)]
    kind = np.where(d["events"].isin(OUTS), "out", d["events"])
    home = (d["inning_topbot"] == "Top").to_numpy()
    rows.append(pd.DataFrame({
        "season": s, "park": d["home_team"].map(abbr).to_numpy(),
        "team_id": pd.Series(np.where(home, d["home_team"], d["away_team"])).map(abbr).to_numpy(),
        "home": home, "rv": d.groupby(kind)["delta_run_exp"].transform("mean").to_numpy()}))
bip = pd.concat(rows)
lgr = bip.groupby("season")["rv"].mean()
road = bip[~bip["home"]].groupby(["season", "team_id"])["rv"].agg(["sum", "count"])
road = road["count"] * road.index.get_level_values(0).map(lgr) - road["sum"]
hh = bip.groupby(["season", "park", "home"])["rv"].agg(["mean", "count"]).unstack("home")
hv = hh[("count", True)] * (hh[("mean", False)] - hh[("mean", True)])
hv.index = hv.index.set_names(["season", "team_id"])
actual = (road + hv).rename("actual").reset_index()

P = pts[pts["season"].isin(SEASONS)].merge(S, how="left").merge(D, how="left")
P = P[~P["is_catcher"].fillna(False).astype(bool)].fillna({"fld_rate": 0, "drs_rate": 0})
P = P.merge(play_fielding_rates(reg_pa=1000.0, plays=plays)[["season", "mlbam_id", "of_share"]],
            how="left").fillna({"of_share": 0.0})
for name, t in PROJ_PLAY.items():
    P = P.merge(t.rename(columns={"runs_per_pa": name}), how="left").fillna({name: 0.0})
P["prod"] = 0.5 * (P["fld_rate"] + P["drs_rate"])
TP = {"production": P["prod"]}
for name in PROJ_PLAY:
    TP[f"OF from {name}"] = (1 - P["of_share"]) * P["prod"] + P["of_share"] * P[name]
    TP[f"thirds, {name}"] = (P["fld_rate"] + P["drs_rate"] + P[name]) / 3
for k, v in TP.items():
    P[k] = v * P["pa_team"]
T = P.groupby(["season", "team_id"], as_index=False)[list(TP)].sum().merge(actual)
bt = load_results(models=["ml_il_sim_depth"])
bt["err"] = 162 * (bt["pred_win_pct"] - bt["actual_win_pct"])
T = T.merge(bt[["season", "team_id", "err"]], on=["season", "team_id"])
for c in [*TP, "actual", "err"]:
    T[c] = T[c] - T.groupby("season")[c].transform("mean")


def rmse(e):
    return float(np.sqrt(np.mean(e ** 2)))


out = []
for k in TP:
    e = T["err"] + 0.098 * (T[k] - T["production"])
    better = sum(rmse(e[T["season"] == s]) < rmse(T.loc[T["season"] == s, "err"])
                 for s in SEASONS)
    out.append({"team projection": k, "r actual": f"{T[k].corr(T['actual']):.3f}",
                "wins RMSE proxy": f"{rmse(e):.3f} ({better}/9)"})
print("\n2-3. team-seasons", len(T))
print(pd.DataFrame(out).set_index("team projection").to_string())
