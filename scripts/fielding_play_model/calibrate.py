"""Outfield play measure in the team projection: correlation and calibration (fielding_play_model.md).

    uv run python scripts/fielding_play_model/calibrate.py

Team projection = sum over non-catchers of PA with the team x rate, where rate is production
(half Statcast, half DRS) or, for the candidate, (1 - s) x production + s x play_rate with s
the player's preseason outfield share of chances (player_inputs.play_fielding_rates). Scored on
team runs saved on balls in play, 2017-2026 without 2020, in run values (season mean Statcast
delta_run_exp by outcome): road games and home vs visitors. Slope: outcome regressed on the
team projection (1 = calibrated in runs; below 1 the projection is too spread, above too
shrunk). Rows: the play measure's ballast in PA.
"""
import duckdb
import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR, DUCKDB_PATH
from bucco.models.player_inputs import (
    drs_fielding_rates,
    play_fielding_rates,
    statcast_fielding_rates,
)

SEASONS = [s for s in range(2017, 2027) if s != 2020]
OUTS = {"field_out", "force_out", "grounded_into_double_play", "double_play", "sac_fly",
        "fielders_choice_out", "fielders_choice", "sac_fly_double_play", "triple_play"}
NOT = {"single", "double", "triple", "field_error"}

with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
    pts = con.sql("select season, mlbam_id, team_id, playing_time as pa_team "
                  "from marts.player_team_seasons where part = 'batting'").df()
    teams = con.sql("select team_id, team_abbr, aliases from seeds.teams").df()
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
lg = bip.groupby("season")["rv"].mean()
road = bip[~bip["home"]].groupby(["season", "team_id"])["rv"].agg(["sum", "count"])
road["road"] = road["count"] * road.index.get_level_values(0).map(lg) - road["sum"]
h = bip.groupby(["season", "park", "home"])["rv"].agg(["mean", "count"]).unstack("home")
hv = pd.DataFrame({"home_vs_visitors": h[("count", True)] * (h[("mean", False)]
                                                             - h[("mean", True)])})
hv.index = hv.index.set_names(["season", "team_id"])
outcome = road[["road"]].join(hv).reset_index()

S, D = statcast_fielding_rates(), drs_fielding_rates()
plays = pd.read_parquet(CACHE_DIR / "derived" / "fielding_plays_v2.parquet",
                        columns=["season", "mlbam_id", "pos", "made", "out", "q_park",
                                 "pout_park", "opp"])
base = pts[pts["season"].isin(SEASONS)].merge(S, how="left").merge(D, how="left")
base = base[~base["is_catcher"].fillna(False).astype(bool)].fillna({"fld_rate": 0, "drs_rate": 0})
base["prod"] = 0.5 * base["fld_rate"] + 0.5 * base["drs_rate"]


def score(rate_col, P):
    P = P.assign(x=P[rate_col] * P["pa_team"])
    T = P.groupby(["season", "team_id"], as_index=False)["x"].sum().merge(outcome)
    out = {}
    for y in ("road", "home_vs_visitors"):
        x = T["x"] - T.groupby("season")["x"].transform("mean")
        z = T[y] - T.groupby("season")[y].transform("mean")
        per = pd.DataFrame({"x": x, "z": z, "s": T["season"]}).groupby("s").apply(
            lambda q: q["x"].corr(q["z"]), include_groups=False)
        out[y] = (np.corrcoef(x, z)[0, 1], np.polyfit(x, z, 1)[0], per)
    return out


report = []
prod = score("prod", base)
report.append({"projection": "production", **{f"{y} r": f"{v[0]:.3f}" for y, v in prod.items()},
               **{f"{y} slope": f"{v[1]:.2f}" for y, v in prod.items()}})
for k in (500, 1000, 2000, 4000):
    pr = play_fielding_rates(reg_pa=k, plays=plays)
    P = base.merge(pr, how="left").fillna({"play_rate": 0.0, "of_share": 0.0})
    P["play_of"] = (1 - P["of_share"]) * P["prod"] + P["of_share"] * P["play_rate"]
    P["half_of"] = (1 - P["of_share"]) * P["prod"] \
        + P["of_share"] * 0.5 * (P["prod"] + P["play_rate"])
    for col, label in (("play_of", "outfield from play"), ("half_of", "outfield half play")):
        r = score(col, P)
        report.append({"projection": f"{label}, ballast {k}",
                       **{f"{y} r": f"{v[0]:.3f} ({(v[2] > prod[y][2]).sum()}/9)"
                          for y, v in r.items()},
                       **{f"{y} slope": f"{v[1]:.2f}" for y, v in r.items()}})
print(pd.DataFrame(report).set_index("projection").to_string())
