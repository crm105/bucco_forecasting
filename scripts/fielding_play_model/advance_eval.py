"""Does crediting runs beyond the out (advance.py) recover production's wins information?

    uv run python scripts/fielding_play_model/advance_eval.py

Team-seasons 2017-2026 without 2020. Actual team fielding, park-neutral (road plus home vs
visitors), two ways: in season mean run value by outcome (outs only, as why_wins.py) and in
each ball's actual Statcast delta_run_exp (also extra bases, runners thrown out, double plays).
Team projections, PA with the team x rate, non-catchers, 3:2:1 with 1,000 PA of zero:
  production   half Statcast, half DRS
  outs (OF)    outfield share from the outs credit (the ml_il_sim_depth_play candidate)
  outs+adv OF  outfield share from the outs credit plus runs beyond the out
  outs+adv     every position from it
  adv on top   production plus runs beyond the out (double counts what production has)
Wins proxy: frontier error + 0.098 x (projection - production), the forecast's measured
pass-through (why_wins.py); checked against the outs (OF) candidate's real backtest.
"""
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

SEASONS = [s for s in range(2016, 2027) if s != 2020]
OUTS = {"field_out", "force_out", "grounded_into_double_play", "double_play", "sac_fly",
        "fielders_choice_out", "fielders_choice", "sac_fly_double_play", "triple_play"}
NOT = {"single", "double", "triple", "field_error"}
PASS = 0.098
REG = 1000.0

with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
    pts = con.sql("select season, mlbam_id, team_id, playing_time as pa_team "
                  "from marts.player_team_seasons where part = 'batting'").df()
    pa = con.sql("select season, mlbam_id, pa from marts.player_batting_seasons "
                 "where not is_pitcher and pa > 0").df()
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
          & ~d["des"].str.contains("bunt", case=False, na=False)].dropna(
        subset=["delta_run_exp"])
    kind = np.where(d["events"].isin(OUTS), "out", d["events"])
    home = (d["inning_topbot"] == "Top").to_numpy()
    rows.append(pd.DataFrame({
        "season": s, "park": d["home_team"].map(abbr).to_numpy(),
        "team_id": pd.Series(np.where(home, d["home_team"], d["away_team"])).map(abbr).to_numpy(),
        "home": home, "rv": d.groupby(kind)["delta_run_exp"].transform("mean").to_numpy(),
        "dre": d["delta_run_exp"].to_numpy()}))
bip = pd.concat(rows)


def team_fielding(col):
    lg = bip.groupby("season")[col].mean()
    road = bip[~bip["home"]].groupby(["season", "team_id"])[col].agg(["sum", "count"])
    road = road["count"] * road.index.get_level_values(0).map(lg) - road["sum"]
    h = bip.groupby(["season", "park", "home"])[col].agg(["mean", "count"]).unstack("home")
    hv = h[("count", True)] * (h[("mean", False)] - h[("mean", True)])
    hv.index = hv.index.set_names(["season", "team_id"])
    return road + hv


actual = pd.DataFrame({"fld_outs": team_fielding("rv"), "fld_all": team_fielding("dre")}) \
    .reset_index()

adv = pd.read_parquet(CACHE_DIR / "derived" / "fielding_advance.parquet")
a = adv.groupby(["season", "mlbam_id"], as_index=False)["adv_runs"].sum().merge(pa)
parts = [a.assign(season=a["season"] + k, r=w * a["adv_runs"], p=w * a["pa"])
         for k, w in enumerate((3, 2, 1), 1)]
a3 = pd.concat(parts).groupby(["season", "mlbam_id"], as_index=False)[["r", "p"]].sum()
a3["adv_rate"] = a3["r"] / (a3["p"] + REG)

# player level: reliability and size of runs beyond the out
yr = a.assign(rate=a["adv_runs"] / a["pa"])
yy = yr.merge(yr.assign(season=yr["season"] - 1), on=["season", "mlbam_id"])
yy = yy[(yy["pa_x"] > 300) & (yy["pa_y"] > 300)]
print(f"runs beyond the out, player-season sd {a.loc[a['pa'] > 300, 'adv_runs'].std():.2f} runs; "
      f"year-to-year (300+ PA both) {yy['rate_x'].corr(yy['rate_y']):.3f}")
by_pos = adv.groupby(["season", "mlbam_id", "pos"])["adv_runs"].sum().groupby("pos").agg(
    ["mean", "std"])
print("by position (player-season-position sums):\n" + by_pos.round(2).to_string())

S, D = statcast_fielding_rates(), drs_fielding_rates()
P = pts[pts["season"].isin(SEASONS)].merge(S, how="left").merge(D, how="left")
P = P[~P["is_catcher"].fillna(False).astype(bool)].fillna({"fld_rate": 0, "drs_rate": 0})
P["prod"] = 0.5 * P["fld_rate"] + 0.5 * P["drs_rate"]
P = P.merge(play_fielding_rates(reg_pa=REG), how="left") \
    .merge(a3[["season", "mlbam_id", "adv_rate"]], how="left") \
    .fillna({"play_rate": 0.0, "of_share": 0.0, "adv_rate": 0.0})
s = P["of_share"]
PROJ = {
    "production": P["prod"],
    "outs (OF)": (1 - s) * P["prod"] + s * P["play_rate"],
    "outs+adv (OF)": (1 - s) * P["prod"] + s * (P["play_rate"] + P["adv_rate"]),
    "outs+adv (all)": P["play_rate"] + P["adv_rate"],
    "half production, half outs+adv": 0.5 * P["prod"] + 0.5 * (P["play_rate"] + P["adv_rate"]),
    "production + adv": P["prod"] + P["adv_rate"],
    # cross_yardstick.py: in the infield Statcast is the outlier, DRS and play agree
    "IF half DRS half play, OF production": s * P["prod"]
    + (1 - s) * 0.5 * (P["drs_rate"] + P["play_rate"]),
    "IF DRS, OF production": s * P["prod"] + (1 - s) * P["drs_rate"],
    "IF thirds, OF production": s * P["prod"]
    + (1 - s) * (P["fld_rate"] + P["drs_rate"] + P["play_rate"]) / 3,
}
for k, v in PROJ.items():
    P[k] = v * P["pa_team"]
T = P.groupby(["season", "team_id"], as_index=False)[list(PROJ)].sum().merge(actual)

bt = load_results(models=["ml_il_sim_depth", "ml_il_sim_depth_play"])
bt["err"] = 162 * (bt["pred_win_pct"] - bt["actual_win_pct"])
w = bt.pivot_table(index=["season", "team_id"], columns="model", values="err").reset_index()
T = T.merge(w, on=["season", "team_id"])
T = T[T["season"] >= 2017]
for c in [*PROJ, "fld_outs", "fld_all", "ml_il_sim_depth", "ml_il_sim_depth_play"]:
    T[c] = T[c] - T.groupby("season")[c].transform("mean")


def rmse(e):
    return float(np.sqrt(np.mean(e ** 2)))


def ols(y, *xs):
    X = np.column_stack([np.ones(len(y)), *xs])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    cov = np.linalg.inv(X.T @ X) * (r @ r) / (len(y) - X.shape[1])
    return b[1:], np.sqrt(np.diag(cov))[1:]


err = T["ml_il_sim_depth"]
print(f"\nproxy check: outs (OF) candidate real RMSE {rmse(T['ml_il_sim_depth_play']):.3f}, proxy "
      f"{rmse(err + PASS * (T['outs (OF)'] - T['production'])):.3f}; frontier {rmse(err):.3f}")
rep = []
for k in PROJ:
    x = T[k]
    e = err + PASS * (x - T["production"])
    per = pd.DataFrame({"e": e, "f": err, "s": T["season"]}).groupby("s").apply(
        lambda q: rmse(q["e"]) < rmse(q["f"]), include_groups=False)
    (bp, bk), (sp, sk) = ols(err.to_numpy(), T["production"].to_numpy(), x.to_numpy()) \
        if k != "production" else ((np.nan, np.nan), (np.nan, np.nan))
    rep.append({"projection": k, "sd runs": f"{x.std():.1f}",
                "r actual (outs)": f"{x.corr(T['fld_outs']):.3f}",
                "r actual (all runs)": f"{x.corr(T['fld_all']):.3f}",
                "wins RMSE proxy": f"{rmse(e):.3f} ({per.sum()}/9)",
                "wins err on prod | this": f"{bp:.2f} ({sp:.2f}) | {bk:.2f} ({sk:.2f})"})
print(pd.DataFrame(rep).set_index("projection").to_string())
print("\n(wins err on prod | this: frontier error regressed on production and this projection "
      "together, wins per run; negative = under-weighted information)")
