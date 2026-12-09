"""Why a better team fielding projection does not lower wins error (fielding_play_model.md).

    uv run python scripts/fielding_play_model/why_wins.py

Team-seasons 2017-2026 without 2020. Wins error = 162 x (predicted - actual win pct) from the
saved backtests of the frontier (ml_il_sim_depth) and the candidate (ml_il_sim_depth_play).
Team fielding, runs saved on balls in play in run values, park-neutral: road games plus home vs
visitors (each about half the season). Projections as calibrate.py (PA with the team x rate).
1. ceiling: wins error against fielding surprise (actual - projected), and the RMSE left after
   taking out the surprise at the fitted slope and at 0.1 wins a run
2. pass-through: candidate's forecast change (wins) per run of projected fielding change
3. direction: does the forecast change point against the frontier's error?
4. over-credit: frontier's wins error against projected fielding
5. double counting: frontier's wins error against last season's actual team fielding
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
road = road["count"] * road.index.get_level_values(0).map(lg) - road["sum"]
h = bip.groupby(["season", "park", "home"])["rv"].agg(["mean", "count"]).unstack("home")
hv = h[("count", True)] * (h[("mean", False)] - h[("mean", True)])
hv.index = hv.index.set_names(["season", "team_id"])
actual = (road + hv).rename("fld_actual").reset_index()
actual["fld_lag"] = actual.merge(actual.assign(season=actual["season"] + 1),
                                 on=["season", "team_id"], how="left")["fld_actual_y"]

S, D = statcast_fielding_rates(), drs_fielding_rates()
P = pts[pts["season"].isin(SEASONS)].merge(S, how="left").merge(D, how="left")
P = P[~P["is_catcher"].fillna(False).astype(bool)].fillna({"fld_rate": 0, "drs_rate": 0})
P["prod"] = 0.5 * P["fld_rate"] + 0.5 * P["drs_rate"]
P = P.merge(play_fielding_rates(reg_pa=1000.0), how="left").fillna(
    {"play_rate": 0.0, "of_share": 0.0})
P["play"] = (1 - P["of_share"]) * P["prod"] + P["of_share"] * P["play_rate"]
for c in ("prod", "play"):
    P[c] = P[c] * P["pa_team"]
T = P.groupby(["season", "team_id"], as_index=False)[["prod", "play"]].sum().merge(actual)

bt = load_results(models=["ml_il_sim_depth", "ml_il_sim_depth_play"])
bt["err"] = 162 * (bt["pred_win_pct"] - bt["actual_win_pct"])
bt["pred"] = 162 * bt["pred_win_pct"]
w = bt.pivot_table(index=["season", "team_id"], columns="model", values=["err", "pred"])
w.columns = [f"{a}_{'play' if b.endswith('play') else 'front'}" for a, b in w.columns]
T = T.merge(w.reset_index(), on=["season", "team_id"])
T = T[T["season"] >= 2017]
for c in ("prod", "play", "fld_actual", "fld_lag", "err_front", "err_play"):
    T[c] = T[c] - T.groupby("season")[c].transform("mean")
T["surprise"] = T["fld_actual"] - T["prod"]


def ols(y, *xs):
    X = np.column_stack([np.ones(len(y)), *xs])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    cov = np.linalg.inv(X.T @ X) * (r @ r) / (len(y) - X.shape[1])
    return b[1:], np.sqrt(np.diag(cov))[1:]


rmse = lambda e: np.sqrt(np.mean(e ** 2))
n = len(T)
print(f"team-seasons {n}; sd (runs): actual fielding {T['fld_actual'].std():.1f}, "
      f"projected {T['prod'].std():.1f} (play {T['play'].std():.1f}), "
      f"surprise {T['surprise'].std():.1f}; wins error sd {T['err_front'].std():.2f}")
print("\ncorrelation of actual team fielding with projection: production "
      f"{T['fld_actual'].corr(T['prod']):.3f}, play {T['fld_actual'].corr(T['play']):.3f}")

b, se = ols(T["err_front"].to_numpy(), T["surprise"].to_numpy())
print(f"\n1. ceiling: wins error on fielding surprise: slope {b[0]:.3f} ({se[0]:.3f}) wins per "
      f"run, corr {T['err_front'].corr(T['surprise']):.3f}")
print(f"   frontier RMSE {rmse(T['err_front']):.3f}; knowing fielding exactly: at fitted slope "
      f"{rmse(T['err_front'] - b[0] * T['surprise']):.3f}, at -0.1 wins a run "
      f"{rmse(T['err_front'] + 0.1 * T['surprise']):.3f}")

dp = T["pred_play"] - T["pred_front"]
dx = T["play"] - T["prod"]
b, se = ols(dp.to_numpy(), dx.to_numpy())
print(f"\n2. pass-through: forecast change {b[0]:.3f} ({se[0]:.3f}) wins per run of projected "
      f"fielding change; sd forecast change {dp.std():.2f} wins, sd fielding change "
      f"{dx.std():.2f} runs, corr {dp.corr(dx):.3f}")
print(f"   does the fielding change predict the actual-minus-production fielding? corr "
      f"{dx.corr(T['surprise']):.3f}")

print(f"\n3. direction: corr(forecast change, -frontier error) {dp.corr(-T['err_front']):.3f}; "
      f"corr(fielding change, -frontier error) {dx.corr(-T['err_front']):.3f}")
b, se = ols(T["err_front"].to_numpy(), dx.to_numpy())
print(f"   frontier error on fielding change: {b[0]:.3f} ({se[0]:.3f}) wins per run "
      "(about -0.1 if the change were worth its face value)")

b, se = ols(T["err_front"].to_numpy(), T["prod"].to_numpy())
print(f"\n4. over-credit: frontier error on projected fielding {b[0]:.3f} ({se[0]:.3f}) wins "
      "per run (positive: fielding already over-weighted)")

L = T.dropna(subset=["fld_lag"])
b, se = ols(L["err_front"].to_numpy(), L["fld_lag"].to_numpy(), L["prod"].to_numpy())
print(f"\n5. double counting: frontier error on last season's actual fielding {b[0]:.3f} "
      f"({se[0]:.3f}), holding projected fielding ({b[1]:.3f} ({se[1]:.3f})); n {len(L)}")
b, se = ols(L["fld_actual"].to_numpy(), L["fld_lag"].to_numpy(), L["prod"].to_numpy())
print(f"   actual fielding on last season's {b[0]:.3f} ({se[0]:.3f}) and projection "
      f"{b[1]:.3f} ({se[1]:.3f}): team-level persistence the player projection misses")

print(f"\n6. joint: corr(fielding change, projected fielding) {dx.corr(T['prod']):.3f}")
b, se = ols(T["err_front"].to_numpy(), T["prod"].to_numpy(), dx.to_numpy())
print(f"   frontier error on projected fielding {b[0]:.3f} ({se[0]:.3f}) and fielding change "
      f"{b[1]:.3f} ({se[1]:.3f})")
b, se = ols(T["err_front"].to_numpy(), T["prod"].to_numpy(), T["play"].to_numpy())
print(f"   frontier error on production {b[0]:.3f} ({se[0]:.3f}) and play {b[1]:.3f} "
      f"({se[1]:.3f}) projections together")
b, se = ols(T["fld_actual"].to_numpy(), T["prod"].to_numpy(), T["play"].to_numpy())
print(f"   actual fielding on production {b[0]:.3f} ({se[0]:.3f}) and play {b[1]:.3f} "
      f"({se[1]:.3f})")
for k in (1.0, 2.0, 3.0):
    print(f"   frontier with projected fielding x{k + 1:.0f} (extra {k:.0f} x 0.1 wins a run): "
          f"RMSE {rmse(T['err_front'] + 0.1 * k * T['prod']):.3f}; candidate "
          f"{rmse(T['err_play'] + 0.1 * k * T['play']):.3f}")
