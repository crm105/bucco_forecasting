"""Walk-forward conversions from projected team runs (or WAR) to wins, scored like the backtest.

Each target season is fitted only on earlier seasons (2012 on, no 2020), at least 2 of them
(else 1 win per WAR / the line's fallback); neutral win% then adjusted for the schedule.
"""
import sys

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from bucco.config import DUCKDB_PATH
from bucco.models.schedule import schedule_adjusted

parts = pd.read_parquet(sys.argv[1])
with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
    ts = con.sql("select season, team_id, win_pct, runs_scored, runs_allowed, games_played "
                 "from marts.team_seasons").df()
    mu = con.sql("select season, team_id, opponent_id, games from marts.team_matchups").df()
    saved = con.sql("select season, team_id, pred_win_pct from evaluate.backtest_results "
                    "where model = 'ml_il_sim_depth'").df()

# league runs per game, last full season before the target (for the Pythagorean form)
full = ts[ts["games_played"] >= 150]
lg = full.groupby("season").apply(lambda g: g["runs_scored"].sum() / g["games_played"].sum())
prior_lg = {s: lg[lg.index < s].iloc[-1] for s in parts["season"].unique()}

d = parts.merge(ts, on=["season", "team_id"])
d["pit_all"] = d["pit_base"] + d["pit_lev"] + d["pit_depth"]
d["prevent"] = d["pit_all"] + d["fld_runs"]
d["runs_all"] = d["off_runs"] + d["prevent"]
d["runs_pure"] = d["off_runs"] + d["fld_runs"] + d["pit_base"]
for c in ["war", "off_runs", "fld_runs", "pit_all", "pit_base", "pit_lev", "pit_depth",
          "prevent", "runs_all", "runs_pure"]:
    d[c + "_c"] = d[c] - d.groupby("season")[c].transform("mean")
d["lg_rpg"] = d["season"].map(prior_lg)
GAMES = 162


def linear(cols):
    def fit(train):
        x = np.column_stack([np.ones(len(train))] + [train[c] for c in cols])
        return np.linalg.lstsq(x, train["win_pct"], rcond=None)[0]

    def pred(beta, test):
        x = np.column_stack([np.ones(len(test))] + [test[c] for c in cols])
        return x @ beta
    return fit, pred


def pythag(fixed_x=None):
    """RS = L + a*off, RA = L - b*prevent (runs per game; L last season's league), win% =
    RS^x / (RS^x + RA^x)."""
    def model(theta, t):
        a, b = theta[:2]
        x = fixed_x if fixed_x is not None else theta[2]
        rs = t["lg_rpg"] + a * t["off_runs_c"] / GAMES
        ra = t["lg_rpg"] - b * t["prevent_c"] / GAMES
        return rs ** x / (rs ** x + ra ** x)

    def fit(train):
        start = [1.0, 1.0] + ([] if fixed_x is not None else [1.83])
        lb = [0, 0] + ([] if fixed_x is not None else [0.5])
        return least_squares(lambda th: model(th, train) - train["win_pct"], start,
                             bounds=(lb, np.inf)).x

    def pred(theta, test):
        return model(theta, test).to_numpy()
    return fit, pred


VARIANTS = {
    "WAR line (production)": linear(["war_c"]),
    "Runs, one line (all WAR terms)": linear(["runs_all_c"]),
    "Runs scored + runs prevented": linear(["off_runs_c", "prevent_c"]),
    "Offense, fielding, pitching": linear(["off_runs_c", "fld_runs_c", "pit_all_c"]),
    "Pure runs, one line (no leverage, depth)": linear(["runs_pure_c"]),
    "Pythagorean, exponent fitted": pythag(),
    "Pythagorean, exponent 1.83": pythag(1.83),
}

seasons = sorted(d["season"].unique())
preds = []
coefs = {}
for name, (fit, pred) in VARIANTS.items():
    for s in seasons:
        train = d[d["season"] < s]
        test = d[d["season"] == s]
        if train["season"].nunique() < 2:
            continue
        else:
            beta = fit(train)
            neutral = pred(beta, test)
            coefs.setdefault(name, {})[s] = beta
        neutral = pd.Series(np.asarray(neutral), index=test["team_id"].to_numpy())
        adj = schedule_adjusted(neutral, mu[mu["season"] == s])
        preds.append(pd.DataFrame({"variant": name, "season": s, "team_id": test["team_id"],
                                   "pred": test["team_id"].map(adj).to_numpy(),
                                   "actual": test["win_pct"].to_numpy()}))
p = pd.concat(preds)
p["err"] = (p["pred"] - p["actual"]) * GAMES

# check against the saved production backtest
chk = p[p["variant"] == "WAR line (production)"].merge(saved, on=["season", "team_id"])
print("max |ours - saved production| in wins:",
      round(float(((chk["pred"] - chk["pred_win_pct"]) * GAMES).abs().max()), 4))

base = p[p["variant"] == "WAR line (production)"].set_index(["season", "team_id"])["err"]
rows = []
for name in VARIANTS:
    q = p[(p["variant"] == name) & (p["season"] >= 2014)].set_index(["season", "team_id"])["err"]
    b = base.loc[q.index]
    by = (q ** 2).groupby(level=0).mean() - (b ** 2).groupby(level=0).mean()
    t = by.mean() / (by.std(ddof=1) / np.sqrt(len(by))) if by.std() > 0 else np.nan
    rows.append({"variant": name, "RMSE 2014-26": np.sqrt((q ** 2).mean()),
                 "MAE": q.abs().mean(), "seasons better": f"{int((by < 0).sum())} of {len(by)}",
                 "t": t})
print(pd.DataFrame(rows).round(3).to_string(index=False))

for name in ["Runs scored + runs prevented", "Offense, fielding, pitching",
             "Pythagorean, exponent fitted"]:
    print(name, "coefficients by last fit season (wins per 10 runs, or a, b, x):")
    for s in (2014, 2019, 2026):
        beta = coefs[name][s]
        if name.startswith("Pythag"):
            print("  ", s, np.round(beta, 3))
        else:
            print("  ", s, np.round(beta[1:] * GAMES * 10, 3))
p.to_parquet(sys.argv[2])
