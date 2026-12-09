"""Ceiling check for a player-park fit term in outfield play credit (fielding_play_model.md).

    uv run python scripts/fielding_play_model/park_fit.py

Mechanism: a park that makes outs harder in the outfield (big outfield, odd walls) should
magnify differences in range, so a good outfielder gains more there than his skill alone says.
Data: outfield plays (positions 7-9) from plays_v2 with the teammates'-outs-free credit.
Park difficulty: the park's main effect on outfield chances, mean (q_park - q_nopark) per
chance, computed on the other seasons (leave one season out). Skill: the player's preseason
projected rate (3:2:1, prior seasons only) per chance. Fit, weighted by chances, on
player-season-park cells:
    credit per chance = a x skill + b x skill x difficulty
b > 0 means skill matters more where outs are harder. Reported per season half (2017-2021,
2022-2026) for stability, and the ceiling: the team-season spread (sd, runs) of
b x skill x difficulty x chances at the home park, the most a fit term could move a team.
"""
import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR

RUNS = 0.8
p = pd.read_parquet(CACHE_DIR / "derived" / "fielding_plays_v2.parquet",
                    columns=["season", "mlbam_id", "pos", "team_id", "venue_id", "home", "made",
                             "out", "q_park", "q_nopark", "pout_park", "opp"])
p = p[p["pos"].isin([7, 8, 9])]
p["credit"] = np.where(p["out"] == 1, p["made"] * (1 - p["pout_park"]), -p["q_park"])
p["park_fx"] = p["q_park"] - p["q_nopark"]

# park difficulty, leave one season out (per chance, in outs)
vs = p.groupby(["venue_id", "season"])[["park_fx", "opp"]].sum()
tot = vs.groupby("venue_id").sum()
loo = (tot.reindex(vs.index.get_level_values(0)).to_numpy() - vs.to_numpy())
ok = loo[:, 1] > 2000                     # regular parks: enough chances in the other seasons
diff = pd.Series(np.where(ok, loo[:, 0], np.nan) / np.where(ok, loo[:, 1], 1.0), index=vs.index,
                 name="difficulty").dropna().reset_index()

# preseason skill per chance: 3:2:1 over prior seasons, 300 chances of zero added in
ps = p.groupby(["season", "mlbam_id"], as_index=False)[["credit", "opp"]].sum()
parts = [ps.assign(season=ps["season"] + k, c=w * ps["credit"], o=w * ps["opp"])
         for k, w in enumerate((3, 2, 1), 1)]
sk = pd.concat(parts).groupby(["season", "mlbam_id"], as_index=False)[["c", "o"]].sum()
sk["skill"] = sk["c"] / (sk["o"] + 300.0)

cells = p.groupby(["season", "mlbam_id", "venue_id", "team_id", "home"], as_index=False)[
    ["credit", "opp"]].sum().merge(sk[["season", "mlbam_id", "skill"]]) \
    .merge(diff, on=["venue_id", "season"])
cells = cells[cells["season"].between(2017, 2026) & (cells["season"] != 2020)]
cells["y"] = cells["credit"] / cells["opp"]
# difficulty centered (league average park = 0), negative = harder (fewer outs expected)
cells["d"] = -(cells["difficulty"] - np.average(cells["difficulty"], weights=cells["opp"]))


def fit(c):
    X = np.column_stack([np.ones(len(c)), c["skill"], c["skill"] * c["d"], c["d"]])
    w = c["opp"].to_numpy()
    XtW = X.T * w
    beta = np.linalg.solve(XtW @ X, XtW @ c["y"].to_numpy())
    resid = c["y"].to_numpy() - X @ beta
    # cluster-robust SE by player
    g = c["mlbam_id"].to_numpy()
    bread = np.linalg.inv(XtW @ X)
    meat = np.zeros((4, 4))
    for _, idx in pd.Series(np.arange(len(c))).groupby(g):
        s = (X[idx.to_numpy()].T * (w[idx.to_numpy()] * resid[idx.to_numpy()])).sum(axis=1)
        meat += np.outer(s, s)
    se = np.sqrt(np.diag(bread @ meat @ bread))
    return beta, se


print(f"outfield cells: {len(cells):,}; park difficulty sd "
      f"{cells.groupby('venue_id')['d'].mean().std():.4f} outs per chance")
for label, c in (("all", cells), ("2017-2021", cells[cells["season"] <= 2021]),
                 ("2022-2026", cells[cells["season"] >= 2022])):
    b, se = fit(c)
    print(f"{label:10s} a (skill) {b[1]:.3f} ({se[1]:.3f})   b (skill x difficulty) "
          f"{b[2]:.2f} ({se[2]:.2f})")

b, _ = fit(cells)
home = cells[cells["home"]].copy()
home["fit_runs"] = RUNS * b[2] * home["skill"] * home["d"] * home["opp"]
team = home.groupby(["season", "team_id"])["fit_runs"].sum()
print(f"\nceiling: team-season sd of the fit term at the home park {team.std():.2f} runs "
      f"(max |.| {team.abs().max():.2f}); per player-season sd "
      f"{home.groupby(['season', 'mlbam_id'])['fit_runs'].sum().std():.2f} runs")
