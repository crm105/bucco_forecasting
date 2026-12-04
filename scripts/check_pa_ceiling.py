"""Does the learned PA ceiling undershoot when a team has open playing time?

ml_il_sim caps every rostered hitter at his learned PA (drawn availability x healthy capacity),
and the lineup optimizer gives PA no rostered hitter covers to replacement level (mlbam_id -1,
about 1,000 PA a team in 2027). If teams really hand those PA to their own regulars and bench,
rostered hitters on teams with more open PA should beat their projected PA by more; if the PA go
to call-ups and pickups, the open PA should instead show up as PA by hitters the forecast gave
nothing.

Per team-season (2012-2026 without 2020), from the cached ml_il_sim allocations (mean PA over
the injury draws):

* open: the replacement-level PA;
* rostered surplus: actual PA for the team minus the forecast's PA, summed over hitters the
  forecast gave PA;
* fill-in: actual PA for the team by hitters the forecast gave none.

The slope of each on open (both centered by season) says where open PA go: by accounting the
surplus and fill-in slopes add to 1 minus the slope of the forecast's own error. Per player, the
surplus slope is split by role (forecast PA: regulars 400+, part-time 150-400, bench under 150)
and the learned PA model's own error (actual MLB PA minus ml_pa) is checked against open.
Out-of-sample: b fitted on half the team-seasons, scored on the other half, 200 splits.

    uv run python scripts/check_pa_ceiling.py
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR, DUCKDB_PATH
from bucco.evaluate import metrics
from bucco.models.ml import hitters as mlh

ALLOC = CACHE_DIR / "derived" / "player_projections" / "ml_il_sim.pkl"
SPLITS = 200
ROLES = [("regular (400+)", 400.0, np.inf), ("part-time (150-400)", 150.0, 400.0),
         ("bench (<150)", 0.0, 150.0)]


def centered(s: pd.Series) -> pd.Series:
    return s - s.groupby(level="season").transform("mean")


def slope(x: pd.Series, y: pd.Series) -> float:
    return float((x * y).sum() / (x * x).sum())


def split_half(x: pd.Series, y: pd.Series, seed: int = 0) -> tuple[float, float]:
    """(RMSE of y, RMSE of y - b x) on held-out halves, b fitted on the other half."""
    rng = np.random.default_rng(seed)
    base, fit = [], []
    for _ in range(SPLITS):
        m = rng.random(len(x)) < 0.5
        b = slope(x[m], y[m])
        base.append(np.sqrt(np.mean(y[~m] ** 2)))
        fit.append(np.sqrt(np.mean((y[~m] - b * x[~m]) ** 2)))
    return float(np.mean(base)), float(np.mean(fit))


def main() -> None:
    keep = lambda f: f[(f["season"] >= 2012) & (f["season"] <= 2026)
                       & ~f["season"].isin(metrics.SHORTENED_SEASONS)]
    alloc = keep(pd.read_pickle(ALLOC)["batting_team"])
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        act = keep(con.sql("select season, team_id, mlbam_id, playing_time as pa "
                           "from marts.player_team_seasons where part = 'batting' "
                           "and playing_time > 0").df())
    key = ["season", "team_id"]
    act = act.groupby(key + ["mlbam_id"], as_index=False)["pa"].sum()
    open_pa = alloc[alloc["mlbam_id"] < 0].groupby(key)["pt"].sum().rename("open")
    given = alloc[(alloc["mlbam_id"] >= 0) & (alloc["pt"] > 0)]
    x = given.merge(act, on=key + ["mlbam_id"], how="left").fillna({"pa": 0.0})
    x["surplus"] = x["pa"] - x["pt"]
    y = act.merge(given[key + ["mlbam_id"]].assign(g=1), on=key + ["mlbam_id"], how="left")
    fill = y[y["g"].isna()].groupby(key)["pa"].sum().rename("fill")
    team_pa = act.groupby(key)["pa"].sum().rename("team_pa")
    t = pd.concat([open_pa, x.groupby(key)["surplus"].sum(), fill, team_pa], axis=1).fillna(0.0)
    t = t.reset_index().set_index("season")

    print(f"{len(t)} team-seasons; means: open {t['open'].mean():.0f} PA, fill-in by "
          f"unprojected hitters {t['fill'].mean():.0f}, rostered surplus "
          f"{t['surplus'].mean():.0f}, actual team PA {t['team_pa'].mean():.0f}")
    print(f"corr(open, fill-in) {t['open'].corr(t['fill']):.2f} raw, "
          f"{centered(t['open']).corr(centered(t['fill'])):.2f} within season")
    o = centered(t["open"])
    print("\nWhere a team's extra open PA go (slope on open, centered by season):")
    for col, label in (("fill", "unprojected hitters (call-ups, pickups)"),
                       ("surplus", "rostered hitters beyond their forecast PA"),
                       ("team_pa", "actual team PA (not fixed: games, PA per game)")):
        b = slope(o, centered(t[col]))
        print(f"  {label:<48} {b:+.2f}")
    base, fit = split_half(o.to_numpy(), centered(t["surplus"]).to_numpy())
    print(f"  rostered surplus RMSE, held-out halves: {base:.0f} -> {fit:.0f} with b x open")

    x = x.merge(t.reset_index()[key + ["open"]], on=key)
    x["open_c"] = x["open"] - x.groupby("season")["open"].transform("mean")
    print("\nPer rostered hitter: surplus (actual minus forecast PA) on team open PA "
          "(per 100 open PA)")
    for label, lo_, hi in ROLES:
        r = x[(x["pt"] >= lo_) & (x["pt"] < hi)]
        n_team = r.groupby(key).size().mean()
        b = slope(r["open_c"], r["surplus"] - r.groupby("season")["surplus"].transform("mean"))
        print(f"  {label:<20} n {len(r):>5}  mean surplus {r['surplus'].mean():+6.0f}  "
              f"slope {100 * b:+5.1f} PA each  (x {n_team:.1f} a team = "
              f"{100 * b * n_team:+.0f})")

    preds = mlh.load_predictions(mlh.PREDICTIONS_OWN).dropna(subset=["ml_pa"])
    tot = act.groupby(["season", "mlbam_id"])["pa"].sum().rename("mlb_pa").reset_index()
    p = given[key + ["mlbam_id", "pt"]].merge(preds, on=["season", "mlbam_id"]).merge(
        tot, on=["season", "mlbam_id"], how="left").fillna({"mlb_pa": 0.0})
    p = p.merge(t.reset_index()[key + ["open"]], on=key)
    p["err"] = p["mlb_pa"] - p["ml_pa"]
    p["open_c"] = p["open"] - p.groupby("season")["open"].transform("mean")
    p["err_c"] = p["err"] - p.groupby("season")["err"].transform("mean")
    print("\nLearned PA model (actual MLB PA minus ml_pa) on team open PA, per 100 open PA:")
    for label, lo_, hi in ROLES:
        r = p[(p["ml_pa"] >= lo_) & (p["ml_pa"] < hi)]
        print(f"  {label:<20} n {len(r):>5}  mean error {r['err'].mean():+6.0f}  "
              f"slope {100 * slope(r['open_c'], r['err_c']):+5.1f} PA each")


if __name__ == "__main__":
    main()
