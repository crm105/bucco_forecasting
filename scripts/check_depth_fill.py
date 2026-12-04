"""Can we predict what a team's fill-in innings produce? (todo: innings to non-pitchers)

ml_il_sim's staff optimizer gives each team a replacement-level placeholder (mlbam_id -1, about
243 innings at 0 WAR) for innings no rostered pitcher covers. The pitchers who actually throw
the team's innings without a projected share ("fill-in": call-ups, waiver claims, depth) produce
about +0.9 WAR a team-season, persisting by organization. Before valuing the placeholder by
organization, check whether anything known before the season predicts that fill-in WAR:

1. depth projections: the projected WAR per inning (ml_il_sim's rates, which cover the
   organization's minor-league depth) of the organization's depth pitchers (marts.
   organization_depth) and of its rostered pitchers given no innings: the best ten, and all;
2. track record: the organization's fill-in WAR per inning over the three previous seasons.

Forecast of fill-in WAR = predictor x the placeholder's innings (each predictor centered by
season, scaled by b fitted on half the team-seasons, scored on the other half, 200 splits),
against the placeholder's 0 (also centered). 2012-2026 without 2020.

    uv run python scripts/check_depth_fill.py
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR, DUCKDB_PATH
from bucco.evaluate import metrics

D = CACHE_DIR / "derived" / "team_pitching_diagnosis"
SPLITS = 200


def centered(s: pd.Series) -> pd.Series:
    return s - s.groupby(level="season").transform("mean")


def main() -> None:
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        act = con.sql("select season, team_id, mlbam_id, playing_time as ip, war "
                      "from marts.player_team_seasons where part = 'pitching' "
                      "and playing_time > 0").df()
        depth = con.sql("select season, team_id, mlbam_id from marts.organization_depth "
                        "where player_type = 'pitcher'").df()
    alloc = pd.read_parquet(D / "ml_il_sim_pitching_team.parquet")
    rates = pd.read_parquet(D / "ml_il_sim_pitching.parquet").drop_duplicates(
        ["season", "mlbam_id"])
    keep = lambda f: f[(f["season"] >= 2012) & ~f["season"].isin(metrics.SHORTENED_SEASONS)]
    alloc, act = keep(alloc), keep(act)
    key = ["season", "team_id"]
    placeholder = alloc[alloc["mlbam_id"] == -1].groupby(key)["pt"].sum().rename("ph_ip")
    given = alloc[(alloc["mlbam_id"] != -1) & (alloc["pt"] > 0)][key + ["mlbam_id"]]
    x = act.merge(given.assign(g=1), on=key + ["mlbam_id"], how="left")
    fill = x[x["g"].isna()].groupby(key)[["ip", "war"]].sum().rename(
        columns={"ip": "fill_ip", "war": "fill_war"})
    t = pd.concat([placeholder, fill], axis=1).fillna(0.0)
    t = t[t["ph_ip"] > 0]

    # 1. depth projections: organization depth plus rostered pitchers given no innings
    rostered0 = alloc[(alloc["mlbam_id"] != -1) & (alloc["pt"] <= 0)][key + ["mlbam_id"]]
    pool = pd.concat([depth, rostered0]).drop_duplicates().merge(
        rates, on=["season", "mlbam_id"])
    best = pool.groupby(key)["rate"].apply(lambda r: r.nlargest(10).mean()).rename("best10")
    mean = pool.groupby(key)["rate"].mean().rename("all_depth")
    t = t.join(best).join(mean)
    # 2. track record: fill-in WAR per inning over the three previous seasons
    rec = t[["fill_war", "fill_ip"]].reset_index()
    out = []
    for s in sorted(rec["season"].unique()):
        prev = rec[rec["season"].between(s - 3, s - 1)].groupby("team_id")[
            ["fill_war", "fill_ip"]].sum()
        out.append(pd.DataFrame({"season": s, "team_id": prev.index,
                                 "track": (prev["fill_war"] / prev["fill_ip"]).to_numpy()}))
    t = t.join(pd.concat(out).set_index(key))

    y = centered(t["fill_war"])
    print(f"team-seasons: {len(t)}; fill-in WAR per team-season: mean {t['fill_war'].mean():+.2f}, "
          f"sd across teams (season-centered) {y.std():.2f}; placeholder innings "
          f"{t['ph_ip'].mean():.0f}, fill-in innings thrown {t['fill_ip'].mean():.0f}")
    rng = np.random.default_rng(0)
    rows = {}
    sets = {"depth projections, best 10": ["best10"], "depth projections, all": ["all_depth"],
            "track record (prior 3 seasons)": ["track"],
            "best 10 + track record": ["best10", "track"]}
    for name, cols in sets.items():
        s = t.dropna(subset=cols)
        a = np.column_stack([centered(s[c]) * s["ph_ip"] for c in cols])
        a = a - a.mean(axis=0)
        yy = centered(s["fill_war"]).to_numpy()
        base, after = [], []
        for _ in range(SPLITS):
            half = rng.random(len(s)) < 0.5
            b = np.linalg.lstsq(a[half], yy[half], rcond=None)[0]
            base.append(np.sqrt(np.mean(yy[~half] ** 2)))
            after.append(np.sqrt(np.mean((yy[~half] - a[~half] @ b) ** 2)))
        rows[name] = {"team-seasons": len(s),
                      "corr": float(np.corrcoef(a[:, 0], yy)[0, 1]),
                      "fill-in WAR error, placeholder": float(np.mean(base)),
                      "with predictor": float(np.mean(after)),
                      "change": float(np.mean(after) - np.mean(base))}
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:+.3f}"))


if __name__ == "__main__":
    main()
