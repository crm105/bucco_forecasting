"""Team pitching error of pitcher rate variants, with actual innings (team pitching compression).

For each variant cached by scripts/eval_pitcher_inputs.py (data/cache/derived/
arsenal_experiment/<variant>_rate.parquet), projected team pitching runs are each pitcher's
projected runs per 9 times the innings he threw for the team (unprojected pitchers count 0), and
the error is against actual park-neutral FIP-based runs above average, both centered by season,
in wins (RUNS_PER_WIN). Reported: team RMSE overall, for 2012-2019 and 2021-2026, the slope of
actual on projected (1 is uncompressed), and the per-pitcher teammates' coefficient (actual rate
on own and teammates' projected rate, 20+ IP; scripts/decompose_pitching_compression.py).
2012-2026 without 2020.

    uv run python scripts/eval_staff_team.py [--variants frontier org_error staff org_staff]
"""

from __future__ import annotations

import argparse

import duckdb
import numpy as np
import pandas as pd
from decompose_pitching_compression import clustered_wls

from bucco.config import CACHE_DIR, DUCKDB_PATH
from bucco.evaluate import metrics

D = CACHE_DIR / "derived" / "arsenal_experiment"
RUNS_PER_WIN = 10.0
KEY = ["season", "team_id"]


def centered(s: pd.Series, season: pd.Series) -> pd.Series:
    return s - s.groupby(season).transform("mean")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=["frontier", "org_error", "staff",
                                                      "org_staff", "org_staff_ip"])
    args = ap.parse_args()
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        act = con.sql("select season, team_id, mlbam_id, playing_time as ip, runs "
                      "from marts.player_team_seasons where part = 'pitching' "
                      "and playing_time > 0 and season between 2012 and 2026").df()
    act = act[~act["season"].isin(metrics.SHORTENED_SEASONS)]
    rows = []
    for name in args.variants:
        r = pd.read_parquet(D / f"{name}_rate.parquet").drop_duplicates(["season", "mlbam_id"])
        x = act.merge(r, on=["season", "mlbam_id"], how="left")
        x["proj"] = x["ip"] * x["ml_runs9"].fillna(0.0) / 9
        t = x.groupby(KEY)[["proj", "runs"]].sum().reset_index()
        p = centered(t["proj"], t["season"]) / RUNS_PER_WIN
        a = centered(t["runs"], t["season"]) / RUNS_PER_WIN
        e = a - p
        early = t["season"] <= 2019
        # per pitcher: teammates' coefficient
        y = x[x["ml_runs9"].notna()].copy()
        s = y.groupby(KEY).agg(sp=("proj", "sum"), si=("ip", "sum"))
        y = y.join(s, on=KEY)
        y["rate"] = y["ml_runs9"] / 9
        y["mates"] = (y["sp"] - y["proj"]) / (y["si"] - y["ip"])
        y["act"] = y["runs"] / y["ip"]
        y = y[y["ip"] >= 20]
        for c in ("rate", "mates", "act"):
            y[c] = centered(y[c], y["season"])
        cl = y["season"].astype(str) + "-" + y["team_id"].astype(str)
        b, se = clustered_wls(y, ["rate", "mates"], "act", "ip", cl)
        rows.append({"variant": name,
                     "team RMSE (wins)": float(np.sqrt((e ** 2).mean())),
                     "2012-19": float(np.sqrt((e[early] ** 2).mean())),
                     "2021-26": float(np.sqrt((e[~early] ** 2).mean())),
                     "slope actual on projected": float((p * a).sum() / (p * p).sum()),
                     "projected sd (wins)": float(p.std()),
                     "pitcher own coef": b[1], "teammates coef": b[2], "teammates se": se[2]})
    print(pd.DataFrame(rows).set_index("variant").to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
