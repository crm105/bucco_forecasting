"""Which recent-form window of pitch-value grades predicts best, and does it differ for starters
and relievers? A scan ahead of a pitcher-model fit (docs/R&D/stuff_models.md; first pass:
eval_recent_grades.py).

Per pitcher-season, from each graded pitch (pitch_value v2, out of fold), the stuff and whole
grades (runs saved per 100 pitches, shrunk to 0 by SHRINK pitches) over:
* the last N pitches (LAST_N);
* a recency-weighted mean with half-life H pitches (HALF_LIVES);
* the last share F of his pitches (SHARES), a window that scales with his workload.
The added information is the window minus the full season (0 when the window is the season).

Role: starter if at least half his games were starts, else reliever (the window season).
Targets next season: the frontier's rate error (runs per 9, innings-weighted, 30+ IP), the stuff
grade (500+ pitches) and the strikeout rate (120+ batters). Each cell: R² gained over the
full-season grade, and t (robust), from eval_recent_grades.wls.

    uv run python scripts/scan_recent_windows.py
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
from eval_recent_grades import EXP, MIN_NEXT, nxt, wls

from bucco.config import DUCKDB_PATH
from bucco.models.ml import pitch_value_v2 as v2

SHRINK = 300.0
LAST_N = (150, 250, 500, 750, 1000, 1500)
HALF_LIVES = (100, 250, 500, 1000)
SHARES = (0.25, 0.33, 0.5)
PARTS = ("stuff", "pitching")


def windows() -> tuple[pd.DataFrame, list[str]]:
    rows, names = [], []
    for f in sorted(v2.PITCHES_OUT.glob("season=*.parquet")):
        p = pd.read_parquet(f).sort_values(["mlbam_id", "game_date", "game_pk",
                                            "at_bat_number", "pitch_number"])
        g = p.groupby("mlbam_id")
        k = g.cumcount(ascending=False)                  # pitches after this one
        n = g["stuff"].transform("size")
        masks = {f"last{m}": k < m for m in LAST_N}
        masks |= {f"share{int(s * 100)}": k < np.ceil(s * n) for s in SHARES}
        weights = {f"hl{h}": 0.5 ** (k / h) for h in HALF_LIVES}
        out = {"n": g.size()}
        for part in PARTS:
            out[f"{part}_full"] = g[part].sum() * 100 / (g.size() + SHRINK)
            for name, m in masks.items():
                gm = p[m].groupby("mlbam_id")[part]
                out[f"{part}_{name}"] = gm.sum() * 100 / (gm.size() + SHRINK)
            for name, w in weights.items():
                num = (p[part] * w).groupby(p["mlbam_id"]).sum() * 100
                # shrink by the same share of the weight that SHRINK is of the count
                den = w.groupby(p["mlbam_id"]).sum()
                out[f"{part}_{name}"] = num / (den + SHRINK * den / g.size())
        names = [*masks, *weights]
        rows.append(pd.DataFrame(out).assign(season=int(p["season"].iloc[0])).reset_index())
    return pd.concat(rows, ignore_index=True), names


def gain(x: pd.DataFrame, target: str, w: str, part: str, win: str) -> tuple[float, float]:
    base, _, _ = wls(x[target].to_numpy(), x[[f"{part}_full"]], x[w].to_numpy())
    z = x.assign(diff=(x[f"{part}_{win}"] - x[f"{part}_full"]).fillna(0.0))
    r2, _, t = wls(z[target].to_numpy(), z[[f"{part}_full", "diff"]], z[w].to_numpy())
    return r2 - base, t[2]


def table(x: pd.DataFrame, target: str, w: str, part: str, names: list[str]) -> pd.DataFrame:
    cols = {}
    for role in ("all", "starter", "reliever"):
        s = x if role == "all" else x[x["role_g"] == role]
        s = s.dropna(subset=[target, w])
        cols[f"{role} ({len(s)})"] = [
            "{:+.4f} ({:+.1f})".format(*gain(s, target, w, part, win)) for win in names]
    return pd.DataFrame(cols, index=names)


def main() -> None:
    win, names = windows()
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        ps = con.sql("select season, mlbam_id, bf, games, gs, k_rate "
                     "from marts.player_pitching_seasons").df()
    ps = ps.groupby(["season", "mlbam_id"], as_index=False).agg(
        bf=("bf", "sum"), games=("games", "sum"), gs=("gs", "sum"), k_rate=("k_rate", "mean"))
    role = ps.assign(role_g=np.where(ps["gs"] >= 0.5 * ps["games"], "starter", "reliever"))
    win = win.merge(role[["season", "mlbam_id", "role_g"]], on=["season", "mlbam_id"])
    grades = v2.load_grades()[["season", "mlbam_id", "pv_n", "pv_stuff_rv100"]]
    rate = pd.read_parquet(EXP / "frontier_rate.parquet").merge(
        pd.read_parquet(EXP / "frontier_rate_rows.parquet")[["season", "mlbam_id", "y", "vol"]],
        on=["season", "mlbam_id"])
    rate = rate[(rate["vol"] >= 30) & rate["y"].notna()].copy()
    for c in ("y", "ml_runs9"):
        rate[c] = rate[c] - (rate[c] * rate["vol"]).groupby(rate["season"]).transform("sum") \
            / rate["vol"].groupby(rate["season"]).transform("sum")
    rate["err"] = rate["y"] - rate["ml_runs9"]
    x = win.assign(season=win["season"].map(nxt)) \
        .merge(grades.rename(columns={"pv_stuff_rv100": "next_stuff", "pv_n": "next_n"}),
               on=["season", "mlbam_id"], how="left") \
        .merge(ps[["season", "mlbam_id", "bf", "k_rate"]], on=["season", "mlbam_id"],
               how="left") \
        .merge(rate[["season", "mlbam_id", "err", "vol"]], on=["season", "mlbam_id"],
               how="left")
    x = x[x["n"] >= 300]
    pd.set_option("display.width", 200)
    print("R² gained over the full-season grade (t), window minus full; role in the window "
          "season\n")
    for part in PARTS:
        print(f"Frontier rate error next season, {part} grade")
        print(table(x, "err", "vol", part, names).to_string(), "\n")
    print("Next season's stuff grade, stuff grade")
    print(table(x[x["next_n"] >= MIN_NEXT], "next_stuff", "next_n", "stuff", names).to_string(),
          "\n")
    print("Next season's strikeout rate, stuff grade")
    print(table(x[x["bf"] >= 120], "k_rate", "bf", "stuff", names).to_string())


if __name__ == "__main__":
    main()
