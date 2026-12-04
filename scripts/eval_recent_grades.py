"""Pitch-value grades over part of a season: does recent form predict next season beyond the
full-season grade, and does it explain the frontier's error? (docs/R&D/stuff_models.md,
docs/R&D/staff_effect.md)

From each graded pitch (pitch_value v2, PITCHES_OUT; out of fold by pitcher), per pitcher-season,
for the stuff part and the whole grade (runs saved per 100 pitches): the full season, the last
500 and 1,000 pitches, a recency-weighted mean (half-life HALF_LIFE pitches), August on and
through May; each shrunk to 0 (league) by SHRINK pitches. The added information is a window
minus the full season.

Targets next season (pitchers with MIN_NEXT pitches or 30 innings):
* the full-season stuff grade;
* strikeout and walk rates (marts.player_pitching_seasons), weighted by batters faced;
* the frontier's rate error: actual minus predicted runs per 9 (pitchers.FIRST_PREDICTED on;
  the adopted fit, eval_pitcher_inputs.py's frontier cache), weighted by innings, centered.
Each: R² of the target on the full-season grade, then the gain from adding window minus full,
with its coefficient and t (weighted least squares).

    uv run python scripts/eval_recent_grades.py
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR, DUCKDB_PATH
from bucco.models.ml import pitch_value_v2 as v2

HALF_LIFE = 500.0
SHRINK = 300.0
MIN_NEXT = 500
EXP = CACHE_DIR / "derived" / "arsenal_experiment"


def nxt(s):
    return s + 1 + (s + 1 == 2020)


def windows() -> pd.DataFrame:
    rows = []
    for f in sorted(v2.PITCHES_OUT.glob("season=*.parquet")):
        p = pd.read_parquet(f).sort_values(["mlbam_id", "game_date", "game_pk",
                                            "at_bat_number", "pitch_number"])
        p["k_from_end"] = p.groupby("mlbam_id").cumcount(ascending=False)
        p["w_recent"] = 0.5 ** (p["k_from_end"] / HALF_LIFE)
        d = pd.to_datetime(p["game_date"])
        masks = {"full": np.ones(len(p), bool), "last500": p["k_from_end"] < 500,
                 "last1000": p["k_from_end"] < 1000, "aug_on": d.dt.month >= 8,
                 "thru_may": d.dt.month <= 5}
        out = {}
        for part in ("stuff", "pitching"):
            for name, m in masks.items():
                g = p[m].groupby("mlbam_id")[part]
                out[f"{part}_{name}"] = g.sum() * 100 / (g.size() + SHRINK)
                out[f"n_{name}"] = g.size()
            w = p["w_recent"]
            num = (p[part] * w).groupby(p["mlbam_id"]).sum() * 100
            out[f"{part}_decay"] = num / (w.groupby(p["mlbam_id"]).sum() + SHRINK * 0.5)
        rows.append(pd.DataFrame(out).assign(season=int(p["season"].iloc[0])).reset_index())
    return pd.concat(rows, ignore_index=True)


def wls(y, x: pd.DataFrame, w) -> tuple[float, np.ndarray, np.ndarray]:
    """R², coefficients and t (heteroskedasticity-robust) of y on x and a constant."""
    xm = np.column_stack([np.ones(len(x)), x.to_numpy()])
    sw = np.sqrt(w)
    b, *_ = np.linalg.lstsq(xm * sw[:, None], y * sw, rcond=None)
    e = y - xm @ b
    ybar = np.average(y, weights=w)
    r2 = 1 - np.sum(w * e ** 2) / np.sum(w * (y - ybar) ** 2)
    xtx = np.linalg.inv((xm * w[:, None]).T @ xm)
    meat = (xm * (w * e)[:, None]).T @ (xm * (w * e)[:, None])
    se = np.sqrt(np.diag(xtx @ meat @ xtx))
    return float(r2), b, b / se


def report(x: pd.DataFrame, target: str, w: str, label: str) -> None:
    x = x.dropna(subset=[target, w, "stuff_full", "pitching_full"])
    print(f"\n{label} ({len(x)} pitcher-seasons)")
    for part in ("stuff", "pitching"):
        base, _, _ = wls(x[target].to_numpy(), x[[f"{part}_full"]], x[w].to_numpy())
        line = [f"  {part}: full-season R² {base:.4f};"]
        for win in ("last500", "last1000", "decay", "aug_on"):
            z = x.assign(diff=(x[f"{part}_{win}"] - x[f"{part}_full"]).fillna(0.0))
            r2, b, t = wls(z[target].to_numpy(), z[[f"{part}_full", "diff"]], z[w].to_numpy())
            line.append(f"{win} +{r2 - base:.4f} (b {b[2]:+.3f}, t {t[2]:+.1f})")
        z = x.assign(fade=(x[f"{part}_aug_on"] - x[f"{part}_thru_may"]).fillna(0.0))
        r2, b, t = wls(z[target].to_numpy(), z[[f"{part}_full", "fade"]], z[w].to_numpy())
        line.append(f"fade +{r2 - base:.4f} (t {t[2]:+.1f})")
        print(" ".join(line))


def main() -> None:
    win = windows()
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        ps = con.sql("select season, mlbam_id, bf, ip, k_rate, bb_rate "
                     "from marts.player_pitching_seasons").df()
    ps = ps.groupby(["season", "mlbam_id"], as_index=False).agg(
        bf=("bf", "sum"), ip=("ip", "sum"), k_rate=("k_rate", "mean"), bb_rate=("bb_rate", "mean"))
    grades = v2.load_grades()[["season", "mlbam_id", "pv_n", "pv_stuff_rv100"]]
    rate = pd.read_parquet(EXP / "frontier_rate.parquet").merge(
        pd.read_parquet(EXP / "frontier_rate_rows.parquet")[["season", "mlbam_id", "y", "vol"]],
        on=["season", "mlbam_id"])
    rate = rate[(rate["vol"] >= 30) & rate["y"].notna()].copy()
    for c in ("y", "ml_runs9"):
        rate[c] = rate[c] - (rate[c] * rate["vol"]).groupby(rate["season"]).transform("sum") \
            / rate["vol"].groupby(rate["season"]).transform("sum")
    rate["err"] = rate["y"] - rate["ml_runs9"]
    x = win.assign(season=win["season"].map(nxt))           # windows of the season before
    x = x.merge(grades.rename(columns={"pv_stuff_rv100": "next_stuff", "pv_n": "next_n"}),
                on=["season", "mlbam_id"], how="left") \
        .merge(ps, on=["season", "mlbam_id"], how="left") \
        .merge(rate[["season", "mlbam_id", "err", "vol"]], on=["season", "mlbam_id"],
               how="left")
    x = x[x["n_full"] >= 300]
    report(x[x["next_n"] >= MIN_NEXT], "next_stuff", "next_n", "Next season's stuff grade")
    report(x[x["bf"] >= 120], "k_rate", "bf", "Next season's strikeout rate")
    report(x[x["bf"] >= 120], "bb_rate", "bf", "Next season's walk rate")
    report(x, "err", "vol", "Frontier rate error next season (runs per 9, 30+ IP)")


if __name__ == "__main__":
    main()
