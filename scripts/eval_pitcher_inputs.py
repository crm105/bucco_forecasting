"""Optional pitcher inputs (pitchers.EXTRA) against the frontier pitcher fits.

Fits the pitcher rate and innings models walk-forward for each variant (nothing saved over the
production fits), caches each variant's predictions, and prints the player-level holdout:
runs per 9 (centered by season, weighted by innings, 30+ IP) and innings (with the WAR-weighted
error) overall and by window, then by prior MLB innings and by age, with bias.

The frontier (the production inputs, pitchers.PRODUCTION_EXTRA) is read from the arsenal
experiment's cache (same fits, not refitted); pre_staff is the frontier before the staff inputs.
parts, role and parts_role: the frontier's inputs with the rate model fitted by FIP part, by
starter and reliever, or both (pitchers.RATE_MODES; docs/R&D/calibration.md).

    uv run python scripts/eval_pitcher_inputs.py [--variants frontier framing] [--refit]
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR
from bucco.models.ml import pitchers
from bucco.models.ml import report as mlr
from bucco.models.ml.core import SHORTENED

OUT = CACHE_DIR / "derived" / "arsenal_experiment"
VARIANTS = {"frontier": pitchers.PRODUCTION_EXTRA, "production": pitchers.PRODUCTION_EXTRA,
            "pre_staff": (), "framing": ("framing",),
            "org_error": ("org_error",), "staff": ("staff",), "org_staff": ("org_error", "staff"),
            "org_staff_ip": ("org_error", "staff_ip"), "staff_ip": ("staff_ip",),
            "recent_form": (*pitchers.PRODUCTION_EXTRA, "recent_form"),
            "parts": pitchers.PRODUCTION_EXTRA, "role": pitchers.PRODUCTION_EXTRA,
            "parts_role": pitchers.PRODUCTION_EXTRA,
            "team_offense": (*pitchers.PRODUCTION_EXTRA, "team_offense")}
# rate model fitting (pitchers.RATE_MODES) of the variants that are not "single"
RATE_MODE = {"parts": "parts", "role": "role", "parts_role": "parts_role"}
FIRST = 2016
KEEP = ["season", "mlbam_id", "y", "vol", "age", "y1_mlb_ip", "y2_mlb_ip", "y3_mlb_ip",
        "tot4_mlb_ip"]


def run(name: str, refit: bool) -> tuple[pd.DataFrame, ...]:
    """(rate predictions, innings predictions, rate rows, innings rows): cached unless `refit`."""
    files = {k: OUT / f"{name}_{k}.parquet" for k in ("rate", "innings", "rate_rows", "inn_rows")}
    if refit or not all(f.exists() for f in files.values()):
        preds = pitchers.fit_and_save(out=None, extra=VARIANTS[name],
                                      rate_mode=RATE_MODE.get(name, "single"))
        OUT.mkdir(parents=True, exist_ok=True)
        _save(preds[["season", "mlbam_id", "ml_runs9"]].dropna(), files["rate"])
        _save(preds[["season", "mlbam_id", "ml_ip"]].dropna(), files["innings"])
        _save(preds.attrs["rate"][KEEP], files["rate_rows"])
        _save(preds.attrs["rows"][KEEP], files["inn_rows"])
    rate = pd.read_parquet(files["rate"]).rename(columns={"ml_runs9": "pred"})
    inn = pd.read_parquet(files["innings"]).rename(columns={"ml_ip": "pred"})
    return rate, inn, pd.read_parquet(files["rate_rows"]), pd.read_parquet(files["inn_rows"])


def _save(df: pd.DataFrame, path) -> None:
    """Parquet without .attrs (which hold DataFrames that parquet metadata cannot store)."""
    df = df.copy()
    df.attrs = {}
    df.to_parquet(path)


def groups(x: pd.DataFrame) -> pd.DataFrame:
    prior3 = x[["y1_mlb_ip", "y2_mlb_ip", "y3_mlb_ip"]].fillna(0.0).sum(axis=1)
    none4 = x["tot4_mlb_ip"].fillna(0.0) <= 0
    x = x.assign(experience=np.select(
        [none4, prior3 <= 100, prior3 <= 300], ["0 MLB IP", "1-100", "101-300"], "over 300"))
    x["age_group"] = pd.cut(x["age"], [0, 23, 25, 27, 30, 99],
                            labels=["<=23", "24-25", "26-27", "28-30", "31+"]).astype(str)
    return x


def by_group(x: pd.DataFrame, names: list[str], weight: str | None, centered: bool
             ) -> pd.DataFrame:
    """RMSE and bias of each variant by experience and age group (x: one column per variant)."""
    w = x[weight] if weight else pd.Series(1.0, index=x.index)
    if centered:                         # each season's weighted mean removed
        def c(s):
            return s - (s * w).groupby(x["season"]).transform("sum") \
                / w.groupby(x["season"]).transform("sum")
        x = x.assign(y=c(x["y"]), **{n: c(x[n]) for n in names})
    rows = []
    for by in ("experience", "age_group"):
        for g, gx in x.groupby(by):
            gw = w.loc[gx.index]
            row = {"by": by, "group": g, "players": len(gx)}
            for n in names:
                e = gx[n] - gx["y"]
                row[f"{n} RMSE"] = float(np.sqrt(np.average(e ** 2, weights=gw)))
                row[f"{n} bias"] = float(np.average(e, weights=gw))
            rows.append(row)
    return pd.DataFrame(rows).set_index(["by", "group"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--refit", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    fits = {n: run(n, args.refit) for n in args.variants}
    names = list(fits)
    rate_rows = fits[names[0]][2]
    inn_rows = fits[names[0]][3]
    weights = mlr.production_weights()["pitcher"]
    fmt = {"float_format": lambda v: f"{v:.3f}"}

    print("Runs per 9 (holdout RMSE, centered, innings-weighted, 30+ IP):")
    print(mlr.wide(mlr.rate_table({n: f[0] for n, f in fits.items()}, rate_rows,
                                  pitchers.MIN_RATE_IP), ["players", "RMSE"]).to_string(**fmt))
    print("\nInnings (rostered pitchers; WAR-weighted at the production rate):")
    print(mlr.wide(mlr.playing_time_table({n: f[1] for n, f in fits.items()}, inn_rows, weights),
                   ["players", "RMSE", "WAR-weighted", "bias"]).to_string(**fmt))

    # by group, 2016-26, players every variant predicts
    r = rate_rows[(rate_rows["vol"] >= pitchers.MIN_RATE_IP) & rate_rows["y"].notna()
                  & (rate_rows["season"] >= FIRST) & ~rate_rows["season"].isin(SHORTENED)]
    for n, f in fits.items():
        r = r.merge(f[0].rename(columns={"pred": n}), on=["season", "mlbam_id"])
    print(f"\nRuns per 9 by group, {FIRST}-26 (centered, innings-weighted):")
    print(by_group(groups(r), names, "vol", True).to_string(**fmt))
    i = inn_rows[inn_rows["y"].notna() & (inn_rows["season"] >= FIRST)
                 & ~inn_rows["season"].isin(SHORTENED)]
    for n, f in fits.items():
        i = i.merge(f[1].rename(columns={"pred": n}), on=["season", "mlbam_id"])
    print(f"\nInnings by group, {FIRST}-26:")
    print(by_group(groups(i), names, None, False).to_string(**fmt))


if __name__ == "__main__":
    main()
