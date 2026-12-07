"""Injured-list model inputs: fit a variant walk-forward and score it against production.

    uv run python scripts/eval_injury_inputs.py pruned            # base only
    uv run python scripts/eval_injury_inputs.py pruned types      # + kind-of-injury inputs
    uv run python scripts/eval_injury_inputs.py pruned types load # + pitch-load inputs

Each variant's predictions are cached in data/cache/derived/injury_inputs/<name>.parquet (rerun
with --refit to fit again); production is the saved fit (injuries.PREDICTIONS_OWN), not refitted.
Scores: log loss of the bins and RMSE of expected injured-list days, 2012-2026 without 2020, for
hitters and pitchers, overall and by season, on the players both predict. See
docs/R&D/injury_inputs.md.
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR
from bucco.models.ml import injuries as il
from bucco.models.ml.core import SHORTENED, log_loss

OUT = CACHE_DIR / "derived" / "injury_inputs"


def variant(inputs: tuple[str, ...], refit: bool) -> pd.DataFrame:
    path = OUT / f"{'_'.join(inputs)}.parquet"
    if path.exists() and not refit:
        return pd.read_parquet(path)
    preds = il.fit_and_save(out=None, inputs=inputs)
    preds.attrs = {}                    # score tables: printed by `compare`, not saved
    path.parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(path)
    return preds


def compare(name: str, new: pd.DataFrame, prod: pd.DataFrame,
            rows: dict[str, pd.DataFrame]) -> None:
    for kind, r in rows.items():
        x = r[["season", "mlbam_id", "y", "il_days"]].merge(
            prod[prod["kind"] == kind][["season", "mlbam_id", *il.PROBS]],
            on=["season", "mlbam_id"]).merge(
            new[new["kind"] == kind][["season", "mlbam_id", *il.PROBS]],
            on=["season", "mlbam_id"], suffixes=("_prod", "_new"))
        x = x[x["y"].notna() & ~x["season"].isin(SHORTENED)]

        def one(g):
            out = {"players": len(g)}
            for m in ("prod", "new"):
                p = g[[f"{c}_{m}" for c in il.PROBS]].to_numpy()
                out[f"ll_{m}"] = log_loss(p, g["y"])
                out[f"rmse_{m}"] = float(np.sqrt(np.mean(
                    (il.expected_days(p) - g["il_days"]) ** 2)))
            return out

        t = pd.DataFrame({"all": one(x)} | {int(s): one(g) for s, g in x.groupby("season")}).T
        t["d_ll"] = t["ll_new"] - t["ll_prod"]
        t["d_rmse"] = t["rmse_new"] - t["rmse_prod"]
        seasons = t.drop(index="all")
        print(f"\n{kind}: {name} against production (negative = better)")
        print(t.to_string(float_format=lambda v: f"{v:.4f}"))
        print(f"seasons better on log loss {(seasons['d_ll'] < 0).sum()}/{len(seasons)}, "
              f"t {seasons['d_ll'].mean() / seasons['d_ll'].std() * np.sqrt(len(seasons)):.2f};"
              f" on days RMSE {(seasons['d_rmse'] < 0).sum()}/{len(seasons)}, "
              f"t {seasons['d_rmse'].mean() / seasons['d_rmse'].std() * np.sqrt(len(seasons)):.2f}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", choices=[*il.BASES, *il.EXTRAS])
    ap.add_argument("--refit", action="store_true")
    args = ap.parse_args()
    inputs = tuple(args.inputs)
    new = variant(inputs, args.refit)
    prod = il.load_predictions(il.PREDICTIONS_OWN)
    rows = {k: r for k, (r, _) in il.frames().items()}
    compare("_".join(inputs), new, prod, rows)


if __name__ == "__main__":
    main()
