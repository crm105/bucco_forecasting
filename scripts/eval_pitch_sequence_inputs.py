"""Sequencing grades as pitcher rate inputs (docs/R&D/pitch_sequencing.md). Rate model only (the
innings model is not refitted).

Variants of the production rate fit (pitchers.PRODUCTION_EXTRA inputs, trained on everyone who
pitched, early stopping off), each fitted walk-forward for target seasons from
pitch_parts.FIRST_TARGET on the current database:
* production: the production inputs, refitted here so every variant shares the same rows;
* plus_seq: production plus the sequencing grades (pitch_sequence.SEQ_FEATURES: sequencing
  against the league's setups and ordering against his own, last graded season and three seasons,
  shrunk);
* seq_parts: the pitch-parts grades (pitch_parts.FEATURES) replaced by the sequence-aware model's
  grades (pitch_sequence.FEATURES: pitching, stuff, location, sequencing, ordering and the parts).

Targets before FIRST_TARGET have no grades: every variant keeps the saved production
predictions there (pitchers.load_rate_all). Predictions are cached in OUT; scored as
eval_pitch_parts_inputs.report (rate RMSE by season, 30+ IP and everyone; 2016-26 by group).

    uv run python scripts/eval_pitch_sequence_inputs.py [plus_seq seq_parts]
"""

from __future__ import annotations

import logging
import pickle
import sys

import pandas as pd
from eval_pitch_parts_inputs import report

from bucco.config import CACHE_DIR
from bucco.models.ml import core, pitch_parts
from bucco.models.ml import pitch_sequence as ps
from bucco.models.ml import pitchers as mlp

OUT = CACHE_DIR / "derived" / "pitch_sequence_inputs.pkl"
FIRST_TARGET = pitch_parts.FIRST_TARGET


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    names = ["production", *(sys.argv[1:] or ["plus_seq", "seq_parts"])]
    extra = mlp.extra_frame(mlp.PRODUCTION_EXTRA).merge(ps.features(), on=["season", "mlbam_id"],
                                                        how="outer")
    rate, _ = mlp.frames(extra=extra)
    upcoming = int(rate["season"].max())
    prod = mlp.features("rate", extra=mlp.PRODUCTION_EXTRA)
    parts = set(pitch_parts.FEATURES)
    feats = {"production": prod,
             "plus_seq": [*prod, *ps.SEQ_FEATURES],
             "seq_parts": [c for c in prod if c not in parts] + ps.FEATURES}
    targets = [t for t in range(FIRST_TARGET, upcoming + 1) if t not in core.SHORTENED]
    saved = pickle.load(open(OUT, "rb")) if OUT.exists() else {}  # noqa: SIM115
    early = mlp.load_rate_all().rename(columns={"ml_runs9": "pred"})
    early = early[early["season"] < FIRST_TARGET]
    train = rate[(rate["season"] >= mlp.FIRST_TRAIN["rate"]) & (rate["vol"] > 0)
                 & rate["y"].notna()]
    for name in names:
        if name in saved:
            continue
        print(f"Fitting {name} ({len(feats[name])} inputs)", flush=True)
        new = core.walk_forward(train, rate, feats[name], targets, centered=True,
                                early_stopping=False)
        saved[name] = pd.concat([early, new], ignore_index=True)
        with open(OUT, "wb") as fh:
            pickle.dump(saved, fh)
    report(rate, {n: saved[n] for n in names})


if __name__ == "__main__":
    main()
