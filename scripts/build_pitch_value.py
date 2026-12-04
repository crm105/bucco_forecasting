"""Grade pitcher-seasons with the pitch-value model (bucco.models.ml.pitch_value.build).
For version 2 (production), prefer `bucco grade-pitches`, which also records the model version.

Waits for each season's pitches and those of the WINDOW - 1 seasons before it to be saved,
then grades it; skips seasons already graded unless --rebuild.

    uv run python scripts/build_pitch_value.py [--seasons 2015 2016 ...] [--rebuild] [--version 2]
"""

from __future__ import annotations

import argparse
import logging
import time

from bucco.extract.savant_pitches import PITCHES_DIR
from bucco.models.ml import pitch_value as pv
from bucco.models.ml import pitch_value_v2 as pv2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", type=int, nargs="*", default=list(range(2015, 2027)))
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--version", type=int, default=1, choices=[1, 2])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for season in args.seasons:
        mod = pv2 if args.version == 2 else pv
        if (mod.OUT_DIR / f"season={season}.parquet").exists() and not args.rebuild:
            continue
        need = [PITCHES_DIR / f"season={s}.parquet"
                for s in range(max(pv.FIRST_SEASON, season - pv.WINDOW + 1), season + 1)]
        while not all(p.exists() for p in need):
            time.sleep(60)
        mod.build(season)


if __name__ == "__main__":
    main()
