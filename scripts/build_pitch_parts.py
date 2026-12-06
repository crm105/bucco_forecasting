"""Grade seasons with the pitch-parts model (bucco.models.ml.pitch_parts), skipping graded ones.

    uv run python scripts/build_pitch_parts.py [season ...]
"""

from __future__ import annotations

import logging
import sys
import time

from bucco.models.ml import pitch_parts as pp

SEASONS = [2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for s in [int(a) for a in sys.argv[1:]] or SEASONS:
        if (pp.OUT_DIR / f"season={s}.parquet").exists():
            continue
        t = time.time()
        pp.build(s)
        print(f"season {s} took {(time.time() - t) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
