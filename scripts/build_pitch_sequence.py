"""Grade seasons with the sequence-aware pitch-parts model (bucco.models.ml.pitch_sequence),
skipping graded ones. --baseline grades with the pitch-parts inputs alone (no setup), the
comparison for the pitch-level error (scripts/eval_pitch_sequence.py).

    uv run python scripts/build_pitch_sequence.py [--baseline] [season ...]
"""

from __future__ import annotations

import argparse
import logging
import time

from bucco.models.ml import pitch_sequence as ps

SEASONS = [2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("seasons", nargs="*", type=int)
    ap.add_argument("--baseline", action="store_true")
    a = ap.parse_args()
    base = ps.BASELINE_DIR if a.baseline else ps.OUT_DIR
    for s in a.seasons or SEASONS:
        if (base / f"season={s}.parquet").exists():
            continue
        t = time.time()
        ps.build(s, sequence=not a.baseline)
        print(f"{'baseline' if a.baseline else 'sequence'} {s} took "
              f"{(time.time() - t) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
