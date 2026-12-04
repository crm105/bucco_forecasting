"""Catcher game-calling, low-noise channel: the expected value of the pitches thrown to each catcher
(docs/R&D/staff_effect.md; first pass in catcher_calling.py).

Per pitch, the expected runs saved from what was thrown: pitch_value (version 1)'s model of
count-neutral runs saved (batted balls at their exit speed and angle average) from physics,
location and count, fitted per season out of fold by pitcher. Fitted on the whole league, it values
a pitch's location at the league's ball-strike calls, so framing averages out.

Channels, per pitch, each less the batter's season mean (shrunk):
* selection: the expected value. Within a pitcher, it moves with his catcher through what he
  throws to him: pitch types, locations, and in which counts (calling and targets; also pitchers
  aiming at edges a good framer will steal, so framing can leak in);
* response: actual (the model's target) minus expected: how hitters did against those pitches
  (sequencing, hitters guessing), noisy.

Catcher effects within teams, reliability and the team link as in catcher_calling.py (whose
`within`, `reliability` and `team_link` are reused, with `p` here).

    uv run python scripts/catcher_selection.py [--rebuild]
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
from catcher_calling import BATTER_K, reliability, team_link

from bucco.config import CACHE_DIR
from bucco.extract.savant_pitches import PITCHES_DIR
from bucco.models.ml import pitch_value as v1

OUT = CACHE_DIR / "derived" / "catcher_calling"
SEASONS = [s for s in range(2015, 2027) if s != 2020]
EXTRA = ["game_pk", "game_type", "fielder_2", "inning_topbot", "home_team", "away_team",
         "batter", "at_bat_number", "pitch_number"]
log = logging.getLogger(__name__)


def season_values(season: int) -> pd.DataFrame:
    raw = pd.read_parquet(PITCHES_DIR / f"season={season}.parquet",
                          columns=list(dict.fromkeys([*v1.COLUMNS, *EXTRA])))
    raw = raw[(raw["game_type"] == "R") & raw["fielder_2"].notna()]
    df = v1.prepare(raw).reset_index(drop=True)
    y = v1.target(df)
    g = v1.grades(df, draws=1)                      # out of fold by pitcher; stuff part unused
    out = pd.DataFrame({
        "season": season, "game_pk": df["game_pk"].to_numpy(), "pitcher": df["mlbam_id"],
        "batter": df["batter"].to_numpy(), "catcher": df["fielder_2"].astype(int).to_numpy(),
        "fld_team": np.where(df["inning_topbot"] == "Top", df["home_team"], df["away_team"]),
        "selection": g["pitching"].to_numpy(), "actual": y.to_numpy()})
    out = out[np.isfinite(out["selection"]) & np.isfinite(out["actual"])].copy()
    out["response"] = out["actual"] - out["selection"]
    for col in ("selection", "response", "actual"):
        s = out.groupby("batter")[col]
        out[col] = out[col] - s.transform("sum") / (s.transform("size") + BATTER_K) \
            - out[col].mean()
    log.info("%s: %d pitches", season, len(out))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    parts = []
    for s in SEASONS:
        path = OUT / f"selection_season={s}.parquet"
        if args.rebuild or not path.exists():
            season_values(s).to_parquet(path)
        parts.append(pd.read_parquet(path))
    p = pd.concat(parts, ignore_index=True)
    print(f"{len(p):,} pitches; per-pitch sd: selection {p['selection'].std():.4f}, response "
          f"{p['response'].std():.4f}, actual {p['actual'].std():.4f}")
    print("1. Catcher effects within teams: reliability")
    fits = {col: reliability(p, col) for col in ("selection", "response", "actual")}
    for col in ("selection", "response", "actual"):
        print(f"2. Team link: {col}")
        team_link(fits[col][0], p, fits[col][1])


if __name__ == "__main__":
    main()
