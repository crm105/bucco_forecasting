"""Blend the learned rate predictions with Steamer's (docs/R&D/steamer_comparison.md).

Player by player, the frontier and Steamer are equally accurate on rates with independent errors
(weight on ours 0.53 for hitters, 0.51 for pitchers), so each learned rate becomes an even
average with Steamer's where Steamer projects the player; playing time stays learned. The weight
is fixed at WEIGHT, not fitted.

* hitters: ml_off600 with Steamer's offense runs (FanGraphs Off: batting plus baserunning) per
  600 PA;
* pitchers: ml_runs9 with Steamer's runs saved per 9 from its FIP (league ERA of the season
  before minus FIP, as projections.pitcher_frame converts ours back).

Steamer is put on our scale first: each season, shifted so its mean over the players both
project (weighted by projected playing time, Steamer's) equals ours. Only the spread between
players comes from Steamer, not its league level.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from bucco.config import DUCKDB_PATH

WEIGHT = 0.5                     # on Steamer
KEYS = ["season", "mlbam_id"]


def steamer_rates(path=DUCKDB_PATH) -> dict[str, pd.DataFrame]:
    """kind -> season, mlbam_id, value (off600 or runs9, Steamer's scale), vol (its PA or IP)."""
    with duckdb.connect(str(path), read_only=True) as con:
        bat = con.sql("select season, mlbam_id, sum(off_runs) / nullif(sum(plate_appearances), 0)"
                      " * 600 as value, sum(plate_appearances) as vol "
                      "from marts.player_projections where source = 'steamer' and "
                      "player_type = 'batter' and mlbam_id is not null group by 1, 2").df()
        pit = con.sql("select p.season, p.mlbam_id, l.era - avg(p.fip) as value, "
                      "sum(p.innings_pitched) as vol from marts.player_projections p "
                      "join marts.league_seasons l on l.season = p.season - 1 "
                      "where p.source = 'steamer' and p.player_type = 'pitcher' "
                      "and p.mlbam_id is not null group by p.season, p.mlbam_id, l.era").df()
    return {"batter": bat.dropna(subset=["value"]), "pitcher": pit.dropna(subset=["value"])}


def blend(preds: pd.DataFrame, col: str, steamer: pd.DataFrame,
          weight: float = WEIGHT) -> pd.DataFrame:
    """preds with `col` replaced by (1 - weight) x ours + weight x Steamer (level-matched per
    season) where both exist; unchanged elsewhere."""
    x = preds.merge(steamer, on=KEYS, how="left")
    both = x[col].notna() & x["value"].notna() & (x["vol"] > 0)
    w = x["vol"].where(both, 0.0)
    num = (w * (x[col].fillna(0.0) - x["value"].fillna(0.0))).groupby(x["season"]).sum()
    shift = (num / w.groupby(x["season"]).sum().replace(0.0, np.nan)).fillna(0.0)
    level = x["value"] + x["season"].map(shift)
    x[col] = np.where(both, (1 - weight) * x[col] + weight * level, x[col])
    return x.drop(columns=["value", "vol"])
