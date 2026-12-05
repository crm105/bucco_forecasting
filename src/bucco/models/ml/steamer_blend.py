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


def with_unsigned(steamer: dict[str, pd.DataFrame], season: int,
                  directory=None, path=DUCKDB_PATH) -> dict[str, pd.DataFrame]:
    """steamer_rates plus the season's unsigned players from the Steamer files (the mart keeps
    only players with a team), for valuing free agents."""
    from bucco.extract.projections import INPUT_DIR
    from bucco.models.scenario import unsigned_players

    with duckdb.connect(str(path), read_only=True) as con:
        era = con.execute("select era from marts.league_seasons where season = ?",
                          [season - 1]).fetchone()[0]
    out = dict(steamer)
    for kind, file, value, vol in (
            ("batter", "batters", lambda u: u["off_runs"] / u["plate_appearances"] * 600,
             "plate_appearances"),
            ("pitcher", "pitchers", lambda u: era - u["fip"], "innings_pitched")):
        u = unsigned_players("steamer", season, file, directory or INPUT_DIR)
        if u.empty:
            continue
        add = pd.DataFrame({"season": season, "mlbam_id": u["mlbam_id"], "value": value(u),
                            "vol": u[vol]}).dropna(subset=["value"])
        have = steamer[kind][steamer[kind]["season"] == season]["mlbam_id"]
        out[kind] = pd.concat([steamer[kind], add[~add["mlbam_id"].isin(set(have))]],
                              ignore_index=True)
    return out


def level_shift(preds: pd.DataFrame, col: str, steamer: pd.DataFrame) -> pd.Series:
    """Per season, ours minus Steamer's mean over the players both project, weighted by
    Steamer's playing time: added to Steamer's values to put them on our scale."""
    x = preds.merge(steamer, on=KEYS, how="left")
    both = x[col].notna() & x["value"].notna() & (x["vol"] > 0)
    w = x["vol"].where(both, 0.0)
    num = (w * (x[col].fillna(0.0) - x["value"].fillna(0.0))).groupby(x["season"]).sum()
    return (num / w.groupby(x["season"]).sum().replace(0.0, np.nan)).fillna(0.0)


def blend(preds: pd.DataFrame, col: str, steamer: pd.DataFrame,
          weight: float = WEIGHT, shift: pd.Series | None = None) -> pd.DataFrame:
    """preds with `col` replaced by (1 - weight) x ours + weight x Steamer (level-matched per
    season, by `shift` if given, else from preds itself) where both exist; unchanged
    elsewhere."""
    if shift is None:
        shift = level_shift(preds, col, steamer)
    x = preds.merge(steamer, on=KEYS, how="left")
    both = x[col].notna() & x["value"].notna() & (x["vol"] > 0)
    level = x["value"] + x["season"].map(shift).fillna(0.0)
    x[col] = np.where(both, (1 - weight) * x[col] + weight * level, x[col])
    return x.drop(columns=["value", "vol"])
