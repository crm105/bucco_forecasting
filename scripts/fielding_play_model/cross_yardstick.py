"""Cross-yardstick table: each fielding projection against each measured fielding next season.

    uv run python scripts/fielding_play_model/cross_yardstick.py [plays file]

The plays file (in data/cache/derived) defaults to fielding_plays_v2.parquet.

Player-seasons 2017-2026 without 2020, non-catchers, 200+ PA, measured by all three:
  measured  Statcast fielding runs; DRS (centered on the league's rate per PA each season); play
            (plays_v2 with the ballpark, teammates' outs free, 0.8 runs an out)
  projected the preseason rate (3:2:1 over the seasons before) times his PA that season:
            Statcast (1,000 PA ballast), DRS (1,500), play (1,000), production (half Statcast,
            half DRS) and blends with play
Correlation, season-centered. A projection scored against its own source is inflated by the
source's persistent quirks; the informative cells use a yardstick built by a different method.
Split by the player's outfield share of chances that season (outfielders: at least half), and
first basemen (at least 80% of chances at first).
"""
import sys

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from bucco.config import CACHE_DIR, DUCKDB_PATH
from bucco.models.player_inputs import (
    drs_fielding_rates,
    play_fielding_rates,
    statcast_fielding_rates,
)

SEASONS = [s for s in range(2017, 2027) if s != 2020]

with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
    m = con.sql("select b.season, b.mlbam_id, b.pa, f.fielding_runs as m_statcast, "
                "d.drs_runs as drs from marts.player_batting_seasons b "
                "left join staging.stg_savant__fielding f using (season, mlbam_id) "
                "left join staging.stg_bref__fielding d using (season, mlbam_id) "
                "where not b.is_pitcher and b.pa > 0").df()
lg = m.groupby("season")["drs"].sum() / m.groupby("season")["pa"].sum()
m["m_drs"] = m["drs"] - m["pa"] * m["season"].map(lg)

FILE = sys.argv[1] if len(sys.argv) > 1 else "fielding_plays_v2.parquet"
COLS = ["season", "mlbam_id", "pos", "made", "out", "q_park", "pout_park", "opp"]
plays = pd.read_parquet(CACHE_DIR / "derived" / FILE,
                        columns=COLS + (["adj"] if "adj" in pq.read_schema(
                            CACHE_DIR / "derived" / FILE).names else []))
credit = (plays["made"] * (1 - plays["pout_park"])).where(plays["out"] == 1, -plays["q_park"])
if "adj" in plays:
    credit = credit + plays["adj"].fillna(0.0)
pl = plays.assign(m_play=0.8 * credit, of=plays["opp"].where(plays["pos"] >= 7, 0.0),
                  first=plays["opp"].where(plays["pos"] == 3, 0.0)) \
    .groupby(["season", "mlbam_id"], as_index=False)[["m_play", "opp", "of", "first"]].sum()
pl["of_share_now"] = pl["of"] / pl["opp"]
pl["first_share_now"] = pl["first"] / pl["opp"]
m = m.merge(pl[["season", "mlbam_id", "m_play", "of_share_now", "first_share_now"]],
            on=["season", "mlbam_id"])

D = drs_fielding_rates()
m = m.merge(statcast_fielding_rates(), how="left").merge(D, how="left") \
    .merge(play_fielding_rates(reg_pa=1000.0, plays=plays)[["season", "mlbam_id", "play_rate"]],
           how="left")
m = m[m["season"].isin(SEASONS) & (m["pa"] >= 200) & ~m["is_catcher"].fillna(False)]
m = m.dropna(subset=["m_statcast", "drs", "m_play", "fld_rate", "drs_rate", "play_rate"])
m["p_statcast"] = m["fld_rate"] * m["pa"]
m["p_drs"] = m["drs_rate"] * m["pa"]
m["p_play"] = m["play_rate"] * m["pa"]
m["p_production"] = 0.5 * (m["p_statcast"] + m["p_drs"])
m["p_thirds"] = (m["p_statcast"] + m["p_drs"] + m["p_play"]) / 3
m["p_prod_play_OF"] = np.where(m["of_share_now"] >= 0.5, m["p_play"], m["p_production"])
YARD = ["m_statcast", "m_drs", "m_play"]
PROJ = ["p_statcast", "p_drs", "p_play", "p_production", "p_thirds", "p_prod_play_OF"]
for c in YARD + PROJ:
    m[c] = m[c] - m.groupby("season")[c].transform("mean")
m["m_mean3"] = m[YARD].mean(axis=1)


def table(x):
    rows = {}
    for p in PROJ:
        rows[p[2:]] = {y[2:]: x[p].corr(x[y]) for y in [*YARD, "m_mean3"]}
    t = pd.DataFrame(rows).T
    per = {}
    for p in PROJ:
        per[p[2:]] = x.groupby("season").apply(
            lambda q, p=p: q[p].corr(q["m_drs"]) > q["p_statcast"].corr(q["m_drs"]),
            include_groups=False).sum()
    return t, per


for label, x in (("all", m), ("outfielders", m[m["of_share_now"] >= 0.5]),
                 ("infielders", m[m["of_share_now"] < 0.5]),
                 ("first basemen", m[m["first_share_now"] >= 0.8])):
    t, _ = table(x)
    print(f"  sd runs measured: Statcast {x['m_statcast'].std():.1f}, DRS {x['m_drs'].std():.1f}, "
          f"play {x['m_play'].std():.1f}; same season: Statcast~DRS "
          f"{x['m_statcast'].corr(x['m_drs']):.3f}, play~DRS {x['m_play'].corr(x['m_drs']):.3f}, "
          f"play~Statcast {x['m_play'].corr(x['m_statcast']):.3f}")
    print(f"\n{label}: {len(x):,} player-seasons; rows = projection, columns = measured "
          "yardstick (mean3: mean of the three)")
    print(t.round(3).to_string())
