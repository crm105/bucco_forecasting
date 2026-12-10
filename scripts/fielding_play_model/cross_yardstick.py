"""Cross-yardstick table: each fielding projection against each measured fielding next season.

    uv run python scripts/fielding_play_model/cross_yardstick.py [plays file ...]

Plays files (in data/cache/derived) default to fielding_plays_v2.parquet; several are scored
side by side on the same player-seasons (measured by every file).

Player-seasons 2017-2026 without 2020, non-catchers, 200+ PA, measured by all three:
  measured  Statcast fielding runs; DRS total plus its double-play and outfield-arm parts, which
            the total leaves out (centered on the league's rate per PA each season); play
            (each file's credit with the ballpark, teammates' outs free, 0.8 runs an out)
  projected the preseason rate (3:2:1 over the seasons before) times his PA that season:
            Statcast (1,000 PA ballast), DRS as production uses it (total only, 1,500), DRS
            with its parts (1,500), play (1,000), production (half Statcast, half DRS), the
            same with DRS's parts, and thirds (Statcast, full DRS, the last play file)
Correlation, season-centered. A projection scored against its own source is inflated by the
source's persistent quirks; the informative cells use a yardstick built by a different method.
Split by the player's outfield share of chances that season (outfielders: at least half), and
first basemen (at least 80% of chances at first).
"""
import sys

import duckdb
import pandas as pd
import pyarrow.parquet as pq

from bucco.config import CACHE_DIR, DUCKDB_PATH
from bucco.models.player_inputs import (
    DRS_REG_PA,
    FIELDING_WEIGHTS,
    drs_fielding_rates,
    play_fielding_rates,
    statcast_fielding_rates,
)

SEASONS = [s for s in range(2017, 2027) if s != 2020]
DERIVED = CACHE_DIR / "derived"
FILES = sys.argv[1:] or ["fielding_plays_v2.parquet"]
TAGS = [f.replace("fielding_plays_", "").replace(".parquet", "") for f in FILES]

with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
    m = con.sql("select b.season, b.mlbam_id, b.pa, f.fielding_runs as m_statcast, "
                "d.drs_runs as drs, d.drs_runs + d.drs_infield_runs + d.drs_outfield_runs "
                "as drs_full from marts.player_batting_seasons b "
                "left join staging.stg_savant__fielding f using (season, mlbam_id) "
                "left join staging.stg_bref__fielding d using (season, mlbam_id) "
                "where not b.is_pitcher and b.pa > 0").df()
for c in ("drs", "drs_full"):
    lg = m.groupby("season")[c].sum() / m.groupby("season")["pa"].sum()
    m["c_" + c] = m[c] - m["pa"] * m["season"].map(lg)
m["m_drs"] = m["c_drs_full"]


def drs_full_rates(hist):
    """3:2:1 rate per PA of DRS with its double-play and arm parts, DRS_REG_PA ballast."""
    h = hist.dropna(subset=["c_drs_full"])
    parts = [h.assign(season=h["season"] + k, runs=w * h["c_drs_full"], wpa=w * h["pa"])
             for k, w in enumerate(FIELDING_WEIGHTS, 1)]
    tot = pd.concat(parts).groupby(["season", "mlbam_id"], as_index=False)[["runs", "wpa"]].sum()
    tot["drs_full_rate"] = tot["runs"] / (tot["wpa"] + DRS_REG_PA)
    return tot[["season", "mlbam_id", "drs_full_rate"]]


m = m.merge(statcast_fielding_rates(), how="left").merge(drs_fielding_rates(), how="left") \
    .merge(drs_full_rates(m), how="left")
for f, tag in zip(FILES, TAGS):
    cols = ["season", "mlbam_id", "pos", "made", "out", "q_park", "pout_park", "opp"]
    plays = pd.read_parquet(DERIVED / f, columns=cols + (
        ["adj"] if "adj" in pq.read_schema(DERIVED / f).names else []))
    credit = (plays["made"] * (1 - plays["pout_park"])).where(plays["out"] == 1,
                                                                -plays["q_park"])
    if "adj" in plays:
        credit = credit + plays["adj"].fillna(0.0)
    pl = plays.assign(r=0.8 * credit, of=plays["opp"].where(plays["pos"] >= 7, 0.0),
                      first=plays["opp"].where(plays["pos"] == 3, 0.0)) \
        .groupby(["season", "mlbam_id"], as_index=False)[["r", "opp", "of", "first"]].sum()
    pl["of_share_now"] = pl["of"] / pl["opp"]
    pl["first_share_now"] = pl["first"] / pl["opp"]
    pl = pl.rename(columns={"r": "m_play_" + tag})[
        ["season", "mlbam_id", "m_play_" + tag, "of_share_now", "first_share_now"]]
    m = m.drop(columns=["of_share_now", "first_share_now"], errors="ignore") \
        .merge(pl, on=["season", "mlbam_id"])
    rates = play_fielding_rates(reg_pa=1000.0, plays=plays)[["season", "mlbam_id", "play_rate"]]
    m = m.merge(rates.rename(columns={"play_rate": "rate_" + tag}), how="left")
    m["p_play_" + tag] = m["rate_" + tag] * m["pa"]
m = m[m["season"].isin(SEASONS) & (m["pa"] >= 200) & ~m["is_catcher"].fillna(False)]
m = m.dropna(subset=["m_statcast", "m_drs", "fld_rate", "drs_rate", "drs_full_rate",
                     *["m_play_" + t for t in TAGS], *["rate_" + t for t in TAGS]])
m["p_statcast"] = m["fld_rate"] * m["pa"]
m["p_drs"] = m["drs_rate"] * m["pa"]
m["p_drs_full"] = m["drs_full_rate"] * m["pa"]
m["p_production"] = 0.5 * (m["p_statcast"] + m["p_drs"])
m["p_production_drs_full"] = 0.5 * (m["p_statcast"] + m["p_drs_full"])
last = TAGS[-1]
m["p_thirds_" + last] = (m["p_statcast"] + m["p_drs_full"] + m["p_play_" + last]) / 3
YARD = ["m_statcast", "m_drs", *["m_play_" + t for t in TAGS]]
PROJ = ["p_statcast", "p_drs", "p_drs_full", "p_production", "p_production_drs_full",
        *["p_play_" + t for t in TAGS], "p_thirds_" + last]
for c in YARD + PROJ:
    m[c] = m[c] - m.groupby("season")[c].transform("mean")
m["m_sc_drs"] = m[["m_statcast", "m_drs"]].mean(axis=1)


def table(x):
    cols = ["m_statcast", "m_drs", "m_sc_drs", "m_play_" + last]
    return pd.DataFrame({p[2:]: {y[2:]: x[p].corr(x[y]) for y in cols} for p in PROJ}).T


print("measured DRS = total + double-play and outfield-arm parts, centered per PA; "
      "sc_drs = mean of Statcast and DRS")
for label, x in (("all", m), ("outfielders", m[m["of_share_now"] >= 0.5]),
                 ("infielders", m[m["of_share_now"] < 0.5]),
                 ("first basemen", m[m["first_share_now"] >= 0.8])):
    print(f"\n{label}: {len(x):,} player-seasons; rows = projection, columns = measured")
    print(table(x).round(3).to_string())
    print("  same season, play vs Statcast / DRS: " + "; ".join(
        f"{t} {x['m_play_' + t].corr(x['m_statcast']):.3f} / {x['m_play_' + t].corr(x['m_drs']):.3f}"
        for t in TAGS))
