"""Year-to-year stability of play-level fielding measures, next to Statcast and DRS.

    uv run python scripts/fielding_play_model/stability.py [plays file ...]

For each plays file (in data/cache/derived; default fielding_plays_v4rda.parquet): each
player-season's credit per PA (ballpark, teammates' outs free, plus `adj` where present, 0.8
runs an out) against his next season's, season-centered, 200+ PA both seasons, same infield /
outfield group (outfield: half his chances or more), without 2020. Also Statcast and DRS (total
plus its double-play and arm parts) on the same player-seasons, and how well each measure's
season predicts the file's next season.
"""
import sys

import duckdb
import pandas as pd
import pyarrow.parquet as pq

from bucco.config import CACHE_DIR, DUCKDB_PATH

D = CACHE_DIR / "derived"
FILES = sys.argv[1:] or ["fielding_plays_v4rda.parquet"]
with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
    base = con.sql("select b.season, b.mlbam_id, b.pa, f.fielding_runs as st, d.drs_runs + "
                   "d.drs_infield_runs + d.drs_outfield_runs as drs "
                   "from marts.player_batting_seasons b "
                   "join staging.stg_savant__fielding f using (season, mlbam_id) "
                   "join staging.stg_bref__fielding d using (season, mlbam_id) "
                   "where not b.is_pitcher").df()
rows = []
for f in FILES:
    cols = ["season", "mlbam_id", "pos", "made", "out", "q_park", "pout_park", "opp"]
    p = pd.read_parquet(D / f, columns=cols + (["adj"] if "adj" in pq.read_schema(D / f).names
                                               else []))
    c = (p["made"] * (1 - p["pout_park"])).where(p["out"] == 1, -p["q_park"])
    if "adj" in p:
        c = c + p["adj"].fillna(0.0)
    pl = p.assign(play=0.8 * c, of=p["opp"].where(p["pos"] >= 7, 0.0)) \
        .groupby(["season", "mlbam_id"])[["play", "opp", "of"]].sum().reset_index()
    m = base.merge(pl, on=["season", "mlbam_id"])
    m = m[(m["pa"] >= 200) & (m["season"] != 2020)]
    for s in ("st", "drs", "play"):
        m[s] = m[s] / m["pa"]
        m[s] = m[s] - m.groupby("season")[s].transform("mean")
    m["grp"] = (m["of"] / m["opp"] >= 0.5).map({True: "OF", False: "IF"})
    j = m.merge(m.assign(season=m["season"] - 1), on=["season", "mlbam_id"], suffixes=("", "_n"))
    j = j[j["grp"] == j["grp_n"]]
    for g, x in [("all", j), *j.groupby("grp")]:
        rows.append({"file": f.replace("fielding_plays_", "").replace(".parquet", ""),
                     "group": g, "n": len(x), "Statcast": x["st"].corr(x["st_n"]),
                     "DRS": x["drs"].corr(x["drs_n"]), "play": x["play"].corr(x["play_n"]),
                     "Statcast -> next play": x["st"].corr(x["play_n"]),
                     "DRS -> next play": x["drs"].corr(x["play_n"])})
print(pd.DataFrame(rows).round(3).to_string(index=False))
