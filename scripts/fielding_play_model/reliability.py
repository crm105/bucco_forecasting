"""Fast noise yardstick for a play-level fielding measure (fielding_play_model.md).

    uv run python scripts/fielding_play_model/reliability.py [plays file ...]

For each plays file (default fielding_plays_v2.parquet, plus any named, in data/cache/derived),
the credit with the ballpark and teammates' outs free (made x (1 - P(out)) on an out, -q on a
hit), in runs (0.8 an out). Seasons 2016-2026.
1. split-half reliability: each player-season-position group's credit in odd vs even games
   (by game_pk), players with 40+ chances in each half; correlation, and stepped up to a full
   season (Spearman-Brown, 2r / (1 + r))
2. validity: the same season's credit against Statcast fielding runs and DRS (centered on the
   league's rate per PA), player-seasons with 200+ chances, non-catchers. Baseball-Reference's
   DRS total leaves out its double-play (runs_infield) and outfield-arm (runs_outfield) parts,
   which Statcast's total includes, so DRS here is the total plus those two parts
By infield (3-6) and outfield (7-9). Higher reliability with validity kept = less noise.
"""
import sys

import duckdb
import pandas as pd
import pyarrow.parquet as pq

from bucco.config import CACHE_DIR, DUCKDB_PATH

DERIVED = CACHE_DIR / "derived"
FILES = ["fielding_plays_v2.parquet", *sys.argv[1:]]

with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
    m = con.sql("select b.season, b.mlbam_id, b.pa, f.fielding_runs as statcast, "
                "d.drs_runs + d.drs_infield_runs + d.drs_outfield_runs as drs from marts.player_batting_seasons b "
                "left join staging.stg_savant__fielding f using (season, mlbam_id) "
                "left join staging.stg_bref__fielding d using (season, mlbam_id) "
                "where not b.is_pitcher and b.pa > 0").df()
lg = m.groupby("season")["drs"].sum() / m.groupby("season")["pa"].sum()
m["drs"] = m["drs"] - m["pa"] * m["season"].map(lg)


def credit(p):
    """In runs; plus `adj` (outs) where the file has it (receiving_split.py)."""
    c = (p["made"] * (1 - p["pout_park"])).where(p["out"] == 1, -p["q_park"])
    return 0.8 * (c + p["adj"]) if "adj" in p else 0.8 * c


rows = []
for f in FILES:
    cols = ["season", "game_pk", "mlbam_id", "pos", "made", "out", "q_park", "pout_park", "opp"]
    have = set(pq.read_schema(DERIVED / f).names)
    p = pd.read_parquet(DERIVED / f, columns=cols + (["adj"] if "adj" in have else []))
    p["runs"] = credit(p)
    p["grp"] = p["pos"].map(lambda j: "OF" if j >= 7 else "IF")
    p["half"] = p["game_pk"] % 2
    h = p.groupby(["season", "mlbam_id", "grp", "half"])[["runs", "opp"]].sum().unstack("half")
    h.columns = ["r0", "r1", "o0", "o1"]
    h = h[(h["o0"] >= 40) & (h["o1"] >= 40)].reset_index()
    s = p.groupby(["season", "mlbam_id", "grp"])[["runs", "opp"]].sum().reset_index()
    s = s[s["opp"] >= 200]
    tot = p.groupby(["season", "mlbam_id"])[["runs", "opp"]].sum().reset_index()
    tot = tot[tot["opp"] >= 200].merge(m, on=["season", "mlbam_id"])
    row = {"file": f.replace("fielding_plays_", "").replace(".parquet", "")}
    for grp in ("IF", "OF"):
        x = h[h["grp"] == grp]
        r = x["r0"].corr(x["r1"])
        row[f"{grp} split-half"] = f"{r:.3f} ({2 * r / (1 + r):.3f})"
        row[f"{grp} n"] = len(x)
        # validity on players mostly at this group
        g = s[s["grp"] == grp].merge(m, on=["season", "mlbam_id"])
        g = g[g["opp"] >= 0.8 * g.merge(tot, on=["season", "mlbam_id"])["opp_y"].to_numpy()]
        row[f"{grp} vs Statcast"] = f"{g['runs'].corr(g['statcast']):.3f}"
        row[f"{grp} vs DRS"] = f"{g['runs'].corr(g['drs']):.3f}"
    # per infield position: split-half on the position's own credit, 40+ chances each half
    hp = p.groupby(["season", "mlbam_id", "pos", "half"])[["runs", "opp"]].sum().unstack("half")
    hp.columns = ["r0", "r1", "o0", "o1"]
    hp = hp[(hp["o0"] >= 40) & (hp["o1"] >= 40)].reset_index()
    sp = p.groupby(["season", "mlbam_id", "pos"])[["runs", "opp"]].sum().reset_index()
    sp = sp[sp["opp"] >= 200]
    for j, name in ((3, "1B"), (4, "2B"), (5, "3B"), (6, "SS")):
        x = hp[hp["pos"] == j]
        r = x["r0"].corr(x["r1"])
        row[f"{name} split-half"] = f"{r:.3f} ({2 * r / (1 + r):.3f})"
        g = sp[sp["pos"] == j].merge(tot[["season", "mlbam_id", "opp"]],
                                     on=["season", "mlbam_id"], suffixes=("", "_all"))
        g = g[g["opp"] >= 0.8 * g["opp_all"]].merge(m, on=["season", "mlbam_id"])
        row[f"{name} vs Statcast / DRS"] = \
            f"{g['runs'].corr(g['statcast']):.3f} / {g['runs'].corr(g['drs']):.3f}"
    row["all vs Statcast"] = f"{tot['runs'].corr(tot['statcast']):.3f}"
    row["all vs DRS"] = f"{tot['runs'].corr(tot['drs']):.3f}"
    rows.append(row)
print(pd.DataFrame(rows).set_index("file").T.to_string())
print("\n(split-half: odd vs even games, in brackets stepped up to a full season)")
