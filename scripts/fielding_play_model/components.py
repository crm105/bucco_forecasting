"""Each piece of the play measure against its Statcast and DRS counterpart, same season.

    uv run python scripts/fielding_play_model/components.py

Pieces, from the plays files in data/cache/derived (each file is the one before plus rows):
outs credit (v4: the ballpark, teammates' outs free), receiving split (v4r rows), double plays
(v4rd rows), outfield arms (v4rda rows). Counterparts: Statcast range_runs (outs above average
in runs; outs credit), receiving_1b_runs (first basemen's side of the split), dp_runs, arm_runs; Baseball-Reference DRS total (no
double plays or arms), runs_infield (double plays) and runs_outfield (arms). Player-seasons
2016-2026, non-catchers, 150+ chances in the piece's positions; Pearson correlation.
"""
import duckdb
import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR, DUCKDB_PATH

D = CACHE_DIR / "derived"
COLS = ["season", "mlbam_id", "pos", "made", "out", "q_park", "pout_park", "opp"]
v4 = pd.read_parquet(D / "fielding_plays_v4.parquet", columns=COLS)
n = {f: len(pd.read_parquet(D / f"fielding_plays_{f}.parquet", columns=["season"]))
     for f in ("v4r", "v4rd")}
full = pd.read_parquet(D / "fielding_plays_v4rda.parquet", columns=[*COLS, "adj"])
rec = full.iloc[len(v4):n["v4r"]]
pieces = {"receiving": rec[rec["pos"] == 3],                 # the first baseman's side
          "double plays": full.iloc[n["v4r"]:n["v4rd"]], "arms": full.iloc[n["v4rd"]:]}
out = v4.assign(r=0.8 * (v4["made"] * (1 - v4["pout_park"])).where(v4["out"] == 1,
                                                                    -v4["q_park"]))
agg = {"outs credit": out.groupby(["season", "mlbam_id"]).agg(r=("r", "sum"), opp=("opp", "sum"))}
for k, p in pieces.items():
    agg[k] = p.assign(r=0.8 * p["adj"].fillna(0.0)).groupby(["season", "mlbam_id"])[["r"]].sum()
opp = out.groupby(["season", "mlbam_id"])["opp"].sum()
with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
    y = con.sql("select f.season, f.mlbam_id, f.range_runs, f.receiving_1b_runs, f.dp_runs, "
                "f.arm_runs, d.drs_runs, d.drs_infield_runs, d.drs_outfield_runs "
                "from staging.stg_savant__fielding f join staging.stg_bref__fielding d "
                "using (season, mlbam_id)").df().set_index(["season", "mlbam_id"])
PAIRS = {"outs credit": ("range_runs", "drs_runs"), "receiving": ("receiving_1b_runs", None),
         "double plays": ("dp_runs", "drs_infield_runs"),
         "arms": ("arm_runs", "drs_outfield_runs")}
rows = []
for k, (sc, drs) in PAIRS.items():
    x = agg[k][["r"]].join(opp).join(y, how="inner")
    x = x[(x["opp"] >= 150) & (x["r"] != 0)]
    rows.append({"piece": k, "n": len(x), "sd ours": x["r"].std(), "sd Statcast": x[sc].std(),
                 "r Statcast": x["r"].corr(x[sc]),
                 "r DRS part": x["r"].corr(x[drs]) if drs else np.nan,
                 "r Statcast vs DRS": x[sc].corr(x[drs]) if drs else np.nan})
print(pd.DataFrame(rows).set_index("piece").round(3).to_string())
