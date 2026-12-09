"""First-base receiving: errors on teammates' throws, credited to the first baseman.

    uv run python scripts/fielding_play_model/receiving.py

Throws: ground balls (no bunts) fielded by the pitcher, second baseman, third baseman or
shortstop that became a ground out or double play, or reached on a throwing or missed-catch
error. Expected error rate: the season's rate for throws from that position, by exit-velocity
band (hard grounders give less time and harder throws). Receiving runs for the first baseman on
the field (fielder_3) = 0.70 x (expected - actual errors), 0.70 being the run gap between an
out and reaching on an error (Statcast delta_run_exp, plays_v3.py). Seasons 2016-2026.
Reports the size (sd runs per player-season, 300+ throws), split-half reliability (odd vs even
games), year-to-year, and whether adding it to the play measure brings first basemen's play
credit closer to DRS and Statcast the same season.
"""
import duckdb
import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR, DUCKDB_PATH

RUNS = 0.70
SEASONS = range(2016, 2027)
rows = []
for s in SEASONS:
    d = pd.read_parquet(CACHE_DIR / "savant" / "pitches" / f"season={s}.parquet",
                        columns=["type", "events", "des", "bb_type", "hit_location",
                                 "launch_speed", "game_pk", "fielder_3"])
    d = d[(d["type"] == "X") & (d["bb_type"] == "ground_ball")
          & d["hit_location"].isin([1, 4, 5, 6])
          & ~d["des"].str.contains("bunt", case=False, na=False)]
    err = (d["events"] == "field_error") & d["des"].str.contains(
        "throwing error|missed catch error", case=False, na=False)
    ok = d["events"].isin(["field_out", "grounded_into_double_play", "double_play"])
    d = d[err | ok].assign(err=err[err | ok].astype(float), season=s)
    rows.append(d)
t = pd.concat(rows).dropna(subset=["fielder_3"])
t["ev"] = pd.cut(t["launch_speed"], [0, 80, 95, 105, 200]).astype(str)
t["exp"] = t.groupby(["season", "hit_location", "ev"])["err"].transform("mean")
t["runs"] = RUNS * (t["exp"] - t["err"])
t["mlbam_id"] = t["fielder_3"].astype("int64")
print(f"throws {len(t):,}; error rate {t['err'].mean():.2%}; per season per team "
      f"{t.groupby('season')['err'].sum().mean() / 30:.1f} errors")

p = t.groupby(["season", "mlbam_id"], as_index=False).agg(runs=("runs", "sum"),
                                                          throws=("err", "size"))
big = p[p["throws"] >= 300]
print(f"first baseman-seasons with 300+ throws: {len(big)}; receiving runs sd "
      f"{big['runs'].std():.2f}, range {big['runs'].min():.1f} to {big['runs'].max():.1f}")
t["half"] = t["game_pk"] % 2
h = t.groupby(["season", "mlbam_id", "half"]).agg(r=("runs", "sum"), n=("err", "size")) \
    .unstack("half")
h.columns = ["r0", "r1", "n0", "n1"]
h = h[(h["n0"] >= 150) & (h["n1"] >= 150)]
r = (h["r0"] / h["n0"]).corr(h["r1"] / h["n1"])
print(f"split-half reliability (150+ throws each half, n {len(h)}): {r:.3f}, full season "
      f"{2 * r / (1 + r):.3f}")
y = big.assign(rate=big["runs"] / big["throws"])
yy = y.merge(y.assign(season=y["season"] - 1), on=["season", "mlbam_id"])
print(f"year-to-year (300+ throws both): {yy['rate_x'].corr(yy['rate_y']):.3f}, n {len(yy)}")

# does receiving bring first basemen's play credit closer to DRS / Statcast?
plays = pd.read_parquet(CACHE_DIR / "derived" / "fielding_plays_v4.parquet",
                        columns=["season", "mlbam_id", "pos", "made", "out", "q_park",
                                 "pout_park", "opp"])
plays["credit"] = 0.8 * (plays["made"] * (1 - plays["pout_park"])).where(plays["out"] == 1,
                                                                         -plays["q_park"])
pl = plays.assign(first=plays["opp"].where(plays["pos"] == 3, 0.0)).groupby(
    ["season", "mlbam_id"], as_index=False)[["credit", "opp", "first"]].sum()
pl = pl[pl["first"] >= 0.8 * pl["opp"]]
with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
    m = con.sql("select b.season, b.mlbam_id, b.pa, f.fielding_runs as statcast, "
                "d.drs_runs as drs from marts.player_batting_seasons b "
                "left join staging.stg_savant__fielding f using (season, mlbam_id) "
                "left join staging.stg_bref__fielding d using (season, mlbam_id) "
                "where not b.is_pitcher and b.pa > 0").df()
lg = m.groupby("season")["drs"].sum() / m.groupby("season")["pa"].sum()
m["drs"] = m["drs"] - m["pa"] * m["season"].map(lg)
x = pl.merge(p, on=["season", "mlbam_id"]).merge(m, on=["season", "mlbam_id"]) \
    .dropna(subset=["statcast", "drs"])
x = x[x["pa"] >= 200]
x["with"] = x["credit"] + x["runs"]
print(f"\nfirst basemen, same season (n {len(x)}, 200+ PA):")
for c, label in (("credit", "play"), ("runs", "receiving alone"), ("with", "play + receiving")):
    print(f"  {label:18s} vs DRS {x[c].corr(x['drs']):.3f}   vs Statcast "
          f"{x[c].corr(x['statcast']):.3f}   sd {x[c].std():.2f} runs")
print(f"  receiving vs DRS given play (partial): "
      f"{np.corrcoef(x['runs'], x['drs'] - np.polyval(np.polyfit(x['credit'], x['drs'], 1), x['credit']))[0, 1]:.3f}")
