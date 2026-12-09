"""How much fielding credit comes from teammates' outs (docs/R&D/fielding_play_model.md).

    uv run python scripts/fielding_play_model/teammate_outs.py

On balls that became outs, how often the fielder who started the out was not the one the model
(with the park) favoured, and by position, the runs each fielder is debited for outs his
teammates made under the made - q credit (removed by the teammate-outs-free credit).
"""
import pandas as pd

from bucco.config import CACHE_DIR

RUNS_PER_OUT = 0.8
p = pd.read_parquet(CACHE_DIR / "derived" / "fielding_plays_v2.parquet",
                    columns=["ball", "season", "mlbam_id", "pos", "made", "out", "q_park"])
outs = p[p["out"] == 1]
fav = outs.loc[outs.groupby("ball")["q_park"].idxmax(), ["ball", "pos"]].rename(
    columns={"pos": "favoured"})
maker = outs[outs["made"] == 1][["ball", "pos", "q_park"]].rename(
    columns={"pos": "maker", "q_park": "q_maker"})
m = fav.merge(maker, on="ball")
print(f"outs: {len(m):,}; started by someone other than the favoured fielder: "
      f"{(m['favoured'] != m['maker']).mean():.1%}")
print("\nwhere the favoured fielder is not the one who started the out (share of those outs):")
x = m[m["favoured"] != m["maker"]]
print(pd.crosstab(x["favoured"], x["maker"], normalize=True).round(3).to_string())

deb = outs[outs["made"] == 0].groupby(["season", "mlbam_id", "pos"])["q_park"].sum()
deb = (RUNS_PER_OUT * deb).rename("teammate_out_debit").reset_index()
tot = deb.groupby(["season", "mlbam_id"])["teammate_out_debit"].sum()
print("\nruns debited per player-season for teammates' outs:")
print(tot.describe().round(2).to_string())
print("\nby position (mean runs per player-season at that position):")
print(deb.groupby("pos")["teammate_out_debit"].agg(["mean", "std"]).round(2).to_string())
