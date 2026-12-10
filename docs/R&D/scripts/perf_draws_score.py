"""Score and describe the uncapped / performance-draw variants (perf_draws_run.py).

1. Wins backtest against production (learned PA, ml_il_sim_depth).
2. Player error (projection_report.player_table).
3. Mean playing time over the draws against learned and actual, by learned playing time and by
   projected quality.
4. Spread: each draw's playing time minus learned, against actual minus learned (rostered
   players, 0 if they did not play), by learned playing time.
5. Team totals: playing time to listed players against what listed players really got.
"""
import pickle

import numpy as np
import pandas as pd

from bucco.config import DUCKDB_PATH
from bucco.evaluate import backtest, metrics
from bucco.evaluate import projection_report as pr
from bucco.models.ml.projections import load_ml_data
from bucco.models.player_inputs import IL_SIMS, preseason_rosters

OUT = DUCKDB_PATH.parent / "cache" / "derived" / "ablations"
PROJ = DUCKDB_PATH.parent / "cache" / "derived" / "player_projections"
VARIANTS = ["pd_capped", "pd_uncapped", "pd_perf"]
BASE = "abl_no_lineup"           # identical to production (learned PA)
SPEC = {"batting": ("pa", 600.0, [0, 100, 250, 400, 550, 800]),
        "pitching": ("ip", 180.0, [0, 20, 50, 90, 140, 260])}
f2 = {"float_format": lambda x: f"{x:.2f}"}


def wins():
    prod = backtest.load_results(models=["ml_il_sim_depth"]).assign(model="production")
    res = pd.concat([prod] + [pd.read_parquet(OUT / f"{m}.parquet") for m in VARIANTS])
    res = res[(res["season"] >= 2012) & ~res["season"].isin(metrics.SHORTENED_SEASONS)]
    err = (res["pred_win_pct"] - res["actual_win_pct"]) * 162
    mse = (err ** 2).groupby([res["model"], res["season"]]).mean().unstack("model")
    rows = {}
    for m in ["production", *VARIANTS]:
        s = metrics.score(res[res["model"] == m])
        row = {"wins RMSE": s["rmse"], "MAE": s["mae"], "80% cover": s["cover_80"]}
        if m != "production":
            d = mse[m] - mse["production"]
            row |= {"better seasons": int((d < 0).sum()),
                    "t": d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))}
        rows[m] = row
    print("1. Wins backtest, 2012-2026 without 2020\n", pd.DataFrame(rows).T.to_string(**f2))


def main():
    wins()
    actual = pr.load_actual()
    pop = pr.population(actual, preseason_rosters("mlb_org"))
    projs = {}
    for m in [BASE, *VARIANTS]:
        with open(PROJ / f"{m}.pkl", "rb") as f:
            projs[m] = {k: v for k, v in pickle.load(f).items() if isinstance(v, pd.DataFrame)}
    print("\n2. Player error")
    for part in ("Hitters", "Pitchers"):
        t = pd.DataFrame({m: pr.player_table(p, actual, pop).loc[part] for m, p in projs.items()}).T
        print(part, "\n", t.dropna(axis=1, how="all").to_string(**f2))
    print("\nTeam WAR error")
    seasons = sorted(set(projs[BASE]["batting"]["season"]) - {2020})
    print(pd.DataFrame({m: pr.decomposition(p, actual, seasons).iloc[0]
                        for m, p in projs.items()}).T.to_string(**f2))

    data = load_ml_data(IL_SIMS)
    learned = {"batting": data.batters[["season", "mlbam_id", "team_id", "pa"]]
               .rename(columns={"pa": "learned"}),
               "pitching": data.pitchers[["season", "mlbam_id", "team_id", "ip"]]
               .rename(columns={"ip": "learned"})}
    draws = {m: pd.read_parquet(OUT / f"{m}_draws.parquet") for m in VARIANTS}
    for part, (vol, per, bins) in SPEC.items():
        act = actual[actual["part"] == part].groupby(["season", "mlbam_id"])["playing_time"].sum()
        base = learned[part].drop_duplicates(["season", "mlbam_id"])
        base = base[base["season"].isin(seasons)]
        keys = ["season", "mlbam_id"]
        base = base.merge(act.rename("actual").reset_index(), on=keys, how="left")
        rate = (projs[BASE][part].drop_duplicates(keys).set_index(keys)["rate"] * per)
        base = base.merge(rate.rename("quality").reset_index(), on=keys, how="left")
        for m, dr in draws.items():
            x = dr[(dr["part"] == part) & dr["season"].isin(seasons)]
            x = x.drop_duplicates([*keys, "draw"])
            base = base.merge(x.groupby(keys)["pt"].mean().rename(m).reset_index(), on=keys,
                              how="left")
        base = base.fillna({"actual": 0.0, **dict.fromkeys(VARIANTS, 0.0)})
        base["learned bin"] = pd.cut(base["learned"], bins, include_lowest=True)
        qb = [-99, 0, 1, 2, 3, 99] if part == "batting" else [-99, 0, 0.5, 1.5, 3, 99]
        base["quality bin"] = pd.cut(base["quality"], qb)
        cols = ["learned", "actual", *VARIANTS]
        print(f"\n3. {part}: mean {vol.upper()} per player (rostered, 0 if none)")
        for by in ("learned bin", "quality bin"):
            g = base.groupby(by, observed=True)
            print(g[cols].mean().round(1).assign(n=g.size()).to_string())
        print("   RMSE vs actual: " + ", ".join(
            f"{c} {np.sqrt(((base[c] - base['actual']) ** 2).mean()):.1f}"
            for c in ["learned", *VARIANTS]))

        print(f"\n4. {part}: spread of {vol.upper()} minus learned (sd; 10th / 50th / 90th)")
        rows = {}
        b = base.set_index(["season", "mlbam_id"])
        real = b["actual"] - b["learned"]
        for lb, idx in b.groupby("learned bin", observed=True).groups.items():
            r = {"actual": real.loc[idx]}
            for m, dr in draws.items():
                x = dr[(dr["part"] == part)].drop_duplicates(["season", "mlbam_id", "draw"])
                x = x.set_index(["season", "mlbam_id"])
                x = x[x.index.isin(idx)]
                r[m] = x["pt"] - b.loc[x.index, "learned"].to_numpy()
            rows[str(lb)] = {k: f"{v.std():.0f} ({v.quantile(.1):.0f}/{v.quantile(.5):.0f}/"
                                f"{v.quantile(.9):.0f})" for k, v in r.items()}
        print(pd.DataFrame(rows).T.to_string())

        print(f"\n5. {part}: team {vol.upper()} to listed players (mean per team-season)")
        tot = {"actual": base.groupby(["season", "team_id"])["actual"].sum(),
               "learned": base.groupby(["season", "team_id"])["learned"].sum()}
        for m in VARIANTS:
            tot[m] = base.groupby(["season", "team_id"])[m].sum()
        print(pd.DataFrame(tot).agg(["mean", "std"]).round(0).to_string())


if __name__ == "__main__":
    main()
