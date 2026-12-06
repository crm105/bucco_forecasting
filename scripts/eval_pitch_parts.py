"""Pitch-parts grades (bucco.models.ml.pitch_parts) against pitch value version 2's
(docs/R&D/stuff_models.md, "Predict the parts of a pitch's value"). No pitcher fit.

Grades per pitcher-season, each centered on its season (pitch-weighted):
* v2: runs saved per 100 pitches at the pitch's location (pitching) and over league locations
  (stuff);
* parts: the same from the recombined parts, and the parts over league locations: swings,
  whiffs and called strikes per pitch, contact quality (q).

1. Reliability: split halves (odd and even games, pitchers with 200+ pitches in each half,
   Spearman-Brown not applied) and next season (300+ pitches both seasons).
2. Prediction, last season's grades (shrunk by SHRINK pitches) for target season t (2021 reads
   2019), pitchers with 30+ IP, IP-weighted, each target season held out in turn:
   * the frontier rate model's walk-forward residual (production, centered by season);
   * strikeouts and walks per batter faced, beside last season's rate;
3. strikeouts and walks again, beside the frontier's own inputs for them (RICH: multi-season
   shrunk rates and Statcast whiff, chase, zone-contact, strikeout and walk percentages),
   without target 2021, whose last-season inputs come from shortened 2020 and break a linear
   fit when it is held out.

    uv run python scripts/eval_pitch_parts.py
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from bucco.config import DUCKDB_PATH
from bucco.models.ml import pitch_parts as pp
from bucco.models.ml import pitch_value_v2 as v2
from bucco.models.ml import pitchers as mlp

SHRINK = 300.0
MIN_IP = 30.0
RICH = ["s600r_k700", "s600r_bb700", "s1200r_k700", "s1200r_bb700",
        "sc1_whiff_percent", "sc1_oz_swing_percent", "sc1_z_swing_percent",
        "sc1_iz_contact_percent", "sc1_k_percent", "sc1_bb_percent", "scavg_whiff_percent",
        "scavg_oz_swing_percent", "scavg_iz_contact_percent", "scavg_k_percent",
        "scavg_bb_percent"]


def per_pitch(season: int) -> pd.DataFrame:
    a = pd.read_parquet(pp.PITCHES_OUT / f"season={season}.parquet")
    b = pd.read_parquet(v2.PITCHES_OUT / f"season={season}.parquet",
                        columns=["game_pk", "at_bat_number", "pitch_number", "pitching", "stuff"])
    b = b.rename(columns={"pitching": "v2_pitching", "stuff": "v2_stuff"})
    a = a.rename(columns={"pitching": "pp_pitching", "stuff": "pp_stuff"})
    return a.merge(b, on=["game_pk", "at_bat_number", "pitch_number"])


GRADES = ["v2_pitching", "v2_stuff", "pp_pitching", "pp_stuff", "sw", "wh", "cs", "q"]


def seasons_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(pitcher-season grades, split-half reliability by grade)."""
    rows, halves = [], []
    for f in sorted(pp.PITCHES_OUT.glob("season=*.parquet")):
        s = int(f.stem.split("=")[1])
        p = per_pitch(s)
        for c in GRADES:
            p[c] = p[c] - p[c].mean()
        g = p.groupby("mlbam_id")
        t = g[GRADES].mean().assign(n=g.size(), season=s)
        rows.append(t.reset_index())
        h = p.assign(half=p["game_pk"] % 2).groupby(["mlbam_id", "half"])
        hm = h[GRADES].mean().unstack("half")
        hn = h.size().unstack("half")
        ok = (hn[0] >= 200) & (hn[1] >= 200)
        halves.append({c: hm.loc[ok, (c, 0)].corr(hm.loc[ok, (c, 1)]) for c in GRADES}
                      | {"season": s, "pitchers": int(ok.sum())})
    return pd.concat(rows, ignore_index=True), pd.DataFrame(halves).set_index("season")


def wls(x, y, w):
    xs = np.c_[np.ones(len(x)), x] * np.sqrt(w)[:, None]
    return np.linalg.lstsq(xs, y * np.sqrt(w), rcond=None)[0]


def held_out(x: pd.DataFrame, y: str, cols: list[str], targets) -> float:
    """Held-out-season RMSE (IP-weighted) of y on cols."""
    pred = pd.Series(0.0, x.index)
    for t in targets:
        tr, te = x["season"] != t, x["season"] == t
        b = wls(x.loc[tr, cols].to_numpy(), x.loc[tr, y].to_numpy(), x.loc[tr, "vol"].to_numpy())
        pred[te] = np.c_[np.ones(te.sum()), x.loc[te, cols]] @ b
    return float(np.sqrt(np.average((x[y] - pred) ** 2, weights=x["vol"])))


def main() -> None:
    g, halves = seasons_table()
    print("1. Split-half reliability (odd vs even games, 200+ pitches each half):")
    print(halves.round(3).to_string())
    print("mean:", halves[GRADES].mean().round(3).to_dict())
    nx = g.merge(g.assign(season=g["season"] - 1 - (g["season"] == 2021)),
                 on=["season", "mlbam_id"], suffixes=("", "_n"))
    nx = nx[(nx["n"] >= 300) & (nx["n_n"] >= 300)]
    print(f"\nNext-season correlation (300+ pitches both, {len(nx)} pairs):")
    print({c: round(nx[c].corr(nx[f"{c}_n"]), 3) for c in GRADES})

    # inputs for the target season: last season's grades, shrunk
    lag = g.copy()
    for c in GRADES:
        lag[c] = lag[c] * lag["n"] / (lag["n"] + SHRINK)
    lag["season"] = lag["season"] + 1 + (lag["season"] == 2019)
    rate, _ = mlp.frames()
    res = rate[rate["y"].notna() & (rate["vol"] >= MIN_IP)][["season", "mlbam_id", "y", "vol"]] \
        .merge(mlp.load_rate_all(), on=["season", "mlbam_id"])
    for c in ("y", "ml_runs9"):
        res[c] = res[c] - (res[c] * res["vol"]).groupby(res["season"]).transform("sum") \
            / res["vol"].groupby(res["season"]).transform("sum")
    res["res"] = res["y"] - res["ml_runs9"]
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        ps = con.sql("select season, mlbam_id, so / bf as k, (bb + coalesce(hbp, 0)) / bf as bb,"
                     " bf from marts.player_pitching_seasons where bf > 0").df()
    prev = ps.assign(season=ps["season"] + 1 + (ps["season"] == 2019)).rename(
        columns={"k": "k_prev", "bb": "bb_prev", "bf": "bf_prev"})
    x = res.merge(lag, on=["season", "mlbam_id"]).merge(ps, on=["season", "mlbam_id"]) \
        .merge(prev, on=["season", "mlbam_id"], how="left")
    x = x[x["bf_prev"].fillna(0) >= 100]
    targets = sorted(x["season"].unique())
    print(f"\n2. Prediction, target seasons {targets[0]}-{targets[-1]}, {len(x)} pitcher-seasons "
          f"({MIN_IP:.0f}+ IP, 100+ BF the season before)")
    sets = {"none": [], "v2 (pitching, stuff)": ["v2_pitching", "v2_stuff"],
            "parts (pitching, stuff)": ["pp_pitching", "pp_stuff"],
            "parts components (sw, wh, cs, q)": ["sw", "wh", "cs", "q"],
            "parts all": ["pp_pitching", "pp_stuff", "sw", "wh", "cs", "q"],
            "v2 + parts all": ["v2_pitching", "v2_stuff", "pp_pitching", "pp_stuff", "sw", "wh",
                               "cs", "q"]}
    out = {}
    for name, cols in sets.items():
        row = {}
        row["frontier residual"] = held_out(x, "res", cols, targets) if cols else \
            float(np.sqrt(np.average(x["res"] ** 2, weights=x["vol"])))
        for k in ("k", "bb"):
            row[f"{k} rate (with last {k})"] = held_out(x, k, [f"{k}_prev", *cols], targets)
        out[name] = row
    t = pd.DataFrame(out).T
    print(t.iloc[:1].round(4).to_string())
    print((t.iloc[1:] / t.iloc[0] - 1).map("{:+.2%}".format).to_string())

    # 3. strikeouts and walks beside the frontier's own inputs for them
    rich = [c for c in RICH if c in rate.columns]
    x = x.merge(rate[["season", "mlbam_id", *rich]], on=["season", "mlbam_id"], how="left")
    x = x[x["season"] != 2021]     # its last-season Statcast is shortened 2020's
    x[rich] = x[rich].fillna(x[rich].mean())
    targets = [t for t in targets if t != 2021]
    print("\n3. Strikeout and walk rate beside frontier-style inputs (last rate, shrunk "
          "multi-season rates, Statcast whiff, chase, zone contact, K% and BB%):")
    out = {}
    for k in ("k", "bb"):
        b0 = held_out(x, k, [f"{k}_prev"], targets)
        b1 = held_out(x, k, [f"{k}_prev", *rich], targets)
        row = {"frontier-style vs last rate": f"{b1 / b0 - 1:+.2%}"}
        for name in ("v2 (pitching, stuff)", "parts all", "v2 + parts all"):
            r = held_out(x, k, [f"{k}_prev", *rich, *sets[name]], targets)
            row[f"+ {name}"] = f"{r / b1 - 1:+.2%}"
        out[k] = row
    print(pd.DataFrame(out).to_string())


if __name__ == "__main__":
    main()
