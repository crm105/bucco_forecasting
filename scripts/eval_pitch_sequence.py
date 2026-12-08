"""Sequencing in the pitch-parts model (bucco.models.ml.pitch_sequence): pitch-level error, the
stuff / location / sequencing decomposition, its stability, and the ceiling against the frontier's
rate error (docs/R&D/pitch_sequencing.md).

1. Pitch level, for seasons graded both ways (scripts/build_pitch_sequence.py --baseline): log
   loss of each part on its own pitches and of the six-way outcome, contact-quality RMSE, with and
   without the setup inputs; first pitches of a plate appearance (no setup) apart.
2. Decomposition: spread across pitchers (MIN_PITCHES+) of pitching, stuff, location, sequencing
   and ordering, runs saved per 100 pitches, and their correlations; the extremes by name.
3. Stability: odd against even appearances within a season, and season to season (MIN_PITCHES+
   both), weighted by the smaller pitch count.
4. Ceiling: last season's grades (pitch_sequence.features: seql_ last graded season, seqa_ three
   seasons, shrunk) against the frontier's rate error the next season (production walk-forward
   predictions, pitchers.load_rate_all; 30+ IP; innings-weighted; centered by season): r and t
   pooled and by season, the R² share of error variance and the RMSE gain a linear correction on
   it could give at most; then that correction out of sample (each target season held out).

    uv run python scripts/eval_pitch_sequence.py
"""

from __future__ import annotations

import itertools

import duckdb
import numpy as np
import pandas as pd

from bucco.config import DUCKDB_PATH
from bucco.models.ml import pitch_sequence as ps
from bucco.models.ml import pitchers as mlp
from bucco.models.ml.core import SHORTENED

MIN_PITCHES = 300
GRADES = ["pitching", "stuff", "location", "sequencing", "ordering"]
EPS = 1e-6


def logloss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def six_way(d: pd.DataFrame, pre: str) -> np.ndarray:
    """Probability of the pitch's actual outcome class from the part probabilities as thrown."""
    sw, wh, cs, fo = (d[f"{pre}p_{c}"].to_numpy() for c in ("sw", "wh", "cs", "fo"))
    probs = {"ball": (1 - sw) * (1 - cs), "called": (1 - sw) * cs, "whiff": sw * wh,
             "foul": sw * (1 - wh) * fo, "play": sw * (1 - wh) * (1 - fo)}
    return np.select([d["cls"] == c for c in probs], list(probs.values()))


def pitch_level() -> None:
    seasons = sorted(int(f.stem.split("=")[1]) for f in ps.BASELINE_DIR.glob("season=*.parquet"))
    print("1. Pitch level: out-of-fold error without (base) and with (seq) the setup inputs\n")
    key = ["game_pk", "at_bat_number", "pitch_number"]
    rows = []
    for s in seasons:
        b = ps.load_pitches(s, ps.BASELINE_DIR)
        q = ps.load_pitches(s)
        cols = [*key, *ps.PARTS_AT]
        d = b.merge(q[cols], on=key, suffixes=("", "_s")).rename(
            columns={c: f"b_{c}" for c in ps.PARTS_AT})
        d = d.rename(columns={f"{c}_s": f"s_{c}" for c in ps.PARTS_AT})
        swing = d["cls"].isin(["whiff", "foul", "play"])
        sets = {"swing": (d.index >= 0, "p_sw", swing.astype(float)),
                "whiff | swing": (swing, "p_wh", (d["cls"] == "whiff").astype(float)),
                "called | take": (~swing, "p_cs", (d["cls"] == "called").astype(float)),
                "foul | contact": (d["cls"].isin(["foul", "play"]), "p_fo",
                                   (d["cls"] == "foul").astype(float))}
        for label, part in (("all pitches", d["pitch_number"] > 0),
                            ("after the first", d["pitch_number"] > 1),
                            ("first pitches", d["pitch_number"] == 1)):
            row = {"season": s, "pitches": label}
            for name, (m, col, y) in sets.items():
                m = np.asarray(m) & part.to_numpy()
                lb = logloss(y[m].to_numpy(), d.loc[m, f"b_{col}"].to_numpy())
                lq = logloss(y[m].to_numpy(), d.loc[m, f"s_{col}"].to_numpy())
                row[name] = f"{lb:.4f} {(lq / lb - 1):+.2%}"
            dd = d[part]
            lb = float(-np.mean(np.log(np.clip(six_way(dd, "b_"), EPS, 1))))
            lq = float(-np.mean(np.log(np.clip(six_way(dd, "s_"), EPS, 1))))
            row["six-way"] = f"{lb:.4f} {(lq / lb - 1):+.2%}"
            bip = dd["qv"].notna()
            eb = np.sqrt(np.mean((dd.loc[bip, "qv"] - dd.loc[bip, "b_p_q"]) ** 2))
            eq = np.sqrt(np.mean((dd.loc[bip, "qv"] - dd.loc[bip, "s_p_q"]) ** 2))
            row["contact RMSE"] = f"{eb:.4f} {(eq / eb - 1):+.2%}"
            row["n"] = int(part.sum())
            rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n   (each cell: base log loss, then the change with setups; lower is better)\n")


def names() -> pd.Series:
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        p = con.sql("select mlbam_id, player_name from staging.stg_mlb__people").df()
    return p.drop_duplicates("mlbam_id").set_index("mlbam_id")["player_name"]


def wcorr(x, y, w) -> float:
    x, y, w = (np.asarray(v, float) for v in (x, y, w))
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    return float(np.average((x - mx) * (y - my), weights=w)
                 / np.sqrt(np.average((x - mx) ** 2, weights=w)
                           * np.average((y - my) ** 2, weights=w)))


def decomposition(g: pd.DataFrame) -> None:
    big = g[g["n"] >= MIN_PITCHES]
    print(f"2. Decomposition, runs saved per 100 pitches ({MIN_PITCHES}+ pitches; "
          f"{len(big)} pitcher-seasons)\n")
    sd = big.groupby("season")[GRADES].std()
    print("   Spread across pitchers (sd) by season:")
    print(sd.to_string(float_format=lambda v: f"{v:.3f}"))
    print("\n   Correlations across pitcher-seasons:")
    print(big[GRADES].corr().to_string(float_format=lambda v: f"{v:+.2f}"))
    nm = names()
    last = big[big["season"] == big["season"].max()].copy()
    last["name"] = last["mlbam_id"].map(nm)
    for c in ("sequencing", "ordering"):
        top = last.nlargest(8, c)[["name", "n", "pitching", "stuff", "location", c]]
        low = last.nsmallest(5, c)[["name", "n", "pitching", "stuff", "location", c]]
        print(f"\n   {int(last['season'].max())}, highest and lowest {c}:")
        print(pd.concat([top, low]).to_string(index=False, float_format=lambda v: f"{v:+.2f}"))
    print()


def halves() -> pd.DataFrame:
    """Per pitcher-season and half (odd / even appearances): pitches and grade means."""
    out = []
    for f in sorted((ps.OUT_DIR / "pitches").glob("season=*.parquet")):
        p = pd.read_parquet(f, columns=["season", "mlbam_id", "game_date", "game_pk",
                                        *ps.VALUES])
        games = p[["season", "mlbam_id", "game_date", "game_pk"]].drop_duplicates() \
            .sort_values(["game_date", "game_pk"])
        games["half"] = games.groupby(["season", "mlbam_id"]).cumcount() % 2
        p = p.merge(games, on=["season", "mlbam_id", "game_date", "game_pk"])
        h = p.groupby(["season", "mlbam_id", "half"]).agg(
            n=("pitching", "size"), **{c: (c, "mean") for c in ps.VALUES}).reset_index()
        out.append(h)
    h = pd.concat(out, ignore_index=True)
    h["location"] = h["no_seq"] - h["stuff"]
    h["sequencing"] = h["pitching"] - h["no_seq"]
    h["ordering"] = h["pitching"] - h["own_order"]
    for c in GRADES:
        h[c] *= 100
    return h


def stability(g: pd.DataFrame) -> None:
    print("3. Stability\n")
    h = halves()
    w = h.pivot_table(index=["season", "mlbam_id"], columns="half", values=["n", *GRADES])
    w = w[(w[("n", 0)] >= MIN_PITCHES / 2) & (w[("n", 1)] >= MIN_PITCHES / 2)]
    wt = np.minimum(w[("n", 0)], w[("n", 1)])
    row = {c: wcorr(w[(c, 0)], w[(c, 1)], wt) for c in GRADES}
    print(f"   Odd against even appearances, same season ({len(w)} pitcher-seasons, "
          f"{MIN_PITCHES // 2}+ pitches each half):")
    print("   " + "  ".join(f"{c} {v:.2f}" for c, v in row.items()))
    seasons = sorted(g["season"].unique())
    nxt = dict(itertools.pairwise(seasons))
    a = g.assign(nxt=g["season"].map(nxt)).merge(
        g, left_on=["nxt", "mlbam_id"], right_on=["season", "mlbam_id"], suffixes=("", "_n"))
    a = a[(a["n"] >= MIN_PITCHES) & (a["n_n"] >= MIN_PITCHES)]
    wt = np.minimum(a["n"], a["n_n"])
    row = {c: wcorr(a[c], a[f"{c}_n"], wt) for c in GRADES}
    print(f"   Season to season ({len(a)} pairs, {MIN_PITCHES}+ pitches both):")
    print("   " + "  ".join(f"{c} {v:.2f}" for c, v in row.items()))
    by = {s: wcorr(x["sequencing"], x["sequencing_n"], np.minimum(x["n"], x["n_n"]))
          for s, x in a.groupby("season")}
    print("   Sequencing season to season, by first season: "
          + "  ".join(f"{s} {v:+.2f}" for s, v in by.items()))
    print()


def ceiling() -> None:
    print("4. Ceiling: last season's grades against the frontier's rate error next season "
          "(30+ IP)\n")
    rate, _ = mlp.frames()
    pred = mlp.load_rate_all().rename(columns={"ml_runs9": "pred"})
    x = rate[["season", "mlbam_id", "y", "vol"]].merge(pred, on=["season", "mlbam_id"])
    x = x[(x["vol"] >= mlp.MIN_RATE_IP) & x["y"].notna() & (x["season"] >= 2016)
          & ~x["season"].isin(SHORTENED)].copy()
    for c in ("y", "pred"):
        x[c] = x[c] - (x[c] * x["vol"]).groupby(x["season"]).transform("sum") \
            / x["vol"].groupby(x["season"]).transform("sum")
    x["e"] = x["y"] - x["pred"]
    f = ps.features()
    x = x.merge(f, on=["season", "mlbam_id"], how="left")
    cand = [*ps.SEQ_FEATURES, "seql_stuff", "seql_location", "seql_pitching"]
    x[cand] = x[cand].fillna(0.0)          # no graded pitches: league average, as shrunk
    n = len(x)
    base = np.sqrt(np.average(x["e"] ** 2, weights=x["vol"]))
    print(f"   {n} pitcher-seasons, {x['season'].min()}-{x['season'].max()}; "
          f"frontier RMSE {base:.4f}")
    print(f"   {'input':<18}{'r':>7}{'t':>7}{'R²':>9}{'max RMSE gain':>15}   r by season")
    for c in cand:
        r = wcorr(x[c], x["e"], x["vol"])
        t = r * np.sqrt((n - 2) / (1 - r ** 2))
        by = "  ".join(f"{wcorr(g[c], g['e'], g['vol']):+.2f}" for _, g in x.groupby("season"))
        print(f"   {c:<18}{r:>+7.3f}{t:>+7.1f}{r ** 2:>9.4f}{np.sqrt(1 - r ** 2) - 1:>+15.2%}   "
              f"{by}")
    # a linear correction on the sequencing inputs, each target season held out
    use = ps.SEQ_FEATURES
    corr = np.zeros(n)
    for s in x["season"].unique():
        tr, te = x["season"] != s, x["season"] == s
        X = np.column_stack([np.ones(tr.sum()), x.loc[tr, use]])
        sw = np.sqrt(x.loc[tr, "vol"].to_numpy())
        b = np.linalg.lstsq(X * sw[:, None], x.loc[tr, "e"].to_numpy() * sw, rcond=None)[0]
        corr[te.to_numpy()] = np.column_stack([np.ones(te.sum()), x.loc[te, use]]) @ b
    after = np.sqrt(np.average((x["e"] - corr) ** 2, weights=x["vol"]))
    print(f"\n   Linear correction on {', '.join(use)}, each season held out: RMSE "
          f"{base:.4f} -> {after:.4f} ({after / base - 1:+.2%})")
    by = {s: (np.sqrt(np.average(g["e"] ** 2, weights=g["vol"])),
              np.sqrt(np.average((g["e"] - corr[g.index.to_numpy()]) ** 2, weights=g["vol"])))
          for s, g in x.reset_index(drop=True).groupby("season")}
    better = sum(a > b for a, b in by.values())
    print(f"   better in {better} of {len(by)} seasons")


def main() -> None:
    pitch_level()
    g = ps.load_grades()
    decomposition(g)
    stability(g)
    ceiling()


if __name__ == "__main__":
    main()
