"""Pitch-parts grades as pitcher rate inputs (docs/R&D/stuff_models.md, "Predict the parts of a
pitch's value"). Rate model only (the innings model is not refitted).

Variants of the production rate fit (pitchers.PRODUCTION_EXTRA inputs, trained on everyone who
pitched, early stopping off), against production's saved walk-forward predictions:
* parts: production inputs plus the parts grades;
* parts_no_statcast: the raw Statcast pitcher inputs (features.statcast("pitcher"): contact
  against, whiff and chase rates, speed, spin and break) replaced by the parts grades. A tie here
  is a simplification: fewer, sharper inputs.

Parts inputs for target season t, from bucco.models.ml.pitch_parts grades (pitch-weighted,
centered on each season): for the recombined stuff and pitching values and the parts (swings,
whiffs and called strikes per pitch, contact quality), last graded season's grade shrunk by
SHRINK pitches (ppl_*) and the pitch-weighted average of the last three graded seasons shrunk
the same (ppa_*), with pitches graded (ppl_n, ppa_n). 2020 has no grades (2021 reads 2019).
Grades start in 2015, so targets before 2016 have none: they are production's, not refitted.

Scored: rate RMSE (runs per 9, centered, innings-weighted) by target season for 30+ IP and
everyone who pitched, and 2016-26 by group: relievers (three-season start share under half),
0-100 MLB innings over the three seasons before, age 25 and under.

    uv run python scripts/eval_pitch_parts_inputs.py [parts parts_no_statcast]
"""

from __future__ import annotations

import logging
import pickle
import sys

import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR
from bucco.models.ml import core, pitch_parts
from bucco.models.ml import features as fx
from bucco.models.ml import pitchers as mlp

OUT = CACHE_DIR / "derived" / "pitch_parts_inputs.pkl"
GRADES = ["pitching", "stuff", "sw", "wh", "cs", "q"]
SHRINK = 300.0
FIRST_TARGET = 2016


def inputs() -> pd.DataFrame:
    """season (target), mlbam_id, ppl_* and ppa_* inputs."""
    g = pitch_parts.load_grades()
    for c in GRADES:
        g[c] = g[c] - (g[c] * g["n"]).groupby(g["season"]).transform("sum") \
            / g["n"].groupby(g["season"]).transform("sum")
    graded = sorted(g["season"].unique())
    by = g.set_index(["season", "mlbam_id"])
    rows = []
    for t in range(FIRST_TARGET, max(graded) + 2):
        prior = [s for s in graded if s < t][-3:]
        if not prior:
            continue
        last = by.loc[prior[-1]]
        f = pd.DataFrame(index=last.index)
        for c in GRADES:
            f[f"ppl_{c}"] = last[c] * last["n"] / (last["n"] + SHRINK)
        f["ppl_n"] = last["n"]
        three = g[g["season"].isin(prior)]
        n3 = three.groupby("mlbam_id")["n"].sum()
        for c in GRADES:
            s3 = (three[c] * three["n"]).groupby(three["mlbam_id"]).sum()
            f = f.join((s3 / (n3 + SHRINK)).rename(f"ppa_{c}"), how="outer")
        f = f.join(n3.rename("ppa_n"), how="outer")
        rows.append(f.reset_index().assign(season=t))
    return pd.concat(rows, ignore_index=True)


def report(rate: pd.DataFrame, preds: dict[str, pd.DataFrame], first: int = FIRST_TARGET) -> None:
    """Rate RMSE of each variant in `preds` (season, mlbam_id, pred; the first is the baseline)
    by target season and, from `first`, by group. `rate`: pitchers.frames' rate rows."""
    names = list(preds)[1:]
    upcoming = int(rate["season"].max())
    rows = rate[rate["y"].notna() & (rate["vol"] > 0) & (rate["season"] >= 2012)
                & (rate["season"] < upcoming) & ~rate["season"].isin(core.SHORTENED)].copy()
    prior = rows[["y1_mlb_ip", "y2_mlb_ip", "y3_mlb_ip"]].fillna(0.0).sum(axis=1)
    rows["reliever"] = rows["avg3_gs_share"].fillna(0.0) < mlp.SP_SHARE
    rows["thin"] = prior <= 100
    rows["young"] = rows["age"] <= 25
    common = rows[["season", "mlbam_id"]]
    for p in preds.values():
        common = common.merge(p[["season", "mlbam_id"]])
    rows = rows.merge(common)
    res, grp = {}, {}
    for name, p in preds.items():
        x = rows.merge(p[["season", "mlbam_id", "pred"]], on=["season", "mlbam_id"])
        for cut, lo in (("30+ IP", mlp.MIN_RATE_IP), ("everyone", 0.0)):
            xc = x[x["vol"] >= lo] if lo else x
            col = {s: core.rmse(g["pred"], g, centered=True) for s, g in xc.groupby("season")}
            col["2012-26"] = core.rmse(xc["pred"], xc, centered=True)
            late = xc[xc["season"] >= first]
            col["2016-26"] = core.rmse(late["pred"], late, centered=True)
            res[(cut, name)] = col
        late = x[(x["season"] >= first) & (x["vol"] >= mlp.MIN_RATE_IP)]
        late = late.assign(pred_c=late["pred"])
        g = {}
        for label, m in (("all", late["season"] > 0), ("relievers", late["reliever"]),
                         ("starters", ~late["reliever"]), ("0-100 prior MLB IP", late["thin"]),
                         ("age 25 and under", late["young"])):
            # center on the full 30+ IP season means, then score the group
            sub = late.copy()
            for c in ("y", "pred"):
                sub[c] = sub[c] - (sub[c] * sub["vol"]).groupby(sub["season"]).transform("sum") \
                    / sub["vol"].groupby(sub["season"]).transform("sum")
            sub = sub[m]
            g[label] = (len(sub), float(np.sqrt(np.average((sub["pred"] - sub["y"]) ** 2,
                                                           weights=sub["vol"]))))
        grp[name] = g
    t = pd.DataFrame(res)
    print("\nRate RMSE by target season (runs per 9, centered, innings-weighted):")
    for cut in ("30+ IP", "everyone"):
        print(f"\n{cut}:")
        c = t[cut].copy()
        for n in names:
            c[f"{n} %"] = (c[n] / c["production"] - 1).map("{:+.2%}".format)
        print(c.to_string(float_format=lambda v: f"{v:.4f}"))
    print("\n2016-26 by group (30+ IP, centered on the season's 30+ IP means):")
    out = {}
    for label in grp["production"]:
        n, base_ = grp["production"][label]
        row = {"pitcher-seasons": n, "production": base_}
        for name in names:
            row[name] = grp[name][label][1]
            row[f"{name} %"] = f"{grp[name][label][1] / base_ - 1:+.2%}"
        out[label] = row
    print(pd.DataFrame(out).T.to_string(float_format=lambda v: f"{v:.4f}"))
    wins = {n: int(sum((t[("30+ IP", n)].drop(["2012-26", "2016-26"])
                        < t[("30+ IP", "production")].drop(["2012-26", "2016-26"]))
                       .loc[lambda s: s.index >= first])) for n in names}
    print("\nSeasons better than production (30+ IP, 2016-26):", wins)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    names = sys.argv[1:] or ["parts", "parts_no_statcast"]
    extra = mlp.extra_frame(mlp.PRODUCTION_EXTRA)
    pp = inputs()
    rate, _ = mlp.frames(extra=extra.merge(pp, on=["season", "mlbam_id"], how="outer"))
    upcoming = int(rate["season"].max())
    base = mlp.features("rate", extra=mlp.PRODUCTION_EXTRA)
    ppc = [c for c in pp.columns if c.startswith(("ppl_", "ppa_"))]
    feats = {"parts": [*base, *ppc],
             "parts_no_statcast": [c for c in base if c not in set(fx.statcast("pitcher"))]
             + ppc}
    targets = [t for t in range(FIRST_TARGET, upcoming + 1) if t not in core.SHORTENED]
    prod = mlp.load_rate_all().rename(columns={"ml_runs9": "pred"})
    saved = pickle.load(open(OUT, "rb")) if OUT.exists() else {}  # noqa: SIM115
    train = rate[(rate["season"] >= mlp.FIRST_TRAIN["rate"]) & (rate["vol"] > 0)
                 & rate["y"].notna()]
    for name in names:
        if name in saved:
            continue
        print(f"Fitting {name} ({len(feats[name])} inputs)", flush=True)
        new = core.walk_forward(train, rate, feats[name], targets, centered=True,
                                early_stopping=False)
        saved[name] = pd.concat([prod[prod["season"] < FIRST_TARGET], new], ignore_index=True)
        with open(OUT, "wb") as fh:
            pickle.dump(saved, fh)

    report(rate, {"production": prod, **{n: saved[n] for n in names}})


if __name__ == "__main__":
    main()
