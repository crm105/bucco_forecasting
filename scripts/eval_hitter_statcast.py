"""Refit the hitter offense model with pitch-level Statcast skills (docs/R&D/statcast_rates.md).

Two walk-forward fits of the offense model (bucco.models.ml.hitters, same rows, targets and
tuning grid): the current inputs, and the current inputs plus the skills in
ceiling_hitter_statcast.py. Each skill enters twice, built like the model's Statcast inputs:
last season's value (`hs1_`) and the last three seasons pooled by sample size and shrunk toward
the league (`hs3_`, SHRINK sample units of league average mixed in). Missing before Statcast
(2015) and for hitters without it; the trees handle missing values.

Scored on the offense model's own holdout (runs per 600 PA, 100+ PA, centered by season,
weighted by PA; core.score), 2012-26 and 2016-26 (seasons with Statcast inputs), plus the
top consensus fifth and hitters 34+ (where Steamer beats us; compare_steamer.py).

    PYTHONPATH=scripts uv run python scripts/eval_hitter_statcast.py
"""

from __future__ import annotations

import logging
import pickle

import duckdb
import numpy as np
import pandas as pd
from ceiling_hitter_statcast import FEATS, PITCHES, SWINGS, WHIFFS

from bucco.config import CACHE_DIR
from bucco.models.ml import hitters as mlh
from bucco.models.ml.core import SHORTENED, score, walk_forward

OUT = CACHE_DIR / "derived" / "hitter_statcast_experiment.pkl"
VOLUME = {"ev90": "bip", "ev_max": "bip", "la_sd": "bip", "pull_air": "bip", "xwoba_95": "bip",
          "whiff_fb": "swings", "whiff_brk": "swings", "whiff_off": "swings",
          "heart_swing": "heart", "chase_take": "waste", "dre_swing": "pitches"}
SHRINK = {"bip": 100.0, "swings": 150.0, "heart": 150.0, "waste": 150.0, "pitches": 600.0}


def season_skills() -> pd.DataFrame:
    """Per hitter-season (the season played): each skill and its sample size."""
    q = f"""
    with p as (
        select game_year as season, batter as mlbam_id, stand, release_speed, launch_speed,
               launch_angle, bb_type, delta_run_exp, estimated_woba_using_speedangle as xw,
               description in ({SWINGS}) as swing, description in ({WHIFFS}) as whiff,
               type = 'X' and launch_speed is not null as bip,
               case when pitch_type in ('FF', 'SI', 'FC') then 'fb'
                    when pitch_type in ('SL', 'CU', 'KC', 'SV', 'ST', 'CS') then 'brk'
                    when pitch_type in ('CH', 'FS', 'FO', 'SC') then 'off' end as grp,
               abs(plate_x) < 0.56 and plate_z between sz_bot + (sz_top - sz_bot) / 3
                   and sz_top - (sz_top - sz_bot) / 3 as heart,
               abs(plate_x) > 1.1 or plate_z > sz_top + 0.5 or plate_z < sz_bot - 0.5 as waste,
               degrees(atan((hc_x - 125.42) / (198.27 - hc_y)))
                   * case when stand = 'R' then -1 else 1 end as spray
        from '{PITCHES}' where game_type = 'R')
    select season, mlbam_id, count(*) as pitches, sum(bip::int) as bip,
           sum(swing::int) as swings, sum(heart::int) as heart, sum(waste::int) as waste,
           quantile_cont(launch_speed, 0.9) filter (where bip) as ev90,
           max(launch_speed) filter (where bip) as ev_max,
           stddev(launch_angle) filter (where bip) as la_sd,
           avg((bb_type in ('fly_ball', 'line_drive') and spray > 15)::int)
               filter (where bip) as pull_air,
           sum(whiff::int) filter (where grp = 'fb')
               / nullif(sum(swing::int) filter (where grp = 'fb'), 0) as whiff_fb,
           sum(whiff::int) filter (where grp = 'brk')
               / nullif(sum(swing::int) filter (where grp = 'brk'), 0) as whiff_brk,
           sum(whiff::int) filter (where grp = 'off')
               / nullif(sum(swing::int) filter (where grp = 'off'), 0) as whiff_off,
           avg(xw) filter (where bip and release_speed >= 95) as xwoba_95,
           avg(swing::int) filter (where heart) as heart_swing,
           1 - avg(swing::int) filter (where waste) as chase_take,
           avg(delta_run_exp) as dre_swing
    from p group by 1, 2"""
    return duckdb.sql(q).df()


def inputs() -> pd.DataFrame:
    """season (the target season), mlbam_id, hs1_<skill> and hs3_<skill>."""
    s = season_skills()
    for f in FEATS:
        s[f] = s[f].astype(float)
    lg = {f: s.groupby("season").apply(
        lambda g, f=f: np.average(g[f].dropna(), weights=g.loc[g[f].notna(), VOLUME[f]])
        if g[f].notna().any() else np.nan, include_groups=False) for f in FEATS}
    rows = []
    for t in sorted(set(s["season"]) | {s["season"].max() + 1}):
        prev = [y for y in sorted(s["season"].unique()) if y < t][-3:]
        if not prev:
            continue
        last = s[s["season"] == prev[-1]].set_index("mlbam_id")
        out = pd.DataFrame({f"hs1_{f}": last[f] for f in FEATS})
        w3 = s[s["season"].isin(prev)]
        for f in FEATS:
            n = w3[VOLUME[f]].where(w3[f].notna(), 0.0)
            num = (w3[f].fillna(0.0) * n).groupby(w3["mlbam_id"]).sum()
            den = n.groupby(w3["mlbam_id"]).sum()
            league = float(np.nanmean([lg[f].get(y, np.nan) for y in prev]))
            k = SHRINK[VOLUME[f]]
            out[f"hs3_{f}"] = ((num + k * league) / (den + k)).where(den > 0)
        rows.append(out.reset_index().assign(season=t))
    return pd.concat(rows, ignore_index=True)


def subgroup_rmse(pred, rate, steamer_top):
    x = rate.merge(pred, on=["season", "mlbam_id"])
    x = x[x["y"].notna() & (x["vol"] >= mlh.MIN_RATE_PA) & ~x["season"].isin(SHORTENED)
          & (x["season"] >= mlh.FIRST_PREDICTED)].copy()
    for c in ("y", "pred"):
        x[c] = x[c] - (x[c] * x["vol"]).groupby(x["season"]).transform("sum") \
            / x["vol"].groupby(x["season"]).transform("sum")
    x = x.merge(steamer_top, on=["season", "mlbam_id"], how="left")

    def r(g):
        return float(np.sqrt(np.average((g["y"] - g["pred"]) ** 2, weights=g["vol"])))
    return {"2012-26": r(x), "2016-26": r(x[x["season"] >= 2016]),
            "top fifth": r(x[x["top"].fillna(False).astype(bool)]),
            "age 34+": r(x[x["age"] >= 34])}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rate, _ = mlh.frames()
    new = inputs()
    rate = rate.merge(new, on=["season", "mlbam_id"], how="left")
    upcoming = int(rate["season"].max())
    targets = [t for t in range(mlh.FIRST_TRAIN, upcoming + 1) if t not in SHORTENED]
    train = rate[(rate["season"] >= mlh.FIRST_RATE_TRAIN) & (rate["vol"] >= mlh.MIN_RATE_PA)
                 & rate["y"].notna()]
    base_feats = mlh.features("offense")
    extra = [c for c in new.columns if c.startswith("hs")]
    # top consensus fifth from compare_steamer, for the subgroup
    from compare_steamer import frame, history, load, rate_sample
    proj, act, bat, _ = load()
    rs = rate_sample(frame(proj, act, history(bat, "pa"), "batting"), "batting")
    avg = (rs["p_runs_ours"] + rs["p_runs_steamer"]) / 2
    top = rs.assign(top=avg >= avg.quantile(0.8))[["season", "mlbam_id", "top"]]
    preds, out = {}, {}
    for name, feats in (("current", base_feats), ("with skills", base_feats + extra)):
        print(f"Fitting {name} ({len(feats)} inputs)", flush=True)
        preds[name] = walk_forward(train, rate, feats, targets, centered=True)
        scored = rate[(rate["vol"] >= mlh.MIN_RATE_PA) & (rate["season"] >= mlh.FIRST_PREDICTED)]
        sc = score(preds[name], scored, centered=True)
        out[name] = {"holdout (core.score)": float(sc.loc["all", "model"]),
                     **subgroup_rmse(preds[name], rate, top)}
        with open(OUT, "wb") as fh:
            pickle.dump(preds, fh)
        print(pd.DataFrame(out).T.round(4).to_string(), flush=True)
    t = pd.DataFrame(out).T
    print("\nchange:", (t.loc["with skills"] / t.loc["current"] - 1).map("{:+.2%}".format)
          .to_dict())


if __name__ == "__main__":
    main()
