"""Hitter skills and the quality of pitches faced (docs/R&D/statcast_rates.md).

Two variants of the production offense model (Replace at 1x, trained on everyone who played,
early stopping off), against its saved predictions:
* adjusted: every skill's event value minus a linear expectation from the pitch's stuff grade
  (pitch_value_v2 `stuff`, pitch characteristics without location, centered on its season):
  value - beta_k * stuff, beta_k the slope of the skill's value on stuff over its events (pooled
  over seasons). Hitters who faced nastier pitches get credit. Location is left out: where
  pitchers throw partly answers the hitter's own skill.
* faced: the production skills plus hl_stuff_faced / hln_stuff_faced, the half-life average of
  the stuff the hitter has faced, its half-life derived like the skills' (hitter_skills.parameters).
Targets before 2016 have no skill inputs and are production's.

    uv run python scripts/eval_hitter_stuff.py [adjusted faced ...]
"""

from __future__ import annotations

import logging
import pickle
import sys

import duckdb
import pandas as pd

from bucco.config import CACHE_DIR, DATA_DIR
from bucco.extract.savant_pitches import PITCHES_DIR
from bucco.models.ml import core
from bucco.models.ml import hitter_skills as hs
from bucco.models.ml import hitters as mlh

OUT = CACHE_DIR / "derived" / "hitter_stuff.pkl"
GAMES = CACHE_DIR / "derived" / "hitter_stuff_games.parquet"
GRADES = DATA_DIR / "grades" / "pitch_value_v2" / "pitches"
FACED = "stuff_faced"


def pitches_sql() -> str:
    """Every regular-season pitch with hitter_skills' derived columns and `st`, its stuff grade
    centered on the season (null when ungraded)."""
    return f"""
    with p as (
        select game_year as season, batter as mlbam_id, game_date, *
            exclude (game_year, batter, game_date),
            description in ({hs.SWINGS}) as swing, description in ({hs.WHIFFS}) as whiff,
            type = 'X' and launch_speed is not null as bip, events is not null as pa_end,
            case when pitch_type in ('FF', 'SI', 'FC') then 'fb'
                 when pitch_type in ('SL', 'CU', 'KC', 'SV', 'ST', 'CS') then 'brk'
                 when pitch_type in ('CH', 'FS', 'FO', 'SC') then 'off' end as grp,
            abs(plate_x) < 0.56 and plate_z between sz_bot + (sz_top - sz_bot) / 3
                and sz_top - (sz_top - sz_bot) / 3 as heart,
            abs(plate_x) > 1.1 or plate_z > sz_top + 0.5 or plate_z < sz_bot - 0.5 as waste,
            degrees(atan((hc_x - 125.42) / (198.27 - hc_y)))
                * case when stand = 'R' then -1 else 1 end as spray
        from '{PITCHES_DIR}/*.parquet' where game_type = 'R'),
    g as (select game_pk, at_bat_number, pitch_number, stuff from '{GRADES}/*.parquet')
    select p.*, g.stuff - avg(g.stuff) over (partition by p.season) as st
    from p left join g using (game_pk, at_bat_number, pitch_number)"""


def games() -> pd.DataFrame:
    """Per hitter and game: raw sums (n_, s_, q_ per skill), stuff-adjusted sums (a_s_, a_q_)
    and the stuff faced (n_/s_/q_stuff_faced)."""
    if GAMES.exists():
        return pd.read_parquet(GAMES)
    con = duckdb.connect()
    con.execute(f"create temp view pz as {pitches_sql()}")
    slopes = []
    for k, (n, v) in hs.SKILLS.items():
        slopes.append(f"regr_slope(case when coalesce(({n}), false) then cast(({v}) as double) "
                      f"end, case when coalesce(({n}), false) then st end) as b_{k}")
    beta = con.execute(f"select {', '.join(slopes)} from pz").df().iloc[0].fillna(0.0)
    print("slopes on stuff:", beta.round(3).to_dict())
    aggs = []
    for k, (n, v) in hs.SKILLS.items():
        ev, val = f"coalesce(({n}), false)", f"cast(({v}) as double)"
        adj = f"({val} - {beta[f'b_{k}']} * coalesce(st, 0))"
        aggs.append(f"sum(case when {ev} then 1 else 0 end) as n_{k}, "
                    f"sum(case when {ev} then {val} end) as s_{k}, "
                    f"sum(case when {ev} then {val} * {val} end) as q_{k}, "
                    f"sum(case when {ev} then {adj} end) as a_s_{k}, "
                    f"sum(case when {ev} then {adj} * {adj} end) as a_q_{k}")
    aggs.append(f"count(st) as n_{FACED}, sum(st) as s_{FACED}, sum(st * st) as q_{FACED}")
    g = con.execute(f"select season, mlbam_id, game_date, {', '.join(aggs)} from pz "
                    "group by 1, 2, 3").df()
    for c in g.columns:
        if c.startswith(("n_", "s_", "q_", "a_")):
            g[c] = g[c].astype(float).fillna(0.0)
    g = g.sort_values(["mlbam_id", "game_date"]).reset_index(drop=True)
    g.to_parquet(GAMES)
    return g


def skills(g: pd.DataFrame, targets, variant: str) -> pd.DataFrame:
    if variant == "adjusted":
        g = g.copy()
        for k in hs.SKILLS:
            g[f"s_{k}"], g[f"q_{k}"] = g[f"a_s_{k}"], g[f"a_q_{k}"]
        return hs.estimates(g, targets)[0]
    saved = dict(hs.SKILLS), list(hs.FEATURES)
    hs.SKILLS.clear()
    hs.SKILLS[FACED] = ("", "")
    hs.FEATURES[:] = [f"hl_{FACED}", f"hln_{FACED}"]
    try:
        est, params = hs.estimates(g, targets)
    finally:
        hs.SKILLS.clear()
        hs.SKILLS.update(saved[0])
        hs.FEATURES[:] = saved[1]
    print("stuff faced half-life (pitches):",
                 params.set_index("target")["half_life"].round(0).to_dict())
    return est


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    names = sys.argv[1:] or ["adjusted", "faced"]
    g = games()
    rate, _ = mlh.frames()
    upcoming = int(rate["season"].max())
    targets = [t for t in range(mlh.FIRST_TRAIN, upcoming + 1) if t not in core.SHORTENED]
    fit_targets = [t for t in targets if t >= hs.FIRST_TARGET]
    prod = pd.read_parquet(mlh.PREDICTIONS_OWN.with_name(
        mlh.PREDICTIONS_OWN.stem + "_offense_all.parquet"))
    prod = prod.rename(columns={"ml_off600": "pred"})[["season", "mlbam_id", "pred"]]
    saved = pickle.load(open(OUT, "rb")) if OUT.exists() else {}  # noqa: SIM115
    preds = {"production": prod}
    for name in names:
        if name not in saved:
            est = skills(g, fit_targets, name)
            feats = mlh.features("offense")
            if name == "adjusted":
                r = rate.drop(columns=hs.FEATURES)
            else:
                r = rate
                feats = [*feats, *[c for c in est.columns if c.endswith(FACED)]]
            r = r.merge(est, on=["season", "mlbam_id"], how="left")
            train = r[(r["season"] >= mlh.FIRST_RATE_TRAIN) & (r["vol"] > 0) & r["y"].notna()]
            print(f"Fitting {name} ({len(feats)} inputs)", flush=True)
            new = core.walk_forward(train, r, feats, fit_targets, centered=True,
                                    early_stopping=False)
            saved[name] = pd.concat([prod[prod["season"] < hs.FIRST_TARGET], new],
                                    ignore_index=True)
            with open(OUT, "wb") as fh:
                pickle.dump(saved, fh)
        preds[name] = saved[name]
    played = rate[rate["y"].notna() & (rate["vol"] > 0) & (rate["season"] >= mlh.FIRST_PREDICTED)
                  & (rate["season"] < upcoming) & ~rate["season"].isin(core.SHORTENED)]
    rows, seasons = {}, {}
    for name, p in preds.items():
        x = played.merge(p, on=["season", "mlbam_id"])
        def rm(m, x=x):
            return core.rmse(x.loc[m, "pred"], x[m], centered=True)
        rows[name] = {"2012-26": rm(x["season"] > 0), "2016-26": rm(x["season"] >= 2016),
                      "2022-26": rm(x["season"] >= 2022),
                      f"cut {mlh.MIN_RATE_PA}+": rm(x["vol"] >= mlh.MIN_RATE_PA)}
        seasons[name] = {s: rm(x["season"] == s) for s in sorted(x["season"].unique())
                         if s >= 2016}
    t = pd.DataFrame(rows).T
    print("\nOffense, centered RMSE per 600 PA, everyone who played (weighted by PA):")
    print(t.round(3).to_string())
    print((t / t.iloc[0] - 1).iloc[1:].map("{:+.2%}".format).to_string())
    s = pd.DataFrame(seasons)
    print("\nBy season, change against production:")
    print(s.iloc[:, 1:].sub(s.iloc[:, 0], axis=0).round(3).to_string())


if __name__ == "__main__":
    main()
