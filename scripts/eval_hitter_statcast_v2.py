"""Hitter offense with pitch-level Statcast skills, v2 (docs/R&D/statcast_rates.md).

v1 (eval_hitter_statcast.py) tied with raw skills. v2, set before seeing v1's results, deals
with drift over time:

1. Every skill centered by season: each season's value minus that season's league average
   (weighted by its sample), so league-wide shifts in exit velocity, launch angle and the 2020
   Hawk-Eye switch drop out. Last season's value (hs1_) and the three seasons pooled by sample
   and shrunk toward 0, the league (hs3_).
2. Exposure-weighted velocity (velo_exp): his xwOBA on contact against 95+ mph minus against
   slower pitches (each shrunk toward the league's by VELO_SHRINK batted balls), times the
   league's share of pitches at 95+ in the last season, which rose from 13% (2015-19) to 21%
   (2026): the skill counted by how often it will be tested.
3. Whiffs at the current pitch mix (whiff_mix): his whiffs per swing against fastballs, breaking
   balls and offspeed (each shrunk toward the league's by WHIFF_SHRINK swings), weighted by the
   league's share of each group in the last season, relative to the league's at that mix.

Fitted once, walk-forward as v1; the current-inputs fit is v1's (hitter_statcast_experiment.pkl,
same rows, targets and grid). Scored on the offense model's holdout: 2012-26, 2016-26, 2022-26,
the top consensus fifth and hitters 34+.

    PYTHONPATH=scripts uv run python scripts/eval_hitter_statcast_v2.py
"""

from __future__ import annotations

import pickle

import duckdb
import numpy as np
import pandas as pd
from ceiling_hitter_statcast import FEATS, PITCHES, SWINGS, WHIFFS
from eval_hitter_statcast import OUT as V1
from eval_hitter_statcast import SHRINK, VOLUME, season_skills, subgroup_rmse

from bucco.config import CACHE_DIR
from bucco.models.ml import hitters as mlh
from bucco.models.ml.core import SHORTENED, score, walk_forward

OUT = CACHE_DIR / "derived" / "hitter_statcast_v2.pkl"
VELO_SHRINK = 60.0      # batted balls of league-average xwOBA mixed into each velocity split
WHIFF_SHRINK = 100.0    # swings of league-average whiff rate mixed into each pitch group
GROUPS = ("fb", "brk", "off")


def exposure_stats() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per hitter-season: xwOBA on contact and batted balls against 95+ and slower, whiffs and
    swings per pitch group; per season: league share of pitches at 95+ and of each group)."""
    grp = ("case when pitch_type in ('FF', 'SI', 'FC') then 'fb' "
           "when pitch_type in ('SL', 'CU', 'KC', 'SV', 'ST', 'CS') then 'brk' "
           "when pitch_type in ('CH', 'FS', 'FO', 'SC') then 'off' end")
    q = f"""
    with p as (
        select game_year as season, batter as mlbam_id, release_speed >= 95 as hot, {grp} as grp,
               type = 'X' and launch_speed is not null as bip,
               estimated_woba_using_speedangle as xw,
               description in ({SWINGS}) as swing, description in ({WHIFFS}) as whiff
        from '{PITCHES}' where game_type = 'R')
    select season, mlbam_id,
           sum(xw) filter (where bip and hot) as xw_hot, count(*) filter (where bip and hot) as n_hot,
           sum(xw) filter (where bip and not hot) as xw_cold,
           count(*) filter (where bip and not hot) as n_cold,
           {", ".join(f"sum(whiff::int) filter (where grp = '{g}') as wh_{g}, "
                      f"sum(swing::int) filter (where grp = '{g}') as sw_{g}" for g in GROUPS)}
    from p group by 1, 2"""
    h = duckdb.sql(q).df()
    lg = duckdb.sql(f"""
        select game_year as season, avg((release_speed >= 95)::int) as share_hot,
               {", ".join(f"avg(({grp} = '{g}')::int) as mix_{g}" for g in GROUPS)}
        from '{PITCHES}' where game_type = 'R' group by 1""").df()
    return h, lg


def velo_and_mix(h: pd.DataFrame, lg: pd.DataFrame) -> pd.DataFrame:
    """Per hitter-season played: velo_gap (shrunk xwOBA hot minus cold, centered), the whiff
    rate per group shrunk to the league's, and their counts."""
    h = h.copy()
    for c in h.columns.drop(["season", "mlbam_id"]):
        h[c] = h[c].astype(float).fillna(0.0)
    tot = h.groupby("season").sum(numeric_only=True)
    out = h[["season", "mlbam_id"]].copy()
    rates = {}
    for side in ("hot", "cold"):
        league = (tot[f"xw_{side}"] / tot[f"n_{side}"]).reindex(h["season"]).to_numpy()
        rates[side] = (h[f"xw_{side}"] + VELO_SHRINK * league) / (h[f"n_{side}"] + VELO_SHRINK)
    out["velo_gap"] = rates["hot"] - rates["cold"]
    out["n_velo"] = np.minimum(h["n_hot"], h["n_cold"])
    for g in GROUPS:
        league = (tot[f"wh_{g}"] / tot[f"sw_{g}"]).reindex(h["season"]).to_numpy()
        out[f"wr_{g}"] = (h[f"wh_{g}"] + WHIFF_SHRINK * league) / (h[f"sw_{g}"] + WHIFF_SHRINK)
        out[f"lgwr_{g}"] = league
    out["n_swings"] = sum(h[f"sw_{g}"] for g in GROUPS)
    return out


def centered(s: pd.DataFrame) -> pd.DataFrame:
    """Each skill minus its season's league average (weighted by its sample)."""
    s = s.copy()
    for f in FEATS:
        s[f] = s[f].astype(float)
        w = s[VOLUME[f]].where(s[f].notna(), 0.0).astype(float)
        mean = (s[f].fillna(0.0) * w).groupby(s["season"]).transform("sum") \
            / w.groupby(s["season"]).transform("sum")
        s[f] = s[f] - mean
    return s


def pooled(s: pd.DataFrame, cols: dict[str, str], shrink: dict[str, float], t: int,
           seasons) -> pd.DataFrame:
    """Last season's value (hs1_) and the last three seasons pooled by sample and shrunk toward 0
    (hs3_) of each centered column, for target season t."""
    prev = [y for y in seasons if y < t][-3:]
    last = s[s["season"] == prev[-1]].set_index("mlbam_id")
    out = pd.DataFrame({f"hs1_{c}": last[c] for c in cols})
    w3 = s[s["season"].isin(prev)]
    for c, vol in cols.items():
        n = w3[vol].where(w3[c].notna(), 0.0).astype(float)
        num = (w3[c].fillna(0.0) * n).groupby(w3["mlbam_id"]).sum()
        den = n.groupby(w3["mlbam_id"]).sum()
        out[f"hs3_{c}"] = (num / (den + shrink[c])).where(den > 0)
    return out


def inputs() -> pd.DataFrame:
    s = centered(season_skills())
    h, lg = exposure_stats()
    vm = velo_and_mix(h, lg)
    # center the velocity gap by season too (league gap is the same for everyone)
    w = vm["n_velo"]
    vm["velo_gap"] -= (vm["velo_gap"] * w).groupby(vm["season"]).transform("sum") \
        / w.groupby(vm["season"]).transform("sum")
    s = s.merge(vm, on=["season", "mlbam_id"], how="left")
    seasons = sorted(s["season"].unique())
    lg = lg.set_index("season")
    rows = []
    for t in [*seasons[1:], seasons[-1] + 1]:
        if t in SHORTENED:
            continue
        last = max(y for y in seasons if y < t)
        cur = s.copy()
        # whiffs at last season's league mix, relative to the league's at that mix
        mix = {g: lg.loc[last, f"mix_{g}"] for g in GROUPS}
        total = sum(mix.values())
        cur["whiff_mix"] = sum(mix[g] / total * (cur[f"wr_{g}"] - cur[f"lgwr_{g}"])
                               for g in GROUPS)
        cols = {f: VOLUME[f] for f in FEATS} | {"velo_gap": "n_velo", "whiff_mix": "n_swings"}
        shrink = {f: SHRINK[VOLUME[f]] for f in FEATS} | {"velo_gap": 0.0, "whiff_mix": 0.0}
        out = pooled(cur, cols, shrink, t, seasons)
        share = lg.loc[last, "share_hot"]
        for k in ("hs1", "hs3"):
            out[f"{k}_velo_exp"] = out[f"{k}_velo_gap"] * share
        rows.append(out.reset_index().assign(season=t))
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    rate, _ = mlh.frames()
    new = inputs()
    rate = rate.merge(new, on=["season", "mlbam_id"], how="left")
    upcoming = int(rate["season"].max())
    targets = [t for t in range(mlh.FIRST_TRAIN, upcoming + 1) if t not in SHORTENED]
    train = rate[(rate["season"] >= mlh.FIRST_RATE_TRAIN) & (rate["vol"] >= mlh.MIN_RATE_PA)
                 & rate["y"].notna()]
    extra = [c for c in new.columns if c.startswith("hs")]
    from compare_steamer import frame, history, load, rate_sample
    proj, act, bat, _ = load()
    rs = rate_sample(frame(proj, act, history(bat, "pa"), "batting"), "batting")
    avg = (rs["p_runs_ours"] + rs["p_runs_steamer"]) / 2
    top = rs.assign(top=avg >= avg.quantile(0.8))[["season", "mlbam_id", "top"]]
    with open(V1, "rb") as fh:
        preds = pickle.load(fh)
    feats = mlh.features("offense") + extra
    if OUT.exists():                    # rescore a saved fit
        with open(OUT, "rb") as fh:
            preds["v2"] = pickle.load(fh)
    else:
        print(f"Fitting v2 ({len(feats)} inputs, {len(extra)} new)", flush=True)
        preds["v2"] = walk_forward(train, rate, feats, targets, centered=True)
        with open(OUT, "wb") as fh:
            pickle.dump(preds["v2"], fh)
    scored = rate[(rate["vol"] >= mlh.MIN_RATE_PA) & (rate["season"] >= mlh.FIRST_PREDICTED)]
    out = {}
    for name, p in preds.items():
        sub = subgroup_rmse(p, rate, top)
        recent = scored[scored["season"] >= 2022]
        sub["2022-26"] = float(score(p, recent, centered=True).loc["all", "model"])
        out[name] = {"holdout": float(score(p, scored, centered=True).loc["all", "model"]), **sub}
    t = pd.DataFrame(out).T
    print(t.round(4).to_string())
    print("\nv2 against current:", (t.loc["v2"] / t.loc["current"] - 1).map("{:+.2%}".format)
          .to_dict())


if __name__ == "__main__":
    main()
