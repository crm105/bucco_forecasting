"""Hitter skills as single half-life estimates (docs/R&D/statcast_rates.md), phase 1: MLB only.

Each skill is one exponentially weighted average over the hitter's MLB events (pitches, swings,
batted balls, plate appearances or tracked swings, whichever the skill counts), weighted by how
many events of that kind came after it, across season boundaries; minor-league and off-season
time does not age it. Every event's value is first centered on its season's league average.

The half-life is derived, not searched. With true skill drifting as a random walk and each event
equal to skill plus noise, an exponentially weighted average is the steady-state Kalman filter,
and its weight per event is K = (-lam + sqrt(lam^2 + 4 lam)) / 2, lam = q / r:
* r, noise per event: the pooled within-player-season variance of the event's value;
* talent variance s2: the variance of players' season means minus the average noise r / n;
* drift q per event: 2 s2 (1 - rho) / n_season, where rho is the true-talent correlation from one
  season to the next (covariance of consecutive season means over s2) and n_season the median
  events a regular gets in a season.
The estimate is shrunk toward the league (0 after centering) by k = r / s2 events, the sample at
which a season mean is half signal: est = sum w (x - league) / (sum w + k), and its effective
sample n_eff = sum w. All parameters are estimated for each target season from the seasons
before it.

Two walk-forward fits of the offense model, against v1's current-inputs fit
(hitter_statcast_experiment.pkl; same rows, targets and grid):
* add: current inputs plus hl_<skill> and hln_<skill> (estimate and effective sample);
* replace: the same, without the per-season Statcast columns (sc1-3_, scavg_, scd_, scs150_,
  scs600_) of the 15 measures the skills cover (REPLACES).

    PYTHONPATH=scripts uv run python scripts/eval_hitter_halflife.py [add|replace ...]
"""

from __future__ import annotations

import pickle
import sys

import duckdb
import numpy as np
import pandas as pd
from ceiling_hitter_statcast import PITCHES, SWINGS, WHIFFS
from eval_hitter_statcast import OUT as V1
from eval_hitter_statcast import subgroup_rmse

from bucco.config import CACHE_DIR
from bucco.models.ml import hitters as mlh
from bucco.models.ml.core import SHORTENED, score, walk_forward

OUT = CACHE_DIR / "derived" / "hitter_halflife.pkl"
HL_SCALE = 3.0                  # replace_3x: derived half-lives run ~3x too short (see docs)
MIN_EVENTS = 50                 # a player-season counts toward the parameter estimates
# skill: (events counted, value): SQL over one pitch, where `n` is 1 when the pitch is an event
# of that kind and `v` its value
SKILLS = {
    "chase": ("zone > 9", "swing"),
    "zone_swing": ("zone between 1 and 9", "swing"),
    "heart_swing": ("heart", "swing"),
    "waste_take": ("waste", "not swing"),
    "whiff": ("swing", "whiff"),
    "z_contact": ("swing and zone between 1 and 9", "not whiff"),
    "whiff_fb": ("swing and grp = 'fb'", "whiff"),
    "whiff_brk": ("swing and grp = 'brk'", "whiff"),
    "whiff_off": ("swing and grp = 'off'", "whiff"),
    "dre": ("delta_run_exp is not null", "delta_run_exp"),
    "ev": ("bip", "launch_speed"),
    "hard": ("bip", "launch_speed >= 95"),
    "ev_tail": ("bip", "launch_speed >= 105"),
    "la": ("bip and launch_angle is not null", "launch_angle"),
    "sweet": ("bip and launch_angle is not null", "launch_angle between 8 and 32"),
    "barrel": ("bip", "coalesce(launch_speed_angle = 6, false)"),
    "pull_air": ("bip", "bb_type in ('fly_ball', 'line_drive') and coalesce(spray, 0) > 15"),
    "xwoba": ("pa_end and woba_denom = 1",
              "coalesce(estimated_woba_using_speedangle, woba_value)"),
    "xw_hot": ("bip and release_speed >= 95", "estimated_woba_using_speedangle"),
    "k": ("pa_end", "events in ('strikeout', 'strikeout_double_play')"),
    "bb": ("pa_end", "events in ('walk', 'intent_walk')"),
    "bat_speed": ("bat_speed is not null", "bat_speed"),
    "fast_swing": ("bat_speed is not null", "bat_speed >= 75"),
    "attack_angle": ("attack_angle is not null", "attack_angle"),
    "swing_length": ("swing_length is not null", "swing_length"),
}
# existing Statcast measure -> the skill that covers it (dropped in "replace")
REPLACES = {"xwoba": "xwoba", "exit_velocity_avg": "ev", "launch_angle_avg": "la",
            "barrel_batted_rate": "barrel", "hard_hit_percent": "hard",
            "sweet_spot_percent": "sweet", "whiff_percent": "whiff",
            "oz_swing_percent": "chase", "z_swing_percent": "zone_swing",
            "iz_contact_percent": "z_contact", "k_percent": "k", "bb_percent": "bb",
            "avg_swing_speed": "bat_speed", "fast_swing_rate": "fast_swing",
            "attack_angle": "attack_angle"}


def games() -> pd.DataFrame:
    """Per hitter and game: n_<skill>, s_<skill> (sum of values) and q_<skill> (sum of squares)."""
    aggs = []
    for k, (n, v) in SKILLS.items():
        ev = f"coalesce(({n}), false)"
        val = f"cast(({v}) as double)"
        aggs.append(f"sum(case when {ev} then 1 else 0 end) as n_{k}, "
                    f"sum(case when {ev} then {val} end) as s_{k}, "
                    f"sum(case when {ev} then {val} * {val} end) as q_{k}")
    q = f"""
    with p as (
        select game_year as season, batter as mlbam_id, game_date, *
            exclude (game_year, batter, game_date),
            description in ({SWINGS}) as swing, description in ({WHIFFS}) as whiff,
            type = 'X' and launch_speed is not null as bip, events is not null as pa_end,
            case when pitch_type in ('FF', 'SI', 'FC') then 'fb'
                 when pitch_type in ('SL', 'CU', 'KC', 'SV', 'ST', 'CS') then 'brk'
                 when pitch_type in ('CH', 'FS', 'FO', 'SC') then 'off' end as grp,
            abs(plate_x) < 0.56 and plate_z between sz_bot + (sz_top - sz_bot) / 3
                and sz_top - (sz_top - sz_bot) / 3 as heart,
            abs(plate_x) > 1.1 or plate_z > sz_top + 0.5 or plate_z < sz_bot - 0.5 as waste,
            degrees(atan((hc_x - 125.42) / (198.27 - hc_y)))
                * case when stand = 'R' then -1 else 1 end as spray
        from '{PITCHES}' where game_type = 'R')
    select season, mlbam_id, game_date, {", ".join(aggs)}
    from p group by 1, 2, 3"""
    g = duckdb.sql(q).df()
    for k in SKILLS:
        g[f"n_{k}"] = g[f"n_{k}"].astype(float)
        g[[f"s_{k}", f"q_{k}"]] = g[[f"s_{k}", f"q_{k}"]].astype(float).fillna(0.0)
    return g.sort_values(["mlbam_id", "game_date"]).reset_index(drop=True)


def parameters(seasons_df: pd.DataFrame, k: str, before: int) -> dict | None:
    """Half-life parameters of skill k from player-seasons before `before` (no 2020)."""
    d = seasons_df[(seasons_df["season"] < before) & (seasons_df["season"] != 2020)]
    n, s, q = d[f"n_{k}"], d[f"s_{k}"], d[f"q_{k}"]
    ok = n >= 2
    r = float(((q - s ** 2 / n)[ok]).sum() / (n[ok] - 1).sum()) if ok.any() else np.nan
    big = d[n >= MIN_EVENTS].copy()
    if len(big) < 30 or not np.isfinite(r) or r <= 0:
        return None
    big["m"] = big[f"s_{k}"] / big[f"n_{k}"]
    s2s = []
    for _, g in big.groupby("season"):
        s2s.append(g["m"].var() - (r / g[f"n_{k}"]).mean())
    s2 = float(np.nanmean(s2s))
    if not s2 > 0:
        return None
    a = big[["season", "mlbam_id", "m"]]
    b = a.assign(season=a["season"].map(lambda y: y + 1 + (y + 1 == 2020)))
    pairs = a.merge(b, on=["season", "mlbam_id"], suffixes=("", "_prev"))
    if len(pairs) < 30:
        return None
    covs = [np.cov(g["m"], g["m_prev"])[0, 1] for _, g in pairs.groupby("season") if len(g) > 10]
    rho = float(np.clip(np.mean(covs) / s2, 0.05, 0.999))
    n_season = float(big[f"n_{k}"].median())
    lam = 2 * s2 * (1 - rho) / n_season / r
    gain = (-lam + np.sqrt(lam ** 2 + 4 * lam)) / 2
    return {"decay": 1 - gain, "half_life": np.log(0.5) / np.log(1 - gain),
            "shrink": r / s2, "rho": rho, "n_season": n_season}


def estimates(g: pd.DataFrame, targets, scale: float = 1.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(season = target season, mlbam_id, hl_<skill>, hln_<skill>; the parameters by target).
    `scale` multiplies every derived half-life."""
    g = g.copy()
    seasons_df = g.groupby(["season", "mlbam_id"]).sum(numeric_only=True).reset_index()
    for k in SKILLS:           # center every event on its season's league mean
        lg = (seasons_df.groupby("season")[f"s_{k}"].sum()
              / seasons_df.groupby("season")[f"n_{k}"].sum())
        g[f"c_{k}"] = g[f"s_{k}"] - g[f"n_{k}"] * g["season"].map(lg).fillna(0.0)
    out, params = [], []
    for t in targets:
        h = g[g["season"] < t]
        if h.empty:
            continue
        cols = {}
        for k in SKILLS:
            p = parameters(seasons_df, k, t)
            if p is None:
                continue
            params.append({"target": t, "skill": k, **p})
            n = h[f"n_{k}"]
            after = n.groupby(h["mlbam_id"]).transform("sum") \
                - n.groupby(h["mlbam_id"]).cumsum()
            w = 0.5 ** (after / (scale * p["half_life"]))
            num = (w * h[f"c_{k}"]).groupby(h["mlbam_id"]).sum()
            neff = (w * n).groupby(h["mlbam_id"]).sum()
            cols[f"hl_{k}"] = (num / (neff + p["shrink"])).where(neff > 0)
            cols[f"hln_{k}"] = neff.where(neff > 0)
        if cols:
            out.append(pd.DataFrame(cols).reset_index().assign(season=t))
    return pd.concat(out, ignore_index=True), pd.DataFrame(params)


def main() -> None:
    variants = sys.argv[1:] or ["add", "replace", "replace_3x"]
    rate, _ = mlh.frames()
    upcoming = int(rate["season"].max())
    targets = [t for t in range(mlh.FIRST_TRAIN, upcoming + 1) if t not in SHORTENED]
    g = games()
    hl_targets = [t for t in targets if t >= 2016]
    new, params = estimates(g, hl_targets)
    new3, _ = estimates(g, hl_targets, scale=HL_SCALE)
    last = params[params["target"] == params["target"].max()].set_index("skill")
    print("Half-lives for the upcoming season (events of the skill's kind):")
    print(last[["half_life", "shrink", "rho", "n_season"]].round(3).to_string(), flush=True)
    params.to_csv(CACHE_DIR / "derived" / "hitter_halflife_params.csv", index=False)
    rate = rate.merge(new, on=["season", "mlbam_id"], how="left").merge(
        new3.rename(columns=lambda c: f"x3{c}" if c.startswith("hl") else c),
        on=["season", "mlbam_id"], how="left")
    train = rate[(rate["season"] >= mlh.FIRST_RATE_TRAIN) & (rate["vol"] >= mlh.MIN_RATE_PA)
                 & rate["y"].notna()]
    base = mlh.features("offense")
    extra = [c for c in new.columns if c.startswith("hl")]
    drop = {c for c in base if c.startswith("sc") and c.split("_", 1)[1] in REPLACES}
    kept = [c for c in base if c not in drop]
    feats = {"add": base + extra, "replace": kept + extra,
             "replace_3x": kept + [f"x3{c}" for c in extra]}
    with open(V1, "rb") as fh:
        preds = {"current": pickle.load(fh)["current"]}
    saved = pickle.load(open(OUT, "rb")) if OUT.exists() else {}  # noqa: SIM115
    from compare_steamer import frame, history, load, rate_sample
    proj, act, bat, _ = load()
    rs = rate_sample(frame(proj, act, history(bat, "pa"), "batting"), "batting")
    avg = (rs["p_runs_ours"] + rs["p_runs_steamer"]) / 2
    top = rs.assign(top=avg >= avg.quantile(0.8))[["season", "mlbam_id", "top"]]
    scored = rate[(rate["vol"] >= mlh.MIN_RATE_PA) & (rate["season"] >= mlh.FIRST_PREDICTED)]
    for v in variants:
        if v in saved:
            preds[v] = saved[v]
            continue
        print(f"Fitting {v} ({len(feats[v])} inputs)", flush=True)
        preds[v] = walk_forward(train, rate, feats[v], targets, centered=True)
        saved[v] = preds[v]
        with open(OUT, "wb") as fh:
            pickle.dump(saved, fh)
    out = {}
    for name, p in preds.items():
        sub = subgroup_rmse(p, rate, top)
        sub["2022-26"] = float(score(p, scored[scored["season"] >= 2022], centered=True)
                               .loc["all", "model"])
        out[name] = {"inputs": len(feats.get(name, base)),
                     "holdout": float(score(p, scored, centered=True).loc["all", "model"]),
                     **sub}
    t = pd.DataFrame(out).T
    print(t.round(4).to_string())
    for v in variants:
        print(f"{v} against current:", (t.loc[v].drop("inputs") / t.loc["current"].drop("inputs")
                                         - 1).map("{:+.2%}".format).to_dict())


if __name__ == "__main__":
    main()
