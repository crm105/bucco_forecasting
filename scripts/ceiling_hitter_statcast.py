"""Ceiling check: pitch-level hitter skills not yet in the models, against the frontier's
offense error (docs/R&D/statcast_rates.md, steamer_comparison.md).

The hitter models already take Statcast season summaries (features.SC_COMMON, SC_ONLY: xwOBA,
average exit velocity and launch angle, barrels, hard-hit, sweet spot, whiff, chase, zone swing
and contact, bat speed). These are built from MLB pitches (regular season, 2015-26), per hitter
and season, 150+ batted balls or 600+ pitches seen:

* ev90, ev_max: 90th percentile and maximum exit velocity (power ceiling, less diluted by weak
  contact than the average);
* la_sd: spread of launch angle (consistency);
* pull_air: pulled fly balls and line drives per batted ball;
* whiff_fb, whiff_brk, whiff_off: whiffs per swing against fastballs, breaking balls, offspeed;
* xwoba_95: expected wOBA on contact against pitches 95 mph or faster;
* heart_swing, chase_take: swings at pitches in the heart of the zone, takes of pitches well
  outside it (swing decisions);
* dre_swing: run value per pitch of his swing decisions and contact (delta_run_exp, summed
  per pitch seen).

Target: next season's offense error, actual minus frontier offense runs per 600 PA (centered
by season, 100+ PA, weighted by PA). Each target season is predicted from a fit on the other
seasons (leave one season out). Reported: RMSE before and after, over all, the top consensus
fifth and hitters 34+ (where Steamer beats us), and the share of Steamer's edge explained (the
fit's correlation with Steamer minus ours).

    PYTHONPATH=scripts uv run python scripts/ceiling_hitter_statcast.py
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
from compare_steamer import frame, history, load, rate_sample

PITCHES = "data/cache/savant/pitches/*.parquet"
FEATS = ["ev90", "ev_max", "la_sd", "pull_air", "whiff_fb", "whiff_brk", "whiff_off",
         "xwoba_95", "heart_swing", "chase_take", "dre_swing"]
SWINGS = ("'swinging_strike', 'swinging_strike_blocked', 'foul', 'foul_tip', 'hit_into_play', "
          "'foul_bunt', 'missed_bunt'")
WHIFFS = "'swinging_strike', 'swinging_strike_blocked', 'missed_bunt'"


def skills() -> pd.DataFrame:
    q = f"""
    with p as (
        select game_year as season, batter as mlbam_id, stand, pitch_type, release_speed,
               description, launch_speed, launch_angle, bb_type, hc_x, hc_y, plate_x, plate_z,
               sz_top, sz_bot, delta_run_exp, estimated_woba_using_speedangle as xw,
               description in ({SWINGS}) as swing, description in ({WHIFFS}) as whiff,
               type = 'X' and launch_speed is not null as bip,
               case when pitch_type in ('FF', 'SI', 'FC') then 'fb'
                    when pitch_type in ('SL', 'CU', 'KC', 'SV', 'ST', 'CS') then 'brk'
                    when pitch_type in ('CH', 'FS', 'FO', 'SC') then 'off' end as grp,
               abs(plate_x) < 0.56 and plate_z between sz_bot + (sz_top - sz_bot) / 3
                   and sz_top - (sz_top - sz_bot) / 3 as heart,
               abs(plate_x) > 1.1 or plate_z > sz_top + 0.5 or plate_z < sz_bot - 0.5 as waste,
               -- spray angle in degrees, positive to the pull side
               degrees(atan((hc_x - 125.42) / (198.27 - hc_y)))
                   * case when stand = 'R' then -1 else 1 end as spray
        from '{PITCHES}' where game_type = 'R' and game_year <> 2020)
    select season, mlbam_id, count(*) as pitches, sum(bip::int) as bip,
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
    s = duckdb.sql(q).df()
    s = s[(s["bip"] >= 150) | (s["pitches"] >= 600)].copy()
    s["season"] = s["season"] + 1 + (s["season"] + 1 == 2020)      # inputs for next season
    return s


def main() -> None:
    proj, act, bat, _ = load()
    x = frame(proj, act, history(bat, "pa"), "batting")
    r = rate_sample(x, "batting")
    r["err"] = r["a_runs"] - r["p_runs_ours"]
    r["edge"] = r["p_runs_steamer"] - r["p_runs_ours"]
    avg = (r["p_runs_ours"] + r["p_runs_steamer"]) / 2
    r["top"] = avg >= avg.quantile(0.8)
    d = r.merge(skills(), on=["season", "mlbam_id"])
    for c in FEATS:      # center by season, missing at the mean
        d[c] = d[c].astype(float)
        d[c] = (d[c] - d.groupby("season")[c].transform("mean")).fillna(0.0)
        d[c] = d[c] / d[c].std()
    pred = pd.Series(0.0, index=d.index)
    for s in sorted(d["season"].unique()):
        tr, te = d[d["season"] != s], d["season"] == s
        X = np.column_stack([np.ones(len(tr)), tr[FEATS]])
        W = np.sqrt(tr["pt"] / tr["pt"].sum()).to_numpy()
        b = np.linalg.lstsq(X * W[:, None], tr["err"].to_numpy() * W, rcond=None)[0]
        pred[te] = b[0] + d.loc[te, FEATS].to_numpy() @ b[1:]
    d["adj"] = d["err"] - pred

    def rmse(e, w):
        return float(np.sqrt(np.average(e ** 2, weights=w)))

    print(f"{len(d)} hitter-seasons {d['season'].min()}-{d['season'].max()} with Statcast the "
          f"season before (of {len(r)} rated)\n")
    print(f"{'group':<22}{'n':>6}{'RMSE':>9}{'with':>9}{'change':>9}")
    for name, g in (("all", d), ("top fifth", d[d["top"]]), ("age 34+", d[d["age"] >= 34]),
                    ("2022-26", d[d["season"] >= 2022])):
        a, b = rmse(g["err"], g["pt"]), rmse(g["adj"], g["pt"])
        print(f"{name:<22}{len(g):>6}{a:>9.3f}{b:>9.3f}{b / a - 1:>+9.2%}")
    c = np.corrcoef(pred, d["edge"])[0, 1]
    print(f"\ncorrelation of the out-of-sample fit with Steamer minus ours: {c:+.3f}")
    print("\nper input, alone (in-sample t on the error; correlation with Steamer's edge):")
    for f in FEATS:
        X = np.column_stack([np.ones(len(d)), d[f]])
        W = (d["pt"] / d["pt"].sum()).to_numpy()
        XtX = X.T @ (X * W[:, None])
        b = np.linalg.solve(XtX, X.T @ (d["err"].to_numpy() * W))
        res = d["err"].to_numpy() - X @ b
        se = np.sqrt((W * res ** 2).sum() * len(d) / (len(d) - 2)
                     * np.linalg.inv(XtX)[1, 1] / len(d))
        print(f"   {f:<12} t {b[1] / se:+5.1f}   edge r {np.corrcoef(d[f], d['edge'])[0, 1]:+.3f}")


if __name__ == "__main__":
    main()
