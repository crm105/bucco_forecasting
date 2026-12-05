"""Hitter skills as single half-life estimates: inputs of the hitter offense model
(docs/R&D/statcast_rates.md).

Each skill (SKILLS) is one exponentially weighted average over the hitter's MLB regular-season
events (pitches, swings, batted balls, plate appearances or tracked swings, whichever the skill
counts), weighted by how many events of that kind came after it, across season boundaries;
minor-league and off-season time does not age it. Every event's value is first centered on its
season's league average, so league-wide shifts (exit velocity, the 2020 Hawk-Eye switch) drop
out.

The half-life is derived per skill, not searched: the steady-state Kalman filter of a skill that
drifts as a random walk and is seen with noise (`parameters`):
* r, noise per event: the pooled within-player-season variance of the event's value;
* talent variance s2: the variance of players' season means minus the average noise r / n;
* drift q per event: 2 s2 (1 - rho) / n_season, rho the true-talent correlation from one season
  to the next and n_season the median events of a player-season with MIN_EVENTS+;
* weight per event K = (-lam + sqrt(lam^2 + 4 lam)) / 2, lam = q / r.
Every half-life is multiplied by HL_SCALE (1: as derived). Half-lives 2 to 4 times longer predict
next season's skills better, but 3x tied the current offense model where 1x improved it; 2x is
left to retest (docs/R&D/statcast_rates.md).

The estimate is shrunk toward the league (0) by k = r / s2 events: hl_<skill> = sum w (x -
league) / (sum w + k), with its effective sample hln_<skill> = sum w. All parameters for a
target season come from the seasons before it (2020 left out of the parameters, its events
kept).

The offense model takes them in place of the per-season Statcast inputs of the measures they
cover (REPLACES; `replaced`), adopted 2026-12-05: offense RMSE 16.139 to 16.115 with 242 inputs
instead of 297 (2022-26 -0.47%). `features` caches to OUT, rebuilt when the saved pitches change.
"""

from __future__ import annotations

import logging

import duckdb
import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR
from bucco.extract.savant_pitches import PITCHES_DIR

log = logging.getLogger(__name__)

OUT = CACHE_DIR / "derived" / "hitter_skills.parquet"
HL_SCALE = 1.0
MIN_EVENTS = 50                 # a player-season counts toward the parameter estimates
FIRST_TARGET = 2016             # the first season with a Statcast season before it
SWINGS = ("'swinging_strike', 'swinging_strike_blocked', 'foul', 'foul_tip', 'hit_into_play', "
          "'foul_bunt', 'missed_bunt'")
WHIFFS = "'swinging_strike', 'swinging_strike_blocked', 'missed_bunt'"
# skill: (events counted, value): SQL over one pitch, true when the pitch is an event of that
# kind, and its value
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
FEATURES = [f"hl_{k}" for k in SKILLS] + [f"hln_{k}" for k in SKILLS]
# Statcast season measure (features.SC_COMMON, SC_ONLY) -> the skill that covers it
REPLACES = {"xwoba": "xwoba", "exit_velocity_avg": "ev", "launch_angle_avg": "la",
            "barrel_batted_rate": "barrel", "hard_hit_percent": "hard",
            "sweet_spot_percent": "sweet", "whiff_percent": "whiff",
            "oz_swing_percent": "chase", "z_swing_percent": "zone_swing",
            "iz_contact_percent": "z_contact", "k_percent": "k", "bb_percent": "bb",
            "avg_swing_speed": "bat_speed", "fast_swing_rate": "fast_swing",
            "attack_angle": "attack_angle"}


def replaced(columns) -> list[str]:
    """The Statcast inputs in `columns` (sc1-3_, scavg_, scd_, scs150_, scs600_) of a measure in
    REPLACES."""
    return [c for c in columns if c.startswith("sc") and c.split("_", 1)[1] in REPLACES]


def games(pitches=PITCHES_DIR) -> pd.DataFrame:
    """Per hitter and game: n_<skill>, s_<skill> (sum of values) and q_<skill> (sum of squares),
    sorted by hitter and date."""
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
        from '{pitches}/*.parquet' where game_type = 'R')
    select season, mlbam_id, game_date, {", ".join(aggs)}
    from p group by 1, 2, 3"""
    return tidy_games(duckdb.sql(q).df())


def tidy_games(g: pd.DataFrame) -> pd.DataFrame:
    """Counts as floats, missing sums as 0, sorted by hitter and date."""
    g = g.copy()
    for k in SKILLS:
        g[f"n_{k}"] = g[f"n_{k}"].astype(float)
        g[[f"s_{k}", f"q_{k}"]] = g[[f"s_{k}", f"q_{k}"]].astype(float).fillna(0.0)
    return g.sort_values(["mlbam_id", "game_date"]).reset_index(drop=True)


def parameters(seasons: pd.DataFrame, k: str, before: int) -> dict | None:
    """Half-life parameters of skill k from the player-seasons (n_, s_, q_ summed by season and
    hitter) before `before`, without 2020; None if there are too few."""
    d = seasons[(seasons["season"] < before) & (seasons["season"] != 2020)]
    n, s, q = d[f"n_{k}"], d[f"s_{k}"], d[f"q_{k}"]
    ok = n >= 2
    r = float(((q - s ** 2 / n)[ok]).sum() / (n[ok] - 1).sum()) if ok.any() else np.nan
    big = d[n >= MIN_EVENTS].copy()
    if len(big) < 30 or not np.isfinite(r) or r <= 0:
        return None
    big["m"] = big[f"s_{k}"] / big[f"n_{k}"]
    s2 = float(np.nanmean([g["m"].var() - (r / g[f"n_{k}"]).mean()
                           for _, g in big.groupby("season")]))
    if not s2 > 0:
        return None
    a = big[["season", "mlbam_id", "m"]]
    b = a.assign(season=a["season"].map(lambda y: y + 1 + (y + 1 == 2020)))
    pairs = a.merge(b, on=["season", "mlbam_id"], suffixes=("", "_prev"))
    covs = [np.cov(g["m"], g["m_prev"])[0, 1] for _, g in pairs.groupby("season") if len(g) > 10]
    if not covs:
        return None
    rho = float(np.clip(np.mean(covs) / s2, 0.05, 0.999))
    n_season = float(big[f"n_{k}"].median())
    lam = 2 * s2 * (1 - rho) / n_season / r
    gain = (-lam + np.sqrt(lam ** 2 + 4 * lam)) / 2
    return {"half_life": float(np.log(0.5) / np.log(1 - gain)), "shrink": r / s2, "rho": rho,
            "n_season": n_season}


def estimates(g: pd.DataFrame, targets, scale: float = HL_SCALE
              ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(season = target season, mlbam_id and FEATURES from the games before it; the parameters
    by target and skill). `g`: `games()`; `scale` multiplies every derived half-life."""
    seasons = g.groupby(["season", "mlbam_id"]).sum(numeric_only=True).reset_index()
    centered = {}
    for k in SKILLS:           # center every event on its season's league mean
        lg = seasons.groupby("season")[f"s_{k}"].sum() / seasons.groupby("season")[f"n_{k}"].sum()
        centered[f"c_{k}"] = g[f"s_{k}"] - g[f"n_{k}"] * g["season"].map(lg).fillna(0.0)
    g = pd.concat([g, pd.DataFrame(centered)], axis=1)
    out, params = [], []
    for t in targets:
        h = g[g["season"] < t]
        if h.empty:
            continue
        cols = {}
        for k in SKILLS:
            p = parameters(seasons, k, t)
            if p is None:
                continue
            params.append({"target": t, "skill": k, **p})
            n = h[f"n_{k}"]
            after = n.groupby(h["mlbam_id"]).transform("sum") - n.groupby(h["mlbam_id"]).cumsum()
            w = 0.5 ** (after / (scale * p["half_life"]))
            num = (w * h[f"c_{k}"]).groupby(h["mlbam_id"]).sum()
            neff = (w * n).groupby(h["mlbam_id"]).sum()
            cols[f"hl_{k}"] = (num / (neff + p["shrink"])).where(neff > 0)
            cols[f"hln_{k}"] = neff.where(neff > 0)
        if cols:
            out.append(pd.DataFrame(cols).reset_index().assign(season=t))
    est = pd.concat(out, ignore_index=True).reindex(columns=["season", "mlbam_id", *FEATURES])
    return est, pd.DataFrame(params)


def features(pitches=PITCHES_DIR, out=OUT) -> pd.DataFrame:
    """season (the target), mlbam_id and FEATURES, FIRST_TARGET to the season after the last
    with pitches (no 2020). Read from `out` unless a pitch file is newer."""
    files = list(pitches.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no saved pitches in {pitches}: run `bucco extract savant-pitches`")
    if out is not None and out.exists() and out.stat().st_mtime >= max(
            f.stat().st_mtime for f in files):
        return pd.read_parquet(out)
    log.info("Building hitter half-life skills")
    g = games(pitches)
    last = int(g["season"].max())
    est = estimates(g, [t for t in range(FIRST_TARGET, last + 2) if t != 2020])[0]
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        est.to_parquet(out)
    return est
