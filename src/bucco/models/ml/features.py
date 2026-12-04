"""Inputs for the learned player models, from the dbt feature tables.

marts.ml_batter_features and marts.ml_pitcher_features hold one row per player and target season
(everyone with an MLB or minor-league line in the four seasons before, or on an Opening Day
40-man roster) with no projection as an input: lags y1_ to y4_, totals and plain averages over
the last 2 to 4 seasons, last season's second half and targets. marts.ml_statcast_features adds
Statcast for the three seasons before, their average and the change from two seasons back
(from target season 2016; missing before, which with `season` tells the models a row is from
before Statcast) and the same shrunk toward the league average (scs{R}_). marts.ml_batter_shrunk
and marts.ml_pitcher_shrunk add each rate of the three seasons before weighted and shrunk toward
the league average (s{R}{w}_), its reliability (rel{R}{w}) and playing-time baselines (pt_).
This module loads them and names each model's inputs.

Pitchers' arsenal inputs (docs/R&D/pitcher_embedding.md) are optional, by name in `stuff`:
"groups" (marts.ml_arsenal_features: pitch-group usage and shape, loaded here) and
"archetypes" (bucco.models.ml.arsenal: the mix over learned pitch archetypes and their shape,
fitted per target season and added by bucco.models.ml.pitchers).
"""

from __future__ import annotations

import duckdb
import pandas as pd

from bucco.config import DUCKDB_PATH

LAG_YEARS = (1, 2, 3, 4)
AGG_YEARS = (2, 3, 4)

BAT_LAGS = ["pa", "games", "mlb_pa", "pos600", "bsr600", "milb_share", "milb_level", "off600",
            "off600_mle",
            "k", "bbr", "hrr", "sbr", "iso", "babip", "il_days", "il_stints", "on_60_day"]
BAT_TOTALS = ["pa", "games", "il_days"]
BAT_AVERAGES = ["off600", "off600_mle", "k", "bbr", "hrr", "sbr", "iso", "babip"]
BAT_HALF = ["vol", "share", "off600", "k", "bbr", "hrr", "sbr", "iso", "babip", "d_off600"]

PIT_LAGS = ["bf", "ip", "gs", "games", "mlb_ip", "mlb_gs", "gs_share", "milb_share",
            "milb_level", "k700", "bb700", "hr700", "other700", "k700_mle", "bb700_mle",
            "hr700_mle", "other700_mle", "go", "il_days", "il_stints", "on_60_day"]
PIT_TOTALS = ["bf", "ip", "gs", "games", "mlb_ip", "mlb_gs", "il_days"]
PIT_AVERAGES = ["gs_share", "k700", "bb700", "hr700", "other700", "k700_mle", "bb700_mle",
                "hr700_mle", "other700_mle", "go"]
PIT_HALF = ["vol", "share", "gs_share", "k", "bb", "hr", "go", "d_k"]

SC_COMMON = ["xwoba", "exit_velocity_avg", "launch_angle_avg", "barrel_batted_rate",
             "hard_hit_percent", "sweet_spot_percent", "whiff_percent", "oz_swing_percent",
             "z_swing_percent", "iz_contact_percent", "k_percent", "bb_percent"]
SC_ONLY = {"batter": ["sprint_speed", "avg_swing_speed", "fast_swing_rate", "squared_up_swing",
                      "attack_angle"],
           "pitcher": ["fb_speed", "sl_speed", "ff_spin", "ff_ivb", "si_spin", "si_ivb",
                       "sl_spin", "sl_hbreak"]}


SC_SHRINK = (150, 600)                  # league-average PA mixed into scs{R}_
SHRINK_WEIGHTS = ("e", "r")             # equal, 5/4/3 (macro shrink_weights)
SHRINK_VOLUMES = (200, 600, 1200)       # league-average PA or BF mixed in (shrink_volumes)
BAT_SHRUNK = ["off600", "off600_mle", "k", "bbr", "hrr", "sbr", "iso", "babip"]
PIT_SHRUNK = ["k700", "bb700", "hr700", "other700", "fip700", "k700_mle", "bb700_mle",
              "hr700_mle", "other700_mle", "fip700_mle", "go"]
BAT_BASELINES = ["pa", "mlb_pa"]
PIT_BASELINES = ["ip", "mlb_ip", "gs", "mlb_gs"]


def statcast(kind: str) -> list[str]:
    measures = SC_COMMON + SC_ONLY[kind]
    return ([f"sc{k}_{c}" for k in (1, 2, 3) for c in [*measures, "sc_pa"]]
            + [f"scavg_{c}" for c in measures] + [f"scd_{c}" for c in measures]
            + [f"scs{r}_{c}" for r in SC_SHRINK for c in measures])


def shrunk(kind: str) -> list[str]:
    """The shrunk rates, their reliability and the playing-time baselines of `kind`
    (marts.ml_{kind}_shrunk)."""
    rates, vols = ((BAT_SHRUNK, BAT_BASELINES) if kind == "batter"
                   else (PIT_SHRUNK, PIT_BASELINES))
    return ([f"rel{r}{w}" for w in SHRINK_WEIGHTS for r in SHRINK_VOLUMES]
            + [f"s{r}{w}_{c}" for w in SHRINK_WEIGHTS for r in SHRINK_VOLUMES for c in rates]
            + [f"pt_{a}_{v}" for a in ("a", "b") for v in vols])


def history(kind: str) -> list[str]:
    """Every history input of `kind` ("batter" or "pitcher"): lags, totals, averages, last
    season's second half, shrunk rates and playing-time baselines, and Statcast."""
    lags, totals, avgs, half = ((BAT_LAGS, BAT_TOTALS, BAT_AVERAGES, BAT_HALF) if kind == "batter"
                                else (PIT_LAGS, PIT_TOTALS, PIT_AVERAGES, PIT_HALF))
    return ([f"y{k}_{c}" for k in LAG_YEARS for c in lags]
            + [f"tot{n}_{c}" for n in AGG_YEARS for c in totals]
            + [f"avg{n}_{c}" for n in AGG_YEARS for c in avgs]
            + [f"y1h2_{c}" for c in half] + shrunk(kind) + statcast(kind))


STUFF = ("groups", "archetypes", "pitch_value", "pv_stuff", "pv_groups", "pv2")
ARSENAL_GROUP_MEASURES = (
    [f"{g}_{m}" for g in ("fb", "brk", "off") for m in ("use", "speed", "spin", "hb", "ivb")]
    + [f"{g}_d{m}" for g in ("brk", "off") for m in ("speed", "hb", "ivb")]
    + ["arm_angle", "n_types"])


def stuff_features(stuff=()) -> list[str]:
    """The arsenal inputs of each name in `stuff` (STUFF)."""
    from bucco.models.ml import arsenal, pitch_value

    unknown = set(stuff) - set(STUFF)
    if unknown:
        raise ValueError(f"unknown arsenal inputs {sorted(unknown)}; choose from {STUFF}")
    out = []
    if "groups" in stuff:
        out += ["ar1_pa", "ar2_pa"] + [f"{p}_{c}" for p in ("ar1", "ar2", "aravg", "ard", "ars300")
                                       for c in ARSENAL_GROUP_MEASURES]
    if "archetypes" in stuff:
        out += arsenal.feature_names()
    if {"pv2", "pitch_value"} <= set(stuff) or {"pv2", "pv_groups"} <= set(stuff):
        raise ValueError("pv2 replaces pitch_value; use one of them")
    if "pv_groups" in stuff:
        out += pitch_value.feature_names(groups=True)
    elif "pitch_value" in stuff or "pv2" in stuff:
        out += pitch_value.feature_names()
    elif "pv_stuff" in stuff:
        out += pitch_value.feature_names(("pvst",))
    return out


def load(kind: str, path=DUCKDB_PATH, stuff=()) -> pd.DataFrame:
    """marts.ml_{kind}_features with its shrunk inputs and that type's Statcast inputs, and for
    pitchers the arsenal inputs named in `stuff`."""
    measures = statcast(kind)
    with duckdb.connect(str(path), read_only=True) as con:
        f = con.sql(f"select f.*, s.* exclude (season, mlbam_id) "
                    f"from marts.ml_{kind}_features as f "
                    f"left join marts.ml_{kind}_shrunk as s using (season, mlbam_id)").df()
        sc = con.execute(f"select season, mlbam_id, {', '.join(measures)} "
                         "from marts.ml_statcast_features where player_type = ?", [kind]).df()
    f = f.merge(sc, on=["season", "mlbam_id"], how="left")
    extra = load_stuff(stuff, path) if stuff else None
    if extra is not None:
        f = f.merge(extra, on=["season", "mlbam_id"], how="left")
    f["on_od_40"] = f["on_od_40"].astype(bool)
    return f


def load_stuff(stuff, path=DUCKDB_PATH) -> pd.DataFrame | None:
    """season, mlbam_id and the pitch-group inputs ("groups") and pitch-value inputs
    ("pitch_value"; "pv_stuff" for its stuff part only; "pv_groups" adding grades by
    pitch group; "pv2" version 2's overall grades) named in `stuff`, else None.
    Archetype inputs depend on the target season (a mixture fitted on the seasons before it),
    so bucco.models.ml.pitchers adds them per target season (arsenal.by_target)."""
    from bucco.models.ml import pitch_value

    stuff_features(stuff)                       # checks the names
    key = ["season", "mlbam_id"]
    parts = []
    if "groups" in stuff:
        cols = stuff_features(("groups",))
        with duckdb.connect(str(path), read_only=True) as con:
            parts.append(con.sql(f"select season, mlbam_id, {', '.join(cols)} "
                                 "from marts.ml_arsenal_features").df())
    if {"pitch_value", "pv_stuff", "pv_groups"} & set(stuff):     # grades never use later pitches
        parts.append(pitch_value.features(pitch_value.load_grades()))
    if "pv2" in stuff:
        from bucco.models.ml import pitch_value_v2

        parts.append(pitch_value.features(pitch_value_v2.load_grades()))
    if not parts:
        return None
    out = parts[0]
    for part in parts[1:]:
        out = out.merge(part, on=key, how="outer")
    return out
