"""Inputs for the learned player models, from the dbt feature tables.

marts.ml_batter_features and marts.ml_pitcher_features hold one row per player and target season
(everyone with an MLB or minor-league line in the four seasons before, or on an Opening Day
40-man roster) with no projection as an input: lags y1_ to y4_, totals and plain averages over
the last 2 to 4 seasons, last season's second half and targets. marts.ml_statcast_features adds
Statcast for the three seasons before, their average and the change from two seasons back
(from target season 2016; missing before, which with `season` tells the models a row is from
before Statcast). This module loads them and names each model's inputs.
"""

from __future__ import annotations

import duckdb
import pandas as pd

from bucco.config import DUCKDB_PATH

LAG_YEARS = (1, 2, 3, 4)
AGG_YEARS = (2, 3, 4)

BAT_LAGS = ["pa", "games", "mlb_pa", "pos600", "bsr600", "milb_share", "milb_level", "off600",
            "k", "bbr", "hrr", "sbr", "iso", "babip", "il_days", "il_stints", "on_60_day"]
BAT_TOTALS = ["pa", "games", "il_days"]
BAT_AVERAGES = ["off600", "k", "bbr", "hrr", "sbr", "iso", "babip"]
BAT_HALF = ["vol", "share", "off600", "k", "bbr", "hrr", "sbr", "iso", "babip", "d_off600"]

PIT_LAGS = ["bf", "ip", "gs", "games", "mlb_ip", "mlb_gs", "gs_share", "milb_share",
            "milb_level", "k700", "bb700", "hr700", "other700", "go", "il_days", "il_stints",
            "on_60_day"]
PIT_TOTALS = ["bf", "ip", "gs", "games", "mlb_ip", "mlb_gs", "il_days"]
PIT_AVERAGES = ["gs_share", "k700", "bb700", "hr700", "other700", "go"]
PIT_HALF = ["vol", "share", "gs_share", "k", "bb", "hr", "go", "d_k"]

SC_COMMON = ["xwoba", "exit_velocity_avg", "launch_angle_avg", "barrel_batted_rate",
             "hard_hit_percent", "sweet_spot_percent", "whiff_percent", "oz_swing_percent",
             "z_swing_percent", "iz_contact_percent", "k_percent", "bb_percent"]
SC_ONLY = {"batter": ["sprint_speed", "avg_swing_speed", "fast_swing_rate", "squared_up_swing",
                      "attack_angle"],
           "pitcher": ["fb_speed", "sl_speed", "ff_spin", "ff_ivb", "si_spin", "si_ivb",
                       "sl_spin", "sl_hbreak"]}


def statcast(kind: str) -> list[str]:
    measures = SC_COMMON + SC_ONLY[kind]
    return ([f"sc{k}_{c}" for k in (1, 2, 3) for c in [*measures, "sc_pa"]]
            + [f"scavg_{c}" for c in measures] + [f"scd_{c}" for c in measures])


def history(kind: str) -> list[str]:
    """Every history input of `kind` ("batter" or "pitcher"): lags, totals, averages, last
    season's second half and Statcast."""
    lags, totals, avgs, half = ((BAT_LAGS, BAT_TOTALS, BAT_AVERAGES, BAT_HALF) if kind == "batter"
                                else (PIT_LAGS, PIT_TOTALS, PIT_AVERAGES, PIT_HALF))
    return ([f"y{k}_{c}" for k in LAG_YEARS for c in lags]
            + [f"tot{n}_{c}" for n in AGG_YEARS for c in totals]
            + [f"avg{n}_{c}" for n in AGG_YEARS for c in avgs]
            + [f"y1h2_{c}" for c in half] + statcast(kind))


def load(kind: str, path=DUCKDB_PATH) -> pd.DataFrame:
    """marts.ml_{kind}_features with that type's Statcast inputs (left join)."""
    measures = [c for c in statcast(kind)]
    with duckdb.connect(str(path), read_only=True) as con:
        f = con.sql(f"select * from marts.ml_{kind}_features").df()
        sc = con.execute(f"select season, mlbam_id, {', '.join(measures)} "
                         "from marts.ml_statcast_features where player_type = ?", [kind]).df()
    f = f.merge(sc, on=["season", "mlbam_id"], how="left")
    f["on_od_40"] = f["on_od_40"].astype(bool)
    return f
