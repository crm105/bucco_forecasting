"""Decline from peak in Statcast skills: an optional input group of the learned models
(docs/R&D/peak_decline.md).

For each measure (MEASURES) and target season t, from Savant seasons 2015..t-1
(staging.stg_savant__players, the player qualified: PA or batters faced >= MIN_PA, scaled by the
season's length), each value centred on its season's PA-weighted league mean and signed so that
higher is better:
  pk_<m>     the best season (the peak level)
  pks_<m>    seasons from the peak season to t-1 (0: last season was the peak)
  pkd1_<m>   the last qualified season minus the peak (<= 0)
  pkd2_<m>   the last two qualified seasons, PA-weighted, minus the peak
Missing when the player has no qualified season before t. Nothing after t-1 is used.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from bucco.config import DUCKDB_PATH

MIN_PA = 100.0
SEASON_GAMES = {2020: 60}
# measure: (Savant column expression, +1 if higher is better for the player, else -1)
MEASURES = {
    "batter": {
        "bat_speed": ("avg_swing_speed", 1), "fast_swing": ("fast_swing_rate", 1),
        "squared_up": ("squared_up_swing", 1), "sprint": ("sprint_speed", 1),
        "ev": ("exit_velocity_avg", 1), "hard": ("hard_hit_percent", 1),
        "barrel": ("barrel_batted_rate", 1), "xwoba": ("xwoba", 1),
        "z_contact": ("iz_contact_percent", 1), "whiff": ("whiff_percent", -1),
        "chase": ("oz_swing_percent", -1)},
    "pitcher": {
        "fb_velo": ("coalesce(ff_speed, si_speed)", 1), "ff_velo": ("ff_speed", 1),
        "si_velo": ("si_speed", 1), "fc_velo": ("fc_speed", 1), "sl_velo": ("sl_speed", 1),
        "ff_spin": ("ff_avg_spin", 1), "si_spin": ("si_avg_spin", 1),
        "sl_spin": ("sl_avg_spin", 1), "ff_ivb": ("ff_avg_break_z_induced", 1),
        "si_ivb": ("si_avg_break_z_induced", -1), "sl_hb": ("abs(sl_avg_break_x)", 1),
        "whiff": ("whiff_percent", 1), "k": ("k_percent", 1), "bb": ("bb_percent", -1),
        "xwoba": ("xwoba", -1), "ev": ("exit_velocity_avg", -1),
        "hard": ("hard_hit_percent", -1), "chase": ("oz_swing_percent", 1)},
}
PREFIXES = ("pk", "pks", "pkd1", "pkd2")


def names(kind: str) -> list[str]:
    return [f"{p}_{m}" for m in MEASURES[kind] for p in PREFIXES]


def seasons(kind: str, path=DUCKDB_PATH) -> pd.DataFrame:
    """season, mlbam_id, pa and one signed, season-centred column per measure (NaN where the
    player did not qualify or has no value)."""
    cols = ", ".join(f"{expr} as {m}" for m, (expr, _) in MEASURES[kind].items())
    with duckdb.connect(str(path), read_only=True) as con:
        s = con.execute(f"select season, mlbam_id, pa, {cols} from staging.stg_savant__players "
                        "where player_type = ?", [kind]).df()
    need = MIN_PA * s["season"].map(SEASON_GAMES).fillna(162.0) / 162.0
    s = s[s["pa"] >= need].copy()
    for m, (_, sign) in MEASURES[kind].items():
        ok = s[m].notna()
        num = (s[m] * s["pa"]).where(ok).groupby(s["season"]).transform("sum")
        den = s["pa"].where(ok).groupby(s["season"]).transform("sum")
        s[m] = sign * (s[m] - num / den)
    return s


def features(kind: str, targets, path=DUCKDB_PATH) -> pd.DataFrame:
    """season (the target), mlbam_id and `names(kind)` for every player with a qualified season
    before each target."""
    s = seasons(kind, path)
    out = []
    last = int(s["season"].max()) + 1          # the upcoming season at most
    for t in sorted({int(x) for x in targets if int(x) <= last}):
        h = s[s["season"] < t]
        if h.empty:
            continue
        frame = pd.DataFrame({"mlbam_id": h["mlbam_id"].unique()})
        for m in MEASURES[kind]:
            v = h[["mlbam_id", "season", "pa", m]].dropna(subset=[m])
            if v.empty:
                continue
            peak = v.loc[v.groupby("mlbam_id")[m].idxmax()].set_index("mlbam_id")
            v = v.sort_values(["mlbam_id", "season"])
            last = v.groupby("mlbam_id").tail(1).set_index("mlbam_id")[m]
            two = v.groupby("mlbam_id").tail(2)
            last2 = (two[m] * two["pa"]).groupby(two["mlbam_id"]).sum() \
                / two.groupby("mlbam_id")["pa"].sum()
            ids = frame["mlbam_id"]
            frame[f"pk_{m}"] = ids.map(peak[m])
            frame[f"pks_{m}"] = ids.map((t - 1) - peak["season"])
            frame[f"pkd1_{m}"] = ids.map(last) - frame[f"pk_{m}"]
            frame[f"pkd2_{m}"] = ids.map(last2) - frame[f"pk_{m}"]
        out.append(frame.assign(season=t))
    f = pd.concat(out, ignore_index=True)
    for c in names(kind):
        if c not in f:
            f[c] = np.nan
    return f[["season", "mlbam_id", *names(kind)]]
