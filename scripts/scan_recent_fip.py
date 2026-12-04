"""The counterfactual to scan_recent_windows.py: recent form in outcomes (FIP's events) instead
of stuff. Does a pitcher's late-season FIP predict next season beyond his full-season FIP, at
which half-life, for starters and relievers, and does it add anything beyond recent stuff?

Per plate appearance (Statcast, regular season), FIP runs saved: -(13 HR + 3 (BB + HBP) - 2 K)/9
per batter faced is not on an innings scale, so each PA is valued as
    v = -(13 hr + 3 (bb + hbp) - 2 k) x (league IP per BF) / 9
less its season's league mean (runs saved per batter faced, 0 = average). Windows are counted in
pitches, as for stuff: a PA's weight is that of its last pitch (half-life H pitches, or inside
the last N pitches). Each grade is shrunk to 0 by SHRINK_BF batters faced (the recency-weighted
one by the same share of its weight). Added information: window minus full season.

Targets and roles as in scan_recent_windows.py, plus next season's FIP runs saved per batter.
The last table adds recent FIP on top of the full-season stuff and FIP grades and the stuff
half-life 250 window (the input being fitted), to see if outcomes carry anything stuff doesn't.

    PYTHONPATH=scripts uv run python scripts/scan_recent_fip.py
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
from eval_recent_grades import EXP, nxt, wls
from scan_recent_windows import windows as stuff_windows

from bucco.config import DUCKDB_PATH

PITCHES = "data/cache/savant/pitches/*.parquet"
SHRINK_BF = 80.0           # about the 300 pitches stuff is shrunk by
LAST_N = (250, 500, 1000, 1500)
HALF_LIVES = (100, 250, 500, 1000, 2000, 4000)


def pa_values() -> pd.DataFrame:
    """season, mlbam_id, k (pitches thrown after this PA's last pitch that season), v."""
    q = f"""
        with p as (
            select game_year as season, pitcher as mlbam_id, events,
                   row_number() over (partition by game_year, pitcher
                       order by game_date desc, game_pk desc, at_bat_number desc,
                                pitch_number desc) - 1 as k
            from '{PITCHES}' where game_type = 'R' and game_year <> 2020)
        select season, mlbam_id, k,
               case when events = 'home_run' then 1 else 0 end as hr,
               case when events in ('walk', 'hit_by_pitch') then 1 else 0 end as bbh,
               case when events in ('strikeout', 'strikeout_double_play') then 1 else 0 end as so
        from p where events is not null and events not in ('truncated_pa', 'intent_walk')"""
    x = duckdb.sql(q).df()
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        lg = con.sql("select season, sum(ip) / sum(bf) as ip_bf from marts.player_pitching_seasons "
                     "group by season").df()
    x = x.merge(lg, on="season")
    x["v"] = -(13 * x["hr"] + 3 * x["bbh"] - 2 * x["so"]) * x["ip_bf"] / 9
    x["v"] -= x.groupby("season")["v"].transform("mean")
    return x[["season", "mlbam_id", "k", "v"]]


def fip_windows() -> tuple[pd.DataFrame, list[str]]:
    x = pa_values()
    g = x.groupby(["season", "mlbam_id"])
    n = g.size()
    out = {"fip_full": g["v"].sum() * 100 / (n + SHRINK_BF), "bf": n}
    for m in LAST_N:
        gm = x[x["k"] < m].groupby(["season", "mlbam_id"])["v"]
        out[f"fip_last{m}"] = gm.sum() * 100 / (gm.size() + SHRINK_BF)
    for h in HALF_LIVES:
        w = 0.5 ** (x["k"] / h)
        num = (x["v"] * w).groupby([x["season"], x["mlbam_id"]]).sum() * 100
        den = w.groupby([x["season"], x["mlbam_id"]]).sum()
        out[f"fip_hl{h}"] = num / (den + SHRINK_BF * den / n)
    names = [f"last{m}" for m in LAST_N] + [f"hl{h}" for h in HALF_LIVES]
    return pd.DataFrame(out).reset_index(), names


def gain(x, target, w, base_cols, add):
    base, _, _ = wls(x[target].to_numpy(), x[base_cols], x[w].to_numpy())
    r2, _, t = wls(x[target].to_numpy(), x[[*base_cols, add]], x[w].to_numpy())
    return r2 - base, t[-1]


def table(x, target, w, names, base_cols=("fip_full",)) -> pd.DataFrame:
    cols = {}
    for role in ("all", "starter", "reliever"):
        s = x if role == "all" else x[x["role_g"] == role]
        s = s.dropna(subset=[target, w, *base_cols])
        cell = []
        for win in names:
            z = s.assign(diff=(s[f"fip_{win}"] - s["fip_full"]).fillna(0.0))
            cell.append("{:+.4f} ({:+.1f})".format(*gain(z, target, w, list(base_cols), "diff")))
        cols[f"{role} ({len(s)})"] = cell
    return pd.DataFrame(cols, index=names)


def main() -> None:
    fip, names = fip_windows()
    st, _ = stuff_windows()
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        ps = con.sql("select season, mlbam_id, bf, ip, games, gs, k_rate, "
                     "pitching_runs_neutral as pr from marts.player_pitching_seasons").df()
    ps = ps.groupby(["season", "mlbam_id"], as_index=False).agg(
        bf=("bf", "sum"), ip=("ip", "sum"), games=("games", "sum"), gs=("gs", "sum"),
        k_rate=("k_rate", "mean"), pr=("pr", "sum"))
    ps["next_fip"] = ps["pr"] / ps["bf"].where(ps["bf"] > 0) * 100
    role = ps.assign(role_g=np.where(ps["gs"] >= 0.5 * ps["games"], "starter", "reliever"))
    rate = pd.read_parquet(EXP / "frontier_rate.parquet").merge(
        pd.read_parquet(EXP / "frontier_rate_rows.parquet")[["season", "mlbam_id", "y", "vol"]],
        on=["season", "mlbam_id"])
    rate = rate[(rate["vol"] >= 30) & rate["y"].notna()].copy()
    for c in ("y", "ml_runs9"):
        rate[c] = rate[c] - (rate[c] * rate["vol"]).groupby(rate["season"]).transform("sum") \
            / rate["vol"].groupby(rate["season"]).transform("sum")
    rate["err"] = rate["y"] - rate["ml_runs9"]
    w = fip.merge(role[["season", "mlbam_id", "role_g"]], on=["season", "mlbam_id"]) \
        .merge(st[["season", "mlbam_id", "n", "stuff_full", "stuff_hl250"]],
               on=["season", "mlbam_id"], how="left")
    x = w.assign(season=w["season"].map(nxt)) \
        .merge(ps[["season", "mlbam_id", "bf", "k_rate", "next_fip"]].rename(
            columns={"bf": "next_bf"}), on=["season", "mlbam_id"], how="left") \
        .merge(rate[["season", "mlbam_id", "err", "vol"]], on=["season", "mlbam_id"],
               how="left")
    x = x[x["bf"] >= 75]                        # about the 300 pitches the stuff scan required
    pd.set_option("display.width", 200)
    print("R² gained over the full-season FIP grade (t), FIP window minus full\n")
    print("Frontier rate error next season")
    print(table(x, "err", "vol", names).to_string(), "\n")
    nb = x[x["next_bf"] >= 120]
    print("Next season's FIP runs saved per 100 batters")
    print(table(nb, "next_fip", "next_bf", names).to_string(), "\n")
    print("Next season's strikeout rate")
    print(table(nb, "k_rate", "next_bf", names).to_string(), "\n")
    s = x.dropna(subset=["stuff_full"]).assign(
        stuff_d=lambda d: (d["stuff_hl250"] - d["stuff_full"]).fillna(0.0))
    print("Frontier rate error: FIP window beyond full stuff, full FIP and recent stuff (hl250)")
    print(table(s, "err", "vol", names, ("fip_full", "stuff_full", "stuff_d")).to_string())


if __name__ == "__main__":
    main()
