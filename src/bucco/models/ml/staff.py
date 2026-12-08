"""Staff context as pitcher inputs (team pitching compression).

With actual innings, our pitcher rates are calibrated per pitcher but compressed per team: a
pitcher's teammates' projected quality and his organization's error last season both predict
his own error, most for pitchers new to the team (scripts/decompose_pitching_compression.py,
at the git tag `pre-cleanup`). These inputs let the rate model learn that organization
effect. For each pitcher and target season t, from his Opening Day team (od_team_id):

* org_err9 ("org_error"): the team's error last season (t-1; 2019 for 2021), actual minus
  projected runs per 9 summed over the pitchers who threw for it and had a projection, over
  their innings, centered by season;
* staff9 ("staff"): his teammates' projected rate in t, the other pitchers on the team's Opening
  Day 40-man roster weighted by their MLB innings over the three previous seasons, centered by
  season;
* staff_ip9 ("staff_ip"): the same with teammates weighted by their projected innings in t (the
  frontier innings model) instead of past MLB innings: rookies who will pitch count, injured
  veterans less (actual-innings teammates carry the error signal, staff9 only part of it);
* team_move (all): 0 if his main team in t-1 (most innings; 2020 counts here) is his Opening
  Day team, 1 if another MLB team, 2 if he threw no MLB innings in t-1.

Projections are a frozen first stage: the frontier rate model's out-of-sample predictions
(pitchers.load_rate_all) and innings, copied to FIRST_STAGE and FIRST_STAGE_IP once, so refitting the rate model with these
inputs never changes them. Missing for pitchers without an Opening Day team. No look-ahead:
preseason rosters, predictions made before each season and outcomes of earlier seasons only.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR, DUCKDB_PATH

FIRST_STAGE = CACHE_DIR / "derived" / "staff_first_stage.parquet"
FIRST_STAGE_IP = CACHE_DIR / "derived" / "staff_first_stage_ip.parquet"
GROUPS = {"org_error": ["org_err9", "team_move"], "staff": ["staff9", "team_move"],
          "staff_ip": ["staff_ip9", "team_move"]}
SKIPPED = {2020}


def names(groups) -> list[str]:
    """The inputs of `groups` (keys of GROUPS), without duplicates, in order."""
    out: list[str] = []
    for g in groups:
        out += [c for c in GROUPS[g] if c not in out]
    return out


def previous(season: int) -> int:
    """The last full season before `season`."""
    s = season - 1
    while s in SKIPPED:
        s -= 1
    return s


def first_stage() -> pd.DataFrame:
    """season, mlbam_id, ml_runs9: the frozen frontier rate predictions."""
    if not FIRST_STAGE.exists():
        from bucco.models.ml import pitchers

        FIRST_STAGE.parent.mkdir(parents=True, exist_ok=True)
        pitchers.load_rate_all()[["season", "mlbam_id", "ml_runs9"]].to_parquet(FIRST_STAGE)
    return pd.read_parquet(FIRST_STAGE)


def first_stage_ip() -> pd.DataFrame:
    """season, mlbam_id, ml_ip: the frozen frontier innings predictions (rostered pitchers)."""
    if not FIRST_STAGE_IP.exists():
        from bucco.models.ml import pitchers

        FIRST_STAGE_IP.parent.mkdir(parents=True, exist_ok=True)
        (pitchers.load_predictions(path=pitchers.PREDICTIONS_OWN)
         [["season", "mlbam_id", "ml_ip"]].dropna().to_parquet(FIRST_STAGE_IP))
    return pd.read_parquet(FIRST_STAGE_IP)


def org_error(pitched: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """season (the next one), team_id, org_err9. pitched: season, team_id, mlbam_id, ip, runs
    (actual, runs above average); pred: season, mlbam_id, ml_runs9."""
    x = pitched[~pitched["season"].isin(SKIPPED)].merge(pred, on=["season", "mlbam_id"])
    x = x[x["ip"] > 0]
    x["err"] = x["runs"] - x["ip"] * x["ml_runs9"] / 9
    t = x.groupby(["season", "team_id"]).agg(err=("err", "sum"), ip=("ip", "sum")).reset_index()
    t["org_err9"] = t["err"] / t["ip"] * 9
    t["org_err9"] -= t.groupby("season")["org_err9"].transform("mean")
    nxt = {s: s + 1 + (s + 1 in SKIPPED) for s in t["season"].unique()}
    return t.assign(season=t["season"].map(nxt))[["season", "team_id", "org_err9"]]


def staff_rate(od: pd.DataFrame, pred: pd.DataFrame, name: str = "staff9") -> pd.DataFrame:
    """season, mlbam_id, `name`: teammates' weighted projected rate, centered by season.
    od: season, mlbam_id, od_team_id, on_od_40, w (weight)."""
    r = od[od["on_od_40"].astype(bool) & od["od_team_id"].notna()].merge(
        pred, on=["season", "mlbam_id"])
    r = r[r["ml_runs9"].notna()].copy()
    r["wr"] = r["w"] * r["ml_runs9"]
    key = ["season", "od_team_id"]
    sw, swr = r.groupby(key)["w"].transform("sum"), r.groupby(key)["wr"].transform("sum")
    rest = sw - r["w"]
    r[name] = ((swr - r["wr"]) / rest).where(rest > 0)
    r[name] -= r.groupby("season")[name].transform("mean")
    return r[["season", "mlbam_id", name]]


def team_move(od: pd.DataFrame, pitched: pd.DataFrame) -> pd.DataFrame:
    """season, mlbam_id, team_move (0 same team as last season, 1 another MLB team, 2 none)."""
    main = (pitched[pitched["ip"] > 0].sort_values("ip")
            .drop_duplicates(["season", "mlbam_id"], keep="last"))
    main = main.assign(season=main["season"] + 1)[["season", "mlbam_id", "team_id"]]
    x = od[od["od_team_id"].notna()].merge(main, on=["season", "mlbam_id"], how="left")
    x["team_move"] = np.where(x["team_id"].isna(), 2.0,
                              np.where(x["team_id"] == x["od_team_id"], 0.0, 1.0))
    return x[["season", "mlbam_id", "team_move"]]


def _load(path=DUCKDB_PATH) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(od: season, mlbam_id, od_team_id, on_od_40, w (past three seasons' MLB innings) for every
    pitcher-season, od_team_id null if on no Opening Day 40-man; pitched: season, team_id,
    mlbam_id, ip, runs)."""
    with duckdb.connect(str(path), read_only=True) as con:
        od = con.sql("select season, mlbam_id, od_team_id, on_od_40, "
                     "coalesce(tot3_mlb_ip, 0) as w from marts.ml_pitcher_features").df()
        pitched = con.sql("select season, team_id, mlbam_id, playing_time as ip, runs "
                          "from marts.player_team_seasons where part = 'pitching'").df()
    od["od_team_id"] = od["od_team_id"].astype(float)     # nullable with no-team rows
    return od.drop_duplicates(["season", "mlbam_id"]), pitched


def _build(od: pd.DataFrame, pitched: pd.DataFrame, groups) -> pd.DataFrame:
    od = od[od["od_team_id"].notna()]
    pred = first_stage()
    out = od[["season", "mlbam_id"]].merge(team_move(od, pitched), on=["season", "mlbam_id"],
                                           how="left")
    if "org_error" in groups:
        org = od.merge(org_error(pitched, pred), left_on=["season", "od_team_id"],
                       right_on=["season", "team_id"])
        out = out.merge(org[["season", "mlbam_id", "org_err9"]], on=["season", "mlbam_id"],
                        how="left")
    if "staff" in groups:
        out = out.merge(staff_rate(od, pred), on=["season", "mlbam_id"], how="left")
    if "staff_ip" in groups:
        ip = od.drop(columns="w").merge(first_stage_ip().rename(columns={"ml_ip": "w"}),
                                        on=["season", "mlbam_id"])
        out = out.merge(staff_rate(ip, pred, "staff_ip9"), on=["season", "mlbam_id"],
                        how="left")
    return out[["season", "mlbam_id", *names(groups)]]


def features(groups=tuple(GROUPS), path=DUCKDB_PATH) -> pd.DataFrame:
    """season, mlbam_id and `names(groups)` for each pitcher with an Opening Day team."""
    return _build(*_load(path), groups)


def groups_of(cols) -> list[str]:
    """The groups (keys of GROUPS) whose own inputs (not team_move) are among `cols`."""
    return [g for g, c in GROUPS.items() if c[0] in set(cols)]


def placed(season: int, placements: pd.DataFrame, groups, path=DUCKDB_PATH) -> pd.DataFrame:
    """For each placement (mlbam_id, team_id) of a pitcher on a team in `season` (a what-if
    move, bucco.models.ml.signings): team_id, mlbam_id and `names(groups)` as if his Opening Day
    team were that team, on its 40-man."""
    od, pitched = _load(path)
    out = []
    for p in placements[["mlbam_id", "team_id"]].drop_duplicates().itertuples(index=False):
        me = (od["season"] == season) & (od["mlbam_id"] == p.mlbam_id)
        if not me.any():
            continue
        moved = od.copy()
        moved.loc[me, ["od_team_id", "on_od_40"]] = [p.team_id, True]
        f = _build(moved[moved["season"] == season], pitched, groups)
        out.append(f[f["mlbam_id"] == p.mlbam_id].assign(team_id=p.team_id))
    cols = ["mlbam_id", "team_id", *names(groups)]
    return pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)
