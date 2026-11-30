"""Learned hitter plate appearances and offense, on top of Marcel.

Two models, fitted walk-forward and tuned per target season (bucco.models.ml.core):

* PA: next season's MLB plate appearances for every hitter on an Opening Day 40-man roster (0 if
  none), with our pipeline's PA (Marcel's playing time scaled by Opening Day status) as an input.
  Scored and tuned on plain (unweighted) RMSE, one row per rostered hitter.
* offense: next season's park-neutral offense runs per 600 PA for every hitter Marcel projects,
  fitted on hitters with 100+ PA (weighted by PA), with Marcel's rate and Statcast inputs
  (`core.with_statcast`: xwOBA, exit velocity, barrel, whiff and chase rates, sprint speed and
  more, from 2015).

Inputs, from the three seasons before (`history`): MLB and minor-league lines combined as one
season (plate appearances, games, offense runs per 600 PA, strikeout, walk, home-run and stolen-
base rates, ISO and BABIP, each against that season's MLB average), the share of PA in the minors
and the average minor-league level, injured-list days, stints and 60-day stints; plus age, the
season, Marcel's offense, defense and WAR per 600 PA, Opening Day status this season and last,
and roster context (`roster_context`: where he stands among his team's hitters and at his main
position last season). Unknown values (injured list before 2009, minor leagues before 2006) are left missing.

The PA model under-projects hitters new to the majors (under NEW_MLB_PA MLB PA last season) with
above-average projected bats: the trees cannot isolate so few of them (about 4% of rows). Their
predictions get a walk-forward linear correction (`correct_new_bats`): PA per run of projected
offense above average, fitted on earlier seasons' out-of-sample errors. On 2014-2026 it removed
that group's bias (-23 PA to 0) and lowered PA RMSE from 144.34 to 144.15 (8 of 12 seasons).

The models' PA are used as given and their offense replaces Marcel's (`apply`; no lineup
optimizer), in `marcel_ml_hitter_pa`. `fit_and_save` (`bucco fit-ml --targets hitters`) saves
every season's predictions from FIRST_PREDICTED to the upcoming one to PREDICTIONS. See
docs/R&D/ml_playing_time.md and docs/R&D/statcast_rates.md.
"""

from __future__ import annotations

import logging

import duckdb
import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR, DUCKDB_PATH
from bucco.models.ml.core import (
    FIRST_MILB_SEASON,
    HOME_PARK,
    LEVEL,
    OPENING_DAY,
    SHORTENED,
    lagged,
    opening_day,
    score,
    statcast_features,
    walk_forward,
    with_home_park,
    with_il,
    with_statcast,
)

log = logging.getLogger(__name__)

PREDICTIONS = CACHE_DIR / "derived" / "ml_hitters.parquet"
# PA on the Opening Day 40-man plus each organization's minor-league depth (roster "mlb_org"; the
# offense predictions are the same, kept from PREDICTIONS)
PREDICTIONS_ORG = CACHE_DIR / "derived" / "ml_hitters_org.parquet"
FIRST_PREDICTED = 2012          # the first season with two earlier roster seasons to tune on
FIRST_TRAIN = 2009              # the first Opening Day roster season (PA model)
FIRST_RATE_TRAIN = 2004         # offense model
MIN_RATE_PA = 100.0
NEW_MLB_PA = 150.0              # "new to the majors": fewer MLB PA than this last season
COUNTS = ["pa", "ab", "h", "doubles", "triples", "hr", "bb", "so", "sb", "sf"]
RATES = ["k", "bbr", "hrr", "sbr", "iso", "babip"]
LAGS = ["pa", "games", "milb_share", "milb_level", "off600", *RATES, "il_days", "il_stints",
        "on_60_day"]
VOLUMES = ("pa", "games")
CONTEXT = ["ctx_rank_team", "ctx_team_n", "ctx_pipe_share", "ctx_team_pipe", "ctx_rank_pos",
           "ctx_n_pos", "ctx_pos_pipe", "ctx_gap_pos", "ctx_is_c", "ctx_no_pos"]
PA_FEATURES = ["age", "season", "marcel_off600", "marcel_def600", "marcel_war600", "pipe",
               *OPENING_DAY, *CONTEXT] + [f"y{k}_{c}" for k in (1, 2, 3) for c in LAGS]
# Inputs that carry projected or past quality, for testing playing time without them
# (docs/R&D/playing_time_quality.md): our own projection and roster ranks built on it, and past
# performance rates.
PROJECTED_QUALITY = ["marcel_off600", "marcel_def600", "marcel_war600", "ctx_rank_team",
                     "ctx_rank_pos", "ctx_gap_pos"]
PAST_PERFORMANCE = [f"y{k}_{c}" for k in (1, 2, 3) for c in ["off600", *RATES]]
RATE_FEATURES = ["age", "season", "marcel_off600", *statcast_features("batter")] \
    + [f"y{k}_{c}" for k in (1, 2, 3) for c in LAGS]


def _rates(x: pd.DataFrame) -> pd.DataFrame:
    pa = x["pa"].replace(0, np.nan)
    return pd.DataFrame({
        "k": x["so"] / pa, "bbr": x["bb"] / pa, "hrr": x["hr"] / pa, "sbr": x["sb"] / pa,
        "iso": (x["doubles"] + 2 * x["triples"] + 3 * x["hr"]) / x["ab"].replace(0, np.nan),
        "babip": (x["h"] - x["hr"]) / (x["ab"] - x["so"] - x["hr"] + x["sf"]).replace(0, np.nan),
    }, index=x.index)


def history(path=DUCKDB_PATH) -> pd.DataFrame:
    """One row per hitter and season: MLB and minor-league lines combined (see module notes)."""
    with duckdb.connect(str(path), read_only=True) as con:
        lg = con.sql("select season, team_games from marts.league_seasons").df()
        mlb = con.sql(f"select season, mlbam_id, games, off_runs_neutral as runs, "
                      f"{', '.join(COUNTS)} from marts.player_batting_seasons "
                      "where not is_pitcher").df()
        minor = con.sql("select s.season, s.mlbam_id, s.level, "
                        + ", ".join(f"s.{c}" for c in COUNTS)
                        + ", m.off_runs as runs from staging.stg_mlb__minor_batting s "
                        "join marts.minor_batting_seasons m using (season, mlbam_id, level)").df()
        il = con.sql("select season, mlbam_id, il_days, il_stints, on_60_day "
                     "from marts.player_il_seasons").df()
    scale = mlb["season"].map(dict(zip(lg["season"], 162.0 / lg["team_games"].clip(lower=1),
                                       strict=True)))
    for c in [*COUNTS, "games", "runs"]:
        mlb[c] = mlb[c] * scale
    minor["lvl"] = minor["level"].map(LEVEL) * minor["pa"]
    minor = minor.groupby(["season", "mlbam_id"])[[*COUNTS, "runs", "lvl"]].sum().reset_index()
    minor["milb_level"] = minor["lvl"] / minor["pa"].replace(0, np.nan)
    h = mlb.merge(minor.drop(columns="lvl"), on=["season", "mlbam_id"], how="outer",
                  suffixes=("", "_m"))
    h[[*COUNTS, "runs", "games"]] = h[[*COUNTS, "runs", "games"]].fillna(0)
    for c in [*COUNTS, "runs"]:
        h[c] = h[c] + h[f"{c}_m"].fillna(0)
    h["milb_share"] = h["pa_m"].fillna(0) / h["pa"].replace(0, np.nan)
    h.loc[h["season"] < FIRST_MILB_SEASON, ["milb_share", "milb_level"]] = np.nan
    h["off600"] = h["runs"] / h["pa"].replace(0, np.nan) * 600
    h[RATES] = _rates(h)
    league = _rates(mlb).assign(season=mlb["season"], w=mlb["pa"])
    for c in RATES:                     # against that season's MLB average (PA-weighted)
        ok = league.dropna(subset=[c])
        avg = (ok[c] * ok["w"]).groupby(ok["season"]).sum() / ok["w"].groupby(ok["season"]).sum()
        h[c] = h[c] - h["season"].map(avg)
    return with_il(h, il)[["season", "mlbam_id", *LAGS]]


def _gap_to_best_other(s: pd.Series) -> pd.Series:
    """Each value minus the best other value in its group (NaN alone)."""
    v = s.to_numpy()
    if len(v) < 2:
        return pd.Series(np.nan, s.index)
    top, second = np.sort(v)[::-1][:2]
    return pd.Series(v - np.where(v == top, second, top), s.index)


def roster_context(rows: pd.DataFrame, positions: pd.DataFrame) -> pd.DataFrame:
    """Where each rostered hitter stands on his team (rows: season, team_id, mlbam_id, pipe,
    marcel_war600; positions: season, mlbam_id, position, games, last season's games as in
    marts.player_position_games): his rank by Marcel's WAR per 600 among the team's hitters and
    among those whose main position last season was his, how many share it, the gap to the best
    of them, and his share of the team's and the position's pipeline PA."""
    main = positions.sort_values("games", ascending=False) \
        .drop_duplicates(["season", "mlbam_id"])[["season", "mlbam_id", "position"]]
    rows = rows.merge(main, on=["season", "mlbam_id"], how="left")
    known = rows["position"].notna()
    q = rows["marcel_war600"].fillna(-5.0)
    team = [rows["season"], rows["team_id"]]
    at = [rows["season"], rows["team_id"], rows["position"].fillna("none")]
    rows["ctx_rank_team"] = q.groupby(team).rank(ascending=False)
    rows["ctx_team_n"] = q.groupby(team).transform("count")
    rows["ctx_team_pipe"] = rows["pipe"].groupby(team).transform("sum")
    rows["ctx_pipe_share"] = rows["pipe"] / rows["ctx_team_pipe"]
    rows["ctx_rank_pos"] = q.groupby(at).rank(ascending=False).where(known)
    rows["ctx_n_pos"] = q.groupby(at).transform("count").where(known)
    rows["ctx_pos_pipe"] = rows["pipe"].groupby(at).transform("sum").where(known)
    rows["ctx_gap_pos"] = q.groupby(at, group_keys=False).apply(_gap_to_best_other).where(known)
    rows["ctx_is_c"] = (rows["position"] == "C").astype(float)
    rows["ctx_no_pos"] = (~known).astype(float)
    return rows.drop(columns="position")


def frames(batters: pd.DataFrame, roster: pd.DataFrame,
           path=DUCKDB_PATH) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(offense rows: every Marcel hitter projection, target y = actual offense runs per 600 PA,
    weight vol = actual PA; PA rows: those on an Opening Day roster, target y = actual PA, 0 if
    none, weight vol = 1), with inputs; targets unknown for the upcoming season."""
    from bucco.models.player_inputs import on_rosters

    with duckdb.connect(str(path), read_only=True) as con:
        status = con.sql("select season, mlbam_id, il_group "
                         "from marts.player_preseason_status").df()
        actual = con.sql("select season, mlbam_id, pa as act_pa, off_runs_neutral as act_runs "
                         "from marts.player_batting_seasons where not is_pitcher").df()
        positions = con.sql("select season, mlbam_id, position, games "
                            "from marts.player_position_games").df()
    b = batters[["season", "mlbam_id", "age", "pa", "off_runs", "def_runs", "war"]].copy()
    pa = b["pa"].where(b["pa"] > 0)
    b["marcel_off600"] = b["off_runs"] / pa * 600
    b["marcel_def600"] = b["def_runs"] / pa * 600
    b["marcel_war600"] = b["war"] / pa * 600
    b = lagged(b.drop(columns=["pa", "off_runs", "def_runs", "war"]), history(path), LAGS,
               VOLUMES)
    rate = with_statcast(b, "batter", path).merge(actual, on=["season", "mlbam_id"], how="left")
    rate["y"] = rate["act_runs"] / rate["act_pa"].where(rate["act_pa"] > 0) * 600
    rate["vol"] = rate["act_pa"]
    on = on_rosters(batters[["season", "mlbam_id", "pa"]], roster, "batter")
    rows = on[["season", "mlbam_id", "team_id", "pa"]].rename(columns={"pa": "pipe"}) \
        .drop_duplicates(["season", "mlbam_id"]).merge(b, on=["season", "mlbam_id"])
    rows = roster_context(rows, positions)
    rows = opening_day(rows, status).merge(actual[["season", "mlbam_id", "act_pa"]],
                                           on=["season", "mlbam_id"], how="left")
    prev = (actual.groupby(["season", "mlbam_id"], as_index=False)["act_pa"].sum()
            .assign(season=lambda d: d["season"] + 1).rename(columns={"act_pa": "mlb_prev"}))
    rows = rows.merge(prev, on=["season", "mlbam_id"], how="left").fillna({"mlb_prev": 0.0})
    last = int(actual["season"].max())
    rows["y"] = rows["act_pa"].fillna(0.0).where(rows["season"] <= last)
    rows["vol"] = 1.0
    return rate.drop(columns=["act_pa", "act_runs"]), rows.drop(columns="act_pa")


def _new_bat(rows: pd.DataFrame) -> np.ndarray:
    """Projected offense runs per 600 above average for hitters new to the majors, else 0."""
    new = (rows["mlb_prev"].fillna(0.0) < NEW_MLB_PA).to_numpy(dtype=float)
    return new * rows["marcel_off600"].fillna(0.0).clip(lower=0.0).to_numpy()


def correct_new_bats(pred: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Walk-forward correction of predicted PA (season, mlbam_id, pred) for hitters new to the
    majors with above-average projected bats: for each season, PA per run above average fitted
    by least squares on earlier completed seasons' errors (y - pred), from the second season with
    predictions on; earlier seasons unchanged. rows: PA rows with y, mlb_prev, marcel_off600."""
    x = rows[["season", "mlbam_id", "y", "mlb_prev", "marcel_off600"]].merge(
        pred, on=["season", "mlbam_id"])
    x["z"] = _new_bat(x)
    out = pred.set_index(["season", "mlbam_id"])["pred"].copy()
    done = x[x["y"].notna() & ~x["season"].isin(SHORTENED)]
    for t in sorted(x["season"].unique()):
        fit_on = done[done["season"] < t]
        if fit_on["season"].nunique() < 2 or not (fit_on["z"] > 0).any():
            continue
        z = fit_on["z"].to_numpy()
        slope = float(z @ (fit_on["y"] - fit_on["pred"]).to_numpy() / (z @ z))
        now = x[x["season"] == t]
        out.loc[list(zip(now["season"], now["mlbam_id"], strict=True))] = \
            (now["pred"] + slope * now["z"]).to_numpy()
        log.info("%d: %.2f PA per run of offense above average (new to MLB)", t, slope)
    return out.clip(lower=0.0).reset_index()


def fit_and_save(path=DUCKDB_PATH, out=PREDICTIONS, roster_source: str = "mlb",
                 offense: bool = True, pa: bool = True,
                 home_park: bool = False, pa_drop: tuple[str, ...] = (),
                 new_bats: bool = True) -> pd.DataFrame:
    """Fit both models walk-forward for every season from FIRST_PREDICTED to the upcoming one and
    save season, mlbam_id, ml_pa (rostered hitters) and ml_off600 to `out` (None: don't save).
    Holdout scores (each against our pipeline's PA or Marcel's rate) are in .attrs["scores"].
    `roster_source`: whose rosters the PA model learns on ("mlb": Opening Day 40-man; "mlb_org":
    plus each organization's minor-league depth). `offense`: False keeps the saved offense
    predictions (PREDICTIONS), which do not depend on the roster; `pa`: False keeps the saved PA
    predictions. `home_park`: the offense model also gets his preseason team's home-park factors
    (core.with_home_park). `pa_drop`: inputs left out of the PA model (e.g. PROJECTED_QUALITY);
    `new_bats`: False skips the correction for strong bats new to the majors, which also uses
    projected quality."""
    from bucco.models.player_inputs import (
        marcel_projections,
        marcel_rosters,
        staff_projection_settings,
    )

    batters, _ = marcel_projections(*staff_projection_settings(), path=path)
    rate, rows = frames(batters, marcel_rosters(roster_source, path), path)
    upcoming = int(batters["season"].max())
    targets = [t for t in range(FIRST_PREDICTED, upcoming + 1) if t != 2020]
    rate_train = rate[(rate["season"] >= FIRST_RATE_TRAIN) & (rate["vol"] >= MIN_RATE_PA)]
    feats = RATE_FEATURES
    if home_park:
        rate = with_home_park(rate, "batter", path)
        rate_train = rate[(rate["season"] >= FIRST_RATE_TRAIN) & (rate["vol"] >= MIN_RATE_PA)]
        feats = RATE_FEATURES + HOME_PARK
    if offense:
        log.info("Fitting hitter offense")
        off = walk_forward(rate_train, rate, feats, targets, centered=True)
    else:
        off = load_predictions()[["season", "mlbam_id", "ml_off600"]].dropna() \
            .rename(columns={"ml_off600": "pred"})
    if pa:
        train = rows[(rows["season"] >= FIRST_TRAIN) & rows["y"].notna()]
        log.info("Fitting hitter PA")
        feats = [f for f in PA_FEATURES if f not in set(pa_drop)]
        pred = walk_forward(train, rows, feats, targets, centered=False)
        pred["pred"] = pred["pred"].clip(lower=0.0)
        if new_bats:
            pred = correct_new_bats(pred, rows)
    else:
        pred = load_predictions()[["season", "mlbam_id", "ml_pa"]].dropna() \
            .rename(columns={"ml_pa": "pred"})
    scores = {"offense": score(off, rate[rate["vol"] >= MIN_RATE_PA], centered=True,
                               baseline="marcel_off600"),
              "PA": score(pred, rows, centered=False, baseline="pipe")}
    preds = off.rename(columns={"pred": "ml_off600"}).merge(
        pred.rename(columns={"pred": "ml_pa"}), on=["season", "mlbam_id"], how="outer")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        preds.to_parquet(out)
    preds.attrs["scores"] = scores
    return preds


def load_predictions(path=PREDICTIONS) -> pd.DataFrame:
    if not path.exists():
        raise RuntimeError(f"{path} not found. Run `bucco fit-ml --targets hitters` first.")
    return pd.read_parquet(path)


def apply(batters: pd.DataFrame, preds: pd.DataFrame,
          runs_per_win: pd.Series | None = None, path=DUCKDB_PATH) -> pd.DataFrame:
    """Marcel hitter projections with the learned PA (ml_pa) and offense (ml_off600) where there
    are any. Offense, defense, fielding, baserunning and WAR scale with the PA; then the offense
    rate becomes the learned one and WAR moves by the change at the runs per win of the season
    before (`runs_per_win`, by target season; default from marts.league_seasons)."""
    cols = [c for c in ("ml_pa", "ml_off600") if c in preds]
    b = batters.merge(preds[["season", "mlbam_id", *cols]]
                      .drop_duplicates(["season", "mlbam_id"]),
                      on=["season", "mlbam_id"], how="left")
    new = b["ml_pa"].fillna(b["pa"]) if "ml_pa" in b else b["pa"]
    f = (new / b["pa"].where(b["pa"] > 0)).fillna(0.0)
    for c in ("off_runs", "def_runs", "fld_runs", "bsr", "war"):
        if c in b:
            b[c] = b[c] * f
    b["pa"] = new
    if "ml_off600" in b and b["ml_off600"].notna().any():
        if runs_per_win is None:
            with duckdb.connect(str(path), read_only=True) as con:
                lg = con.sql("select season + 1 as season, runs_per_win "
                             "from marts.league_seasons").df()
            runs_per_win = lg.set_index("season")["runs_per_win"]
        rpw = b["season"].map(runs_per_win)
        off = (b["ml_off600"] / 600.0 * b["pa"]).where(b["ml_off600"].notna(), b["off_runs"])
        b["war"] = b["war"] + (off - b["off_runs"]) / rpw
        b["off_runs"] = off
    return b.drop(columns=cols)
