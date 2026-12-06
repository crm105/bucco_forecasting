"""Learned hitter offense and plate appearances, from history alone (no Marcel inputs).

Two models, fitted walk-forward and tuned per target season (bucco.models.ml.core), on the dbt
feature tables (bucco.models.ml.features: marts.ml_batter_features and Statcast):

* offense: next season's park-neutral offense runs per 600 PA, for every hitter with an MLB or
  minor-league line in the four seasons before or on an Opening Day 40-man roster; fitted on
  every hitter with MLB PA that season (weighted by PA), from FIRST_RATE_TRAIN, without
  HistGradientBoosting's early stopping. Until 2026-12-05 it was fitted on MIN_RATE_PA+ PA only,
  a cut on the outcome: hitters who start badly lose their jobs and fall under it, so fringe
  hitters were over-projected (docs/R&D/calibration.md). MIN_RATE_PA remains a score window.
* PA: next season's MLB plate appearances for every position player on an Opening Day 40-man
  roster (0 if none), from FIRST_TRAIN; plain RMSE, one row per hitter. Its inputs add the
  offense model's out-of-sample prediction for that season (ml_off600, so the offense model is
  fitted for every PA season first), Opening Day status this season and last, and roster
  context (`roster_context`: where he stands among his team's hitters and at his main position
  last season by that prediction plus his positional adjustment, and his share of the team's
  recent MLB PA).

History inputs (features.history): four seasons of MLB and minor-league lines combined (PA,
games, MLB PA, offense runs per 600 PA, strikeout, walk, home-run and stolen-base rates, ISO
and BABIP against the league, positional and baserunning runs per 600 MLB PA, the share in the
minors and their level, injured-list days, stints and 60-day stints), totals and plain averages
over 2 to 4 seasons, last season's second half, and Statcast (three seasons, their average and
the latest change; from 2016). The offense model takes 25 pitch-level skills as single half-life
estimates (bucco.models.ml.hitter_skills) in place of the per-season Statcast inputs of the 15
measures they cover; the PA model keeps those. Unknown values (injured list before 2009, minor
leagues before 2006, Statcast before 2016) are left missing; the trees handle them.

`marcel=True` adds Marcel's offense, defense and WAR per 600 and our pipeline's PA as inputs
(marcel_off600, marcel_def600, marcel_war600, pipe), for comparison only.

The PA model under-projects hitters new to the majors (under NEW_MLB_PA MLB PA last season) with
above-average projected bats; their predictions get a walk-forward linear correction
(`correct_new_bats`), PA per run of projected offense above average.

`fit_and_save` (`bucco fit-ml --targets hitters`) saves every season's predictions from
FIRST_PREDICTED to the upcoming one to PREDICTIONS_OWN. `apply` swaps learned PA and offense
into Marcel's hitter projections for the marcel_ml_* models, which read PREDICTIONS (the
Marcel-input fit they were built on). See docs/R&D/ml_without_marcel.md.
"""

from __future__ import annotations

import logging

import duckdb
import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR, DUCKDB_PATH
from bucco.models.ml import features as fx
from bucco.models.ml import hitter_skills
from bucco.models.ml.core import (
    OPENING_DAY,
    SHORTENED,
    load_upcoming,
    opening_day,
    save_upcoming,
    score,
    walk_forward,
)

log = logging.getLogger(__name__)

PREDICTIONS = CACHE_DIR / "derived" / "ml_hitters.parquet"          # Marcel-input fit (marcel_ml_*)
PREDICTIONS_OWN = CACHE_DIR / "derived" / "ml_hitters_own.parquet"
FIRST_PREDICTED = 2012          # the first season with two earlier roster seasons to tune on
FIRST_TRAIN = 2009              # the first Opening Day roster season (PA model)
FIRST_RATE_TRAIN = 2004         # offense model
MIN_RATE_PA = 100.0             # the old training cut, still reported as a score window
NEW_MLB_PA = 150.0              # "new to the majors": fewer MLB PA than this last season
CONTEXT = ["ctx_q", "ctx_rank_team", "ctx_team_n", "ctx_role_share", "ctx_team_role",
           "ctx_rank_pos", "ctx_n_pos", "ctx_pos_role", "ctx_gap_pos", "ctx_is_c", "ctx_no_pos"]
MARCEL = ["marcel_off600", "marcel_def600", "marcel_war600", "pipe"]
RATE_FEATURES = ["age", "season", *fx.history("batter")]
PA_FEATURES = [*RATE_FEATURES, "ml_off600", *OPENING_DAY, *CONTEXT]
# offense: the half-life skills in place of the per-season Statcast inputs they cover
OFFENSE_FEATURES = [*[c for c in RATE_FEATURES if c not in hitter_skills.replaced(RATE_FEATURES)],
                    *hitter_skills.FEATURES]


def features(model: str, marcel: bool = False) -> list[str]:
    """Inputs of "offense" or "PA", with Marcel's (MARCEL; offense: its rate only) if `marcel`."""
    base = OFFENSE_FEATURES if model == "offense" else PA_FEATURES
    extra = (["marcel_off600"] if model == "offense" else MARCEL) if marcel else []
    return base + extra


def marcel_inputs(path=DUCKDB_PATH) -> pd.DataFrame:
    """season, mlbam_id and MARCEL: Marcel's rates per 600 PA and his PA (our pipeline's: scaled
    by Opening Day status), as in marcel_staff_optimized with our Statcast fielding."""
    from bucco.models.player_inputs import marcel_projections, staff_projection_settings

    b, _ = marcel_projections(*staff_projection_settings(), path=path)
    pa = b["pa"].where(b["pa"] > 0)
    return pd.DataFrame({"season": b["season"], "mlbam_id": b["mlbam_id"],
                         "marcel_off600": b["off_runs"] / pa * 600,
                         "marcel_def600": b["def_runs"] / pa * 600,
                         "marcel_war600": b["war"] / pa * 600,
                         "pipe": b["pa"]}).drop_duplicates(["season", "mlbam_id"])


def frames(path=DUCKDB_PATH, marcel: pd.DataFrame | None = None
           ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(offense rows: everyone in marts.ml_batter_features, target y = MLB offense runs per 600
    PA, weight vol = MLB PA; PA rows: position players on an Opening Day 40-man roster from
    FIRST_TRAIN, target y = MLB PA (0 if none), vol = 1, with Opening Day status and mlb_prev,
    last season's MLB PA). Targets are unknown for the upcoming season. `marcel`
    (`marcel_inputs`): merged in where Marcel has a projection."""
    with duckdb.connect(str(path), read_only=True) as con:
        status = con.sql("select season, mlbam_id, il_group "
                         "from marts.player_preseason_status").df()
    f = fx.load("batter", path)
    if marcel is not None:
        f = f.merge(marcel, on=["season", "mlbam_id"], how="left")
    rate = f.merge(hitter_skills.features(), on=["season", "mlbam_id"], how="left")
    rate["y"] = rate["target_off_runs"] / rate["target_pa"].where(rate["target_pa"] > 0) * 600
    rate["vol"] = rate["target_pa"].fillna(0.0)
    rows = f[f["on_od_40"] & (f["season"] >= FIRST_TRAIN)].rename(columns={"od_team_id": "team_id"})
    rows = opening_day(rows, status)
    rows["mlb_prev"] = rows["y1_mlb_pa"]
    rows["y"] = rows["target_pa"]
    rows["vol"] = 1.0
    return rate, rows.reset_index(drop=True)


def _gap_to_best_other(s: pd.Series) -> pd.Series:
    """Each value minus the best other value in its group (NaN alone)."""
    v = s.to_numpy()
    if len(v) < 2:
        return pd.Series(np.nan, s.index)
    top, second = np.sort(v)[::-1][:2]
    return pd.Series(v - np.where(v == top, second, top), s.index)


def roster_context(rows: pd.DataFrame, positions: pd.DataFrame) -> pd.DataFrame:
    """Where each rostered hitter stands on his team (rows: season, team_id, mlbam_id, ml_off600,
    y1-y3 pos600 and mlb_pa; positions: marts.player_position_games, last season's games by
    position). His quality ctx_q is the learned offense per 600 plus his positional adjustment
    (PA-weighted over the last three MLB seasons; 0 without one); his role is his average MLB PA
    over the last two seasons. Returns rows with CONTEXT: his rank by quality among the team's
    hitters and among those whose main position last season was his, how many share it, the gap
    to the best of them, and his share of the team's and the position's role."""
    # main position: most games, then most starts, then by name (ties must not depend on the
    # order rows come out of the database)
    keys = [c for c in ("games", "games_started") if c in positions]
    main = positions.sort_values([*keys, "position"], ascending=[False] * len(keys) + [True],
                                 kind="stable") \
        .drop_duplicates(["season", "mlbam_id"])[["season", "mlbam_id", "position"]]
    rows = rows.merge(main, on=["season", "mlbam_id"], how="left")
    known = rows["position"].notna()
    w = sum(rows[f"y{k}_mlb_pa"].where(rows[f"y{k}_pos600"].notna(), 0.0) for k in (1, 2, 3))
    pos = sum(rows[f"y{k}_pos600"].fillna(0.0) * rows[f"y{k}_mlb_pa"] for k in (1, 2, 3))
    rows["ctx_q"] = rows["ml_off600"] + (pos / w.where(w > 0)).fillna(0.0)
    q = rows["ctx_q"].fillna(-50.0)
    role = (rows["y1_mlb_pa"] + rows["y2_mlb_pa"]) / 2.0
    team = [rows["season"], rows["team_id"]]
    at = [rows["season"], rows["team_id"], rows["position"].fillna("none")]
    rows["ctx_rank_team"] = q.groupby(team).rank(ascending=False)
    rows["ctx_team_n"] = q.groupby(team).transform("count")
    rows["ctx_team_role"] = role.groupby(team).transform("sum")
    rows["ctx_role_share"] = role / rows["ctx_team_role"].where(rows["ctx_team_role"] > 0)
    rows["ctx_rank_pos"] = q.groupby(at).rank(ascending=False).where(known)
    rows["ctx_n_pos"] = q.groupby(at).transform("count").where(known)
    rows["ctx_pos_role"] = role.groupby(at).transform("sum").where(known)
    rows["ctx_gap_pos"] = q.groupby(at, group_keys=False).apply(_gap_to_best_other).where(known)
    rows["ctx_is_c"] = (rows["position"] == "C").astype(float)
    rows["ctx_no_pos"] = (~known).astype(float)
    return rows.drop(columns="position")


def _new_bat(rows: pd.DataFrame) -> np.ndarray:
    """Projected offense runs per 600 above average for hitters new to the majors, else 0."""
    new = (rows["mlb_prev"].fillna(0.0) < NEW_MLB_PA).to_numpy(dtype=float)
    return new * rows["ml_off600"].fillna(0.0).clip(lower=0.0).to_numpy()


def correct_new_bats(pred: pd.DataFrame, rows: pd.DataFrame,
                     slopes: dict[int, float] | None = None) -> pd.DataFrame:
    """Walk-forward correction of predicted PA (season, mlbam_id, pred) for hitters new to the
    majors with above-average projected bats: for each season, PA per run above average fitted
    by least squares on earlier completed seasons' errors (y - pred), from the second season with
    predictions on; earlier seasons unchanged. rows: PA rows with y, mlb_prev, ml_off600.
    `slopes`: filled with each corrected season's PA per run."""
    x = rows[["season", "mlbam_id", "y", "mlb_prev", "ml_off600"]].merge(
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
        if slopes is not None:
            slopes[int(t)] = slope
        now = x[x["season"] == t]
        out.loc[list(zip(now["season"], now["mlbam_id"], strict=True))] = \
            (now["pred"] + slope * now["z"]).to_numpy()
        log.info("%d: %.2f PA per run of offense above average (new to MLB)", t, slope)
    return out.clip(lower=0.0).reset_index()


def pa_rows(rows: pd.DataFrame, off: pd.DataFrame, path=DUCKDB_PATH) -> pd.DataFrame:
    """PA rows with the offense model's predictions (off: season, mlbam_id, pred) as ml_off600
    and roster context."""
    with duckdb.connect(str(path), read_only=True) as con:
        positions = con.sql("select season, mlbam_id, position, games, games_started "
                            "from marts.player_position_games").df()
    rows = rows.merge(off.rename(columns={"pred": "ml_off600"}), on=["season", "mlbam_id"],
                      how="left")
    return roster_context(rows, positions)


def fit_and_save(path=DUCKDB_PATH, out=PREDICTIONS_OWN, marcel: bool = False,
                 reuse: pd.DataFrame | None = None) -> pd.DataFrame:
    """Fit both models walk-forward (offense for every season from FIRST_TRAIN, PA from
    FIRST_PREDICTED, to the upcoming one) and save season, mlbam_id, ml_off600 and ml_pa
    (rostered hitters) to `out` (None: don't save). `marcel`: with Marcel's inputs (MARCEL).
    .attrs: "scores" (holdout RMSE, the PA model against our pipeline's PA where `marcel`),
    "rows" and "rate" (the model rows) and "models" (offense, PA: target season -> fitted
    model). `reuse`: offense walk-forward predictions (season, mlbam_id, pred) made with these
    exact settings, kept for their seasons instead of refitted (not the upcoming one)."""
    rate, rows = frames(path, marcel_inputs(path) if marcel else None)
    upcoming = int(rate["season"].max())
    rate_targets = [t for t in range(FIRST_TRAIN, upcoming + 1) if t not in SHORTENED]
    targets = [t for t in rate_targets if t >= FIRST_PREDICTED]
    rate_train = rate[(rate["season"] >= FIRST_RATE_TRAIN) & (rate["vol"] > 0)
                      & rate["y"].notna()]
    log.info("Fitting hitter offense")
    models = {"offense": {}, "PA": {}}
    kept = reuse[reuse["season"].isin(rate_targets) & (reuse["season"] < upcoming)] \
        if reuse is not None else reuse
    fit_targets = [t for t in rate_targets if kept is None or t not in set(kept["season"])]
    off = walk_forward(rate_train, rate, features("offense", marcel), fit_targets,
                       centered=True, models=models["offense"], early_stopping=False)
    if kept is not None:
        off = pd.concat([kept[["season", "mlbam_id", "pred"]], off], ignore_index=True)
    rows = pa_rows(rows, off, path)
    train = rows[rows["y"].notna()]
    log.info("Fitting hitter PA")
    pred = walk_forward(train, rows, features("PA", marcel), targets, centered=False,
                        models=models["PA"])
    pred["pred"] = pred["pred"].clip(lower=0.0)
    slopes: dict[int, float] = {}
    pred = correct_new_bats(pred, rows, slopes)
    scored = rate[(rate["vol"] >= MIN_RATE_PA) & (rate["season"] >= FIRST_PREDICTED)]
    scores = {"offense": score(off, scored, centered=True,
                               baseline="marcel_off600" if marcel else None),
              "PA": score(pred, rows, centered=False, baseline="pipe" if marcel else None)}
    preds = off[off["season"] >= FIRST_PREDICTED].rename(columns={"pred": "ml_off600"}).merge(
        pred.rename(columns={"pred": "ml_pa"}), on=["season", "mlbam_id"], how="outer")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        preds.to_parquet(out)
        off.rename(columns={"pred": "ml_off600"}).to_parquet(out.with_name(
            out.stem + "_offense_all.parquet"))
        if out == PREDICTIONS_OWN:      # for players placed on a team (bucco.models.ml.signings)
            from bucco.models.ml import signings
            signings.save_model("batter", upcoming, models["PA"][upcoming],
                                slopes.get(upcoming, 0.0))
            if upcoming in models["offense"]:
                save_upcoming("batter_offense", upcoming, models["offense"][upcoming])
    preds.attrs.update(scores=scores, rows=rows, rate=rate, models=models)
    return preds


def refresh_upcoming(path=DUCKDB_PATH, out=PREDICTIONS_OWN) -> pd.DataFrame:
    """Redo the upcoming season's predictions on the current rosters and inputs with the
    production fit's saved models: offense (`save_upcoming`; fitted for the upcoming season
    alone if none is saved, the same model as the full fit's) and PA with its new-to-the-majors
    correction (signings). Replaces only the upcoming season's rows of `out` and its
    offense_all file; returns them."""
    from bucco.models.ml import signings

    rate, rows = frames(path)
    upcoming = int(rate["season"].max())
    model = load_upcoming("batter_offense", upcoming)
    if model is None:
        log.info("No saved %d hitter offense model: fitting that season alone", upcoming)
        train = rate[(rate["season"] >= FIRST_RATE_TRAIN) & (rate["vol"] > 0)
                     & rate["y"].notna()]
        models: dict = {}
        walk_forward(train, rate, features("offense"), [upcoming], centered=True,
                     models=models, early_stopping=False)
        model = models[upcoming]
        save_upcoming("batter_offense", upcoming, model)
    saved = signings.load_model("batter")
    if saved["season"] != upcoming:
        raise RuntimeError(f"the saved PA model is for {saved['season']}, not {upcoming}; "
                           "run `bucco fit-ml --targets hitters`")
    now = rate[rate["season"] == upcoming]
    off = now[["season", "mlbam_id"]].assign(pred=model.predict(now))
    rows = pa_rows(rows[rows["season"] == upcoming], off, path)
    pa = saved["model"].predict(rows).clip(min=0.0)
    pa = np.clip(pa + saved["new_bat_slope"] * _new_bat(rows), 0.0, None)
    preds = off.rename(columns={"pred": "ml_off600"}).merge(
        rows[["season", "mlbam_id"]].assign(ml_pa=pa), on=["season", "mlbam_id"], how="outer")
    if out is not None:
        keep = pd.read_parquet(out)
        pd.concat([keep[keep["season"] != upcoming], preds], ignore_index=True).to_parquet(out)
        all_path = out.with_name(out.stem + "_offense_all.parquet")
        keep = pd.read_parquet(all_path)
        pd.concat([keep[keep["season"] != upcoming], off.rename(columns={"pred": "ml_off600"})],
                  ignore_index=True).to_parquet(all_path)
    return preds


def load_predictions(path=PREDICTIONS) -> pd.DataFrame:
    if not path.exists():
        raise RuntimeError(f"{path} not found. Run `bucco fit-ml --targets hitters` first.")
    return pd.read_parquet(path)


def load_offense_all(path=PREDICTIONS_OWN) -> pd.DataFrame:
    """The offense model's predictions for every season from FIRST_TRAIN (season, mlbam_id,
    ml_off600), saved by `fit_and_save` for the models that use them as inputs."""
    p = path.with_name(path.stem + "_offense_all.parquet")
    if not p.exists():
        raise RuntimeError(f"{p} not found. Run `bucco fit-ml --targets hitters` first.")
    return pd.read_parquet(p)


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
