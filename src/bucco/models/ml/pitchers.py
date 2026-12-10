"""Learned pitcher rates and innings, from history alone.

Two models, fitted walk-forward and tuned per target season (bucco.models.ml.core), on the dbt
feature tables (bucco.models.ml.features: marts.ml_pitcher_features and Statcast):

* rate: next season's park-neutral FIP-based runs above average per 9 innings, for every pitcher
  with an MLB or minor-league line in the four seasons before or on an Opening Day 40-man
  roster; fitted on every pitcher with MLB innings that season (weighted by innings), from
  2004, without HistGradientBoosting's early stopping. Until 2026-12-05 it was fitted on
  MIN_RATE_IP+ innings only, a cut on the outcome (pitchers who start badly lose their jobs;
  docs/R&D/calibration.md). MIN_RATE_IP remains a score window.
* innings: next season's MLB innings for every pitcher on an Opening Day 40-man roster (0 if
  none), from 2009; plain RMSE. Its inputs add the rate model's out-of-sample prediction for
  that season (ml_runs9), Opening Day status this season and last, and roster context
  (`roster_context`: rank by that prediction on the staff and among its starters (average start
  share over three seasons 0.5 or more) or relievers, how many of each, a starter's gap to the
  fifth-best starter, his share of the team's and the starters' recent MLB innings).

History inputs (features.history): four seasons of MLB and minor-league lines combined (batters
faced, innings, starts, games, their MLB parts, start share, the four FIP run parts per 700
batters faced against each league, ground-out share, the share in the minors and their level,
injured-list days, stints and 60-day stints), totals and plain averages over 2 to 4 seasons,
last season's second half, and Statcast (contact against, whiff and chase rates, pitch speed,
spin and break; three seasons, their average and the latest change; from 2016). In production
the rate model takes the pitch-parts grades in place of Statcast (PRODUCTION_EXTRA).

`fit_and_save` (`bucco fit-ml --targets pitchers`) saves predictions to PREDICTIONS_OWN. The
Marcel-input fits, arsenal inputs, framing, team offense and the parts and role rate modes were
experiments, retired with the git tag `pre-cleanup` (docs/R&D/ml_without_marcel.md,
docs/R&D/stuff_models.md).
"""

from __future__ import annotations

import logging

import duckdb
import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR, DUCKDB_PATH
from bucco.models.ml import features as fx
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

PREDICTIONS_OWN = CACHE_DIR / "derived" / "ml_pitchers_own.parquet"
FIRST_PREDICTED = 2012          # first season with learned values
FIRST_TRAIN = {"innings": 2009, "rate": 2004}
MIN_RATE_IP = 30.0              # the old training cut, still reported as a score window
SP_SHARE = 0.5                  # average start share that makes a starter in roster context
CONTEXT = ["ctx_q", "ctx_rank_team", "ctx_sp", "ctx_rot_rank", "ctx_n_sp", "ctx_rp_rank",
           "ctx_n_rp", "ctx_role_share", "ctx_team_role", "ctx_gap5", "ctx_rot_role"]
RATE_FEATURES = ["age", "season", *fx.history("pitcher")]
INNINGS_FEATURES = [*RATE_FEATURES, "ml_runs9", *OPENING_DAY, *CONTEXT]


# Optional input groups, adopted into the production fit: late-season stuff, recent_form,
# 2026-12-04 (rate RMSE 0.7868 to 0.7862, a tie, kept so better stuff grades carry through;
# docs/R&D/stuff_models.md), which needs pitch_value v2's per-pitch grades; pitch_parts,
# 2026-12-06: the pitch-parts grades in place of the raw Statcast inputs in the rate model (373
# to 244 inputs; rate RMSE 2016-26 0.7910 to 0.7915, a tie, kept for the smaller fit and so
# better grades carry through). The innings model keeps the Statcast inputs and does not take
# the grades. A fit can leave either out (`extra`) to test it. The staff-context inputs
# (org_error, staff_ip; 2026-12-04 to 2026-12-08) were removed: they read a frozen first stage
# that could not be rebuilt (docs/R&D/staff_effect.md).
EXTRA = ("recent_form", "pitch_parts", "peak_decline")
PRODUCTION_EXTRA = ("recent_form", "pitch_parts")
RATE_ONLY = ("pitch_parts",)    # extra groups the innings model does not take


def extra_names(extra=()) -> list[str]:
    """The inputs of the optional groups in `extra` (EXTRA): "recent_form", late-season stuff
    (bucco.models.ml.recent_form); "pitch_parts", pitch-parts grades (bucco.models.ml.pitch_parts),
    which replace the raw Statcast inputs in the rate model (`features`); "peak_decline", decline
    from peak in Statcast skills (bucco.models.ml.peak_decline), in both models."""
    unknown = set(extra) - set(EXTRA)
    if unknown:
        raise ValueError(f"unknown extra inputs {sorted(unknown)}; choose from {EXTRA}")
    from bucco.models.ml import peak_decline, pitch_parts, recent_form

    out = list(recent_form.FEATURES) if "recent_form" in extra else []
    out += list(pitch_parts.FEATURES) if "pitch_parts" in extra else []
    return out + (peak_decline.names("pitcher") if "peak_decline" in extra else [])


def extra_frame(extra=()) -> pd.DataFrame | None:
    """season, mlbam_id and `extra_names(extra)`, or None."""
    if not extra_names(extra):
        return None
    from bucco.models.ml import pitch_parts, recent_form

    frames = []
    if "recent_form" in extra:
        frames.append(recent_form.features())
    if "pitch_parts" in extra:
        frames.append(pitch_parts.features())
    if "peak_decline" in extra:
        from bucco.models.ml import peak_decline
        frames.append(peak_decline.features("pitcher", range(2016, 2100)))
    out = frames[0]
    for f in frames[1:]:
        out = out.merge(f, on=["season", "mlbam_id"], how="outer")
    return out


def features(model: str, extra=()) -> list[str]:
    """Inputs of "rate" or "innings", with the optional inputs in `extra` (EXTRA). With
    "pitch_parts", the rate model drops the raw Statcast inputs (features.statcast("pitcher"));
    the innings model takes neither change (RATE_ONLY)."""
    if model == "rate":
        drop = set(fx.statcast("pitcher")) if "pitch_parts" in extra else set()
        base = [c for c in RATE_FEATURES if c not in drop]
    else:
        base = INNINGS_FEATURES
        extra = tuple(g for g in extra if g not in RATE_ONLY)
    return base + extra_names(extra)


def frames(path=DUCKDB_PATH, extra: pd.DataFrame | None = None
           ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(rate rows: everyone in marts.ml_pitcher_features, target y = MLB runs per 9, weight vol =
    MLB innings; innings rows: pitchers on an Opening Day 40-man roster from 2009, target y = MLB
    innings (0 if none), vol = 1, with Opening Day status). Targets are unknown for the upcoming
    season. `extra` (`extra_frame`): merged in by season and player."""
    with duckdb.connect(str(path), read_only=True) as con:
        status = con.sql("select season, mlbam_id, il_group "
                         "from marts.player_preseason_status").df()
    f = fx.load("pitcher", path)
    if extra is not None:
        f = f.merge(extra, on=["season", "mlbam_id"], how="left")
    rate = f.copy()
    rate["y"] = rate["target_runs"] / rate["target_ip"].where(rate["target_ip"] > 0) * 9
    rate["vol"] = rate["target_ip"].fillna(0.0)
    rows = f[f["on_od_40"] & (f["season"] >= FIRST_TRAIN["innings"])] \
        .rename(columns={"od_team_id": "team_id"})
    rows = opening_day(rows, status)
    rows["y"] = rows["target_ip"]
    rows["vol"] = 1.0
    return rate, rows.reset_index(drop=True)


def roster_context(rows: pd.DataFrame) -> pd.DataFrame:
    """Where each rostered pitcher stands on his team (rows: season, team_id, mlbam_id, ml_runs9,
    avg3_gs_share, y1-y2 mlb_ip). Quality ctx_q is the learned rate (runs above average per 9);
    a starter has an average start share of SP_SHARE or more over the last three seasons; his
    role is his average MLB innings over the last two. Returns rows with CONTEXT."""
    rows = rows.copy()
    rows["ctx_q"] = rows["ml_runs9"]
    q = rows["ctx_q"].fillna(-5.0)
    team = [rows["season"], rows["team_id"]]
    sp = rows["avg3_gs_share"].fillna(0.0) >= SP_SHARE
    role = (rows["y1_mlb_ip"] + rows["y2_mlb_ip"]) / 2.0
    rows["ctx_sp"] = sp.astype(float)
    rows["ctx_rank_team"] = q.groupby(team).rank(ascending=False)
    rows["ctx_rot_rank"] = q.where(sp).groupby(team).rank(ascending=False)
    rows["ctx_rp_rank"] = q.where(~sp).groupby(team).rank(ascending=False)
    rows["ctx_n_sp"] = sp.groupby(team).transform("sum")
    rows["ctx_n_rp"] = (~sp).groupby(team).transform("sum")
    rows["ctx_team_role"] = role.groupby(team).transform("sum")
    rows["ctx_role_share"] = role / rows["ctx_team_role"].where(rows["ctx_team_role"] > 0)
    fifth = q.where(sp).groupby(team).transform(
        lambda s: s.nlargest(5).min() if s.notna().sum() >= 5 else np.nan)
    rows["ctx_gap5"] = (q - fifth).where(sp)
    rows["ctx_rot_role"] = role.where(sp).groupby(team).transform("sum")
    return rows


def innings_rows(rows: pd.DataFrame, runs9: pd.DataFrame) -> pd.DataFrame:
    """Innings rows with the rate model's predictions (runs9: season, mlbam_id, pred) as ml_runs9
    and roster context."""
    rows = rows.merge(runs9.rename(columns={"pred": "ml_runs9"}), on=["season", "mlbam_id"],
                      how="left")
    return roster_context(rows)


def _fit_rate(train, predict, feats, targets, models) -> pd.DataFrame:
    """Rate predictions (season, mlbam_id, pred); `models` gets the fitted models (target season
    -> model)."""
    return walk_forward(train, predict, feats, targets, True, models=models,
                        early_stopping=False)


def fit_and_save(path=DUCKDB_PATH, out=PREDICTIONS_OWN, extra=PRODUCTION_EXTRA,
                 reuse: pd.DataFrame | None = None) -> pd.DataFrame:
    """Fit both models walk-forward (rate for every season from 2009, innings from
    FIRST_PREDICTED, to the upcoming one) and save season, mlbam_id, ml_runs9 and ml_ip
    (rostered pitchers) to `out` (None: don't save). .attrs: "scores", "rows", "rate" and
    "models" (rate, innings: target season -> fitted model). `extra`: optional inputs (EXTRA);
    the production fit's by default. `reuse`: rate walk-forward predictions (season, mlbam_id,
    pred) made with these exact settings, kept for their seasons instead of refitted (not the
    upcoming one)."""
    rate, inn = frames(path, extra_frame(extra))
    upcoming = int(rate["season"].max())
    rate_targets = [t for t in range(FIRST_TRAIN["innings"], upcoming + 1) if t not in SHORTENED]
    targets = [t for t in rate_targets if t >= FIRST_PREDICTED]
    rate_train = rate[(rate["season"] >= FIRST_TRAIN["rate"]) & (rate["vol"] > 0)
                      & rate["y"].notna()]
    log.info("Fitting pitcher rates")
    models = {"rate": {}, "innings": {}}
    kept = reuse[reuse["season"].isin(rate_targets) & (reuse["season"] < upcoming)] \
        if reuse is not None else reuse
    fit_targets = [t for t in rate_targets if kept is None or t not in set(kept["season"])]
    runs9 = _fit_rate(rate_train, rate, features("rate", extra), fit_targets, models["rate"])
    if kept is not None:
        runs9 = pd.concat([kept[["season", "mlbam_id", "pred"]], runs9], ignore_index=True)
    inn = innings_rows(inn, runs9)
    log.info("Fitting pitcher innings")
    ip = walk_forward(inn[inn["y"].notna()], inn, features("innings", extra), targets, False,
                      models=models["innings"])
    ip["pred"] = ip["pred"].clip(lower=0.0)
    scored = rate[(rate["vol"] >= MIN_RATE_IP) & (rate["season"] >= FIRST_PREDICTED)]
    scores = {"rate": score(runs9, scored, centered=True),
              "innings": score(ip, inn, centered=False)}
    preds = runs9[runs9["season"] >= FIRST_PREDICTED].rename(columns={"pred": "ml_runs9"}).merge(
        ip.rename(columns={"pred": "ml_ip"}), on=["season", "mlbam_id"], how="outer")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        preds.to_parquet(out)
        runs9.rename(columns={"pred": "ml_runs9"}).to_parquet(out.with_name(
            out.stem + "_rate_all.parquet"))
        if out == PREDICTIONS_OWN:      # for players placed on a team (bucco.models.ml.signings)
            from bucco.models.ml import signings
            signings.save_model("pitcher", upcoming, models["innings"][upcoming])
            if upcoming in models["rate"]:
                save_upcoming("pitcher_rate", upcoming, models["rate"][upcoming])
    preds.attrs.update(scores=scores, rows=inn, rate=rate, models=models)
    return preds


def refresh_upcoming(path=DUCKDB_PATH, out=PREDICTIONS_OWN) -> pd.DataFrame:
    """Redo the upcoming season's predictions on the current rosters and inputs with the
    production fit's saved models: the rate model (`save_upcoming`; fitted for the upcoming
    season alone if none is saved, the same model as the full fit's, as fits are deterministic
    and its training seasons are complete) and the innings model (signings). Replaces only the
    upcoming season's rows of `out` and its rate_all file; returns them."""
    from bucco.models.ml import signings

    rate, inn = frames(path, extra_frame(PRODUCTION_EXTRA))
    upcoming = int(rate["season"].max())
    model = load_upcoming("pitcher_rate", upcoming)
    if model is None:
        log.info("No saved %d pitcher rate model: fitting that season alone", upcoming)
        train = rate[(rate["season"] >= FIRST_TRAIN["rate"]) & (rate["vol"] > 0)
                     & rate["y"].notna()]
        models: dict = {}
        _fit_rate(train, rate, features("rate", PRODUCTION_EXTRA), [upcoming], models)
        model = models[upcoming]
        save_upcoming("pitcher_rate", upcoming, model)
    saved = signings.load_model("pitcher")
    if saved["season"] != upcoming:
        raise RuntimeError(f"the saved innings model is for {saved['season']}, not {upcoming}; "
                           "run `bucco fit-ml --targets pitchers`")
    now = rate[rate["season"] == upcoming]
    runs9 = now[["season", "mlbam_id"]].assign(pred=model.predict(now))
    rows = innings_rows(inn[inn["season"] == upcoming], runs9)
    ip = rows[["season", "mlbam_id"]].assign(pred=saved["model"].predict(rows).clip(min=0.0))
    preds = runs9.rename(columns={"pred": "ml_runs9"}).merge(
        ip.rename(columns={"pred": "ml_ip"}), on=["season", "mlbam_id"], how="outer")
    if out is not None:
        keep = pd.read_parquet(out)
        pd.concat([keep[keep["season"] != upcoming], preds], ignore_index=True).to_parquet(out)
        all_path = out.with_name(out.stem + "_rate_all.parquet")
        keep = pd.read_parquet(all_path)
        pd.concat([keep[keep["season"] != upcoming], runs9.rename(columns={"pred": "ml_runs9"})],
                  ignore_index=True).to_parquet(all_path)
    return preds


def load_predictions(path=PREDICTIONS_OWN) -> pd.DataFrame:
    if not path.exists():
        raise RuntimeError(f"{path} not found. Run `bucco fit-ml --targets pitchers` first.")
    return pd.read_parquet(path)


def load_rate_all(path=PREDICTIONS_OWN) -> pd.DataFrame:
    """The rate model's predictions for every season from 2009 (season, mlbam_id, ml_runs9)."""
    p = path.with_name(path.stem + "_rate_all.parquet")
    if not p.exists():
        raise RuntimeError(f"{p} not found. Run `bucco fit-ml --targets pitchers` first.")
    return pd.read_parquet(p)
