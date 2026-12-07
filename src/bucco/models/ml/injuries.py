"""Learned injured-list time: how much of next season each rostered player spends on the IL.

For every hitter and pitcher on an Opening Day 40-man roster, a tree classifier
(`core.walk_forward_proba`, fitted walk-forward and tuned on log loss per target season) gives
the chance that his injured-list days next season fall in each of BINS: none, 1-20, 21-45,
46-90, 91-140, 141 or more. Hitters and pitchers get separate models, on the same rows as the
learned PA and innings models (bucco.models.ml.hitters, .pitchers). Inputs (PRODUCTION_INPUTS,
since 2026-12-06): the pruned set of theirs (four seasons of injured-list days, stints and
60-day stints, Opening Day status this season and last, age, workload, roster context, the
learned rate, and speed for hitters, velocity for pitchers) and the kind of injury
(bucco.models.ml.injury_history: days by body group, repeats, severe and UCL history, the
traumatic share, the Opening Day injury). No Marcel input. docs/R&D/injury_inputs.md.

The bins give each player his own distribution of time lost, for the injury simulation
(bucco.models.injury_sim): a draw picks a bin by its probability, then a day count uniformly
within it (`draw_days`), and his availability is 1 - days / SEASON_DAYS. Injured-list days are
known from 2009 (marts.player_il_seasons), so models are fitted from the 2009 target season and
predicted from FIRST_PREDICTED. `fit_and_save` (`bucco fit-ml --targets injuries`) saves every
season's probabilities to PREDICTIONS_OWN; marcel_ml_il_sim reads PREDICTIONS (the earlier fit
with Marcel inputs). See docs/R&D/il_model.md and docs/R&D/ml_without_marcel.md.
"""

from __future__ import annotations

import logging

import duckdb
import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR, DUCKDB_PATH
from bucco.models.ml.core import (
    SHORTENED,
    load_upcoming,
    log_loss,
    save_upcoming,
    walk_forward,
    walk_forward_proba,
)

log = logging.getLogger(__name__)

PREDICTIONS = CACHE_DIR / "derived" / "ml_injuries.parquet"          # Marcel-input fit (marcel_ml_*)
PREDICTIONS_OWN = CACHE_DIR / "derived" / "ml_injuries_own.parquet"
FIRST_PREDICTED = 2012
FIRST_TRAIN = 2009
SEASON_DAYS = 186.0                      # a regular season, first to last game
BIN_LOW = np.array([0, 1, 21, 46, 91, 141], dtype=float)       # first day of each bin
BIN_HIGH = np.array([0, 20, 45, 90, 140, SEASON_DAYS])        # last day of each bin
BIN_MID = (BIN_LOW + BIN_HIGH) / 2.0
N_BINS = len(BIN_LOW)
PROBS = [f"p{k}" for k in range(N_BINS)]

# Inputs (`select_features`): a base, "full" (the PA or innings model's) or "pruned" (only inputs
# with a plausible link to injury: injured-list history and Opening Day status, age and season,
# workload, roster context, one quality summary, and for hitters position, base stealing, sprint
# and bat speed, for pitchers fastball and slider velocity; docs/R&D/injury_inputs.md), plus
# optional groups: "types" (what kind of injury, bucco.models.ml.injury_history) and "load"
# (pitch counts, velocity, mechanics and command from the pitches, bucco.models.ml.pitch_load) or
# "load_core" (its velocity fade, late-season command and arm-angle change alone).
BASES = ("full", "pruned")
EXTRAS = ("types", "load", "load_core")
PRODUCTION_INPUTS = ("pruned", "types")   # adopted 2026-12-06 (docs/R&D/injury_inputs.md)
_KEEP = {
    "batter": (r"^(age|season|ml_off600)$|il_days|il_stints|on_60_day|^(od|prev)_|^on_40$"
               r"|^ctx_|^pt_|^y\d_(pa|games|mlb_pa|milb_share|milb_level|pos600|sbr)$"
               r"|^tot\d_(pa|games)$|^y1h2_(vol|share)$"
               r"|^(sc\d|scavg|scd)_(sprint_speed|avg_swing_speed)$"),
    "pitcher": (r"^(age|season|ml_runs9)$|il_days|il_stints|on_60_day|^(od|prev)_|^on_40$"
                r"|^ctx_|^pt_|^y\d_(bf|ip|gs|games|mlb_ip|mlb_gs|gs_share|milb_share|milb_level)$"
                r"|^tot\d_(bf|ip|gs|games|mlb_ip|mlb_gs)$|^avg\d_gs_share$"
                r"|^y1h2_(vol|share|gs_share)$|^(sc\d|scavg|scd)_(fb_speed|sl_speed)$"),
}


def select_features(kind: str, full: list[str], inputs=PRODUCTION_INPUTS) -> list[str]:
    """The injured-list model's inputs for `kind` ("batter", "pitcher") from the playing-time
    model's `full` list: `inputs` names a base (BASES) and any EXTRAS."""
    import re

    bad = set(inputs) - set(BASES) - set(EXTRAS)
    if bad or len(set(inputs) & set(BASES)) != 1:
        raise ValueError(f"inputs need one of {BASES} and any of {EXTRAS}; got {inputs}")
    feats = list(full) if "full" in inputs else [c for c in full if re.search(_KEEP[kind], c)]
    if "types" in inputs:
        from bucco.models.ml import injury_history

        feats += injury_history.FEATURES
    if "load" in inputs:
        from bucco.models.ml import pitch_load

        feats += pitch_load.FEATURES[kind]
    elif "load_core" in inputs:
        from bucco.models.ml import pitch_load

        feats += pitch_load.CORE[kind]
    return feats


def il_bin(days) -> np.ndarray:
    """Bin index of each injured-list day count."""
    return np.searchsorted(BIN_LOW, np.asarray(days, dtype=float), side="right") - 1


def expected_days(probs: np.ndarray) -> np.ndarray:
    """Expected injured-list days of each row of bin probabilities (draws are uniform within a
    bin, so each bin counts at its midpoint)."""
    return np.asarray(probs, dtype=float) @ BIN_MID


def expected_availability(probs: np.ndarray) -> np.ndarray:
    return 1.0 - expected_days(probs) / SEASON_DAYS


def draw_days(probs: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """(n, players) injured-list days: for each draw and player a bin from his probabilities,
    then a day count uniform within the bin."""
    probs = np.asarray(probs, dtype=float)
    cum = np.cumsum(probs / probs.sum(axis=1, keepdims=True), axis=1)
    u = rng.random((n, len(probs)))
    k = np.minimum((u[:, :, None] > cum[None, :, :]).sum(axis=2), N_BINS - 1)
    return BIN_LOW[k] + rng.random(k.shape) * (BIN_HIGH[k] - BIN_LOW[k])


def draw_availability(probs: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """(n, players) shares of a season each player is off the injured list."""
    return 1.0 - draw_days(probs, n, rng) / SEASON_DAYS


def frames(path=DUCKDB_PATH, marcel: bool = False, inputs=PRODUCTION_INPUTS
           ) -> dict[str, tuple[pd.DataFrame, list[str]]]:
    """kind ("batter", "pitcher") -> (rows, features): the learned playing-time models' rostered
    rows (with the saved rate predictions of `bucco fit-ml --targets hitters pitchers`), target
    y = next season's injured-list bin (unknown for the upcoming season), il_days and vol = 1;
    inputs as `select_features` picks them. `marcel`: with Marcel's inputs too."""
    from bucco.models.ml import hitters, pitchers

    with duckdb.connect(str(path), read_only=True) as con:
        il = con.sql("select season, mlbam_id, il_days from marts.player_il_seasons").df()
        last = int(con.execute("select max(season) from marts.player_batting_seasons").fetchall()[0][0])
    _, b_rows = hitters.frames(path, hitters.marcel_inputs(path) if marcel else None)
    b_rows = hitters.pa_rows(b_rows, hitters.load_offense_all().rename(
        columns={"ml_off600": "pred"}), path)
    _, p_rows = pitchers.frames(path, pitchers.marcel_inputs(path) if marcel else None)
    p_rows = pitchers.innings_rows(p_rows, pitchers.load_rate_all().rename(
        columns={"ml_runs9": "pred"}))
    out = {}
    for kind, rows, feats in (("batter", b_rows, hitters.features("PA", marcel)),
                              ("pitcher", p_rows, pitchers.features("innings", marcel))):
        rows = rows.drop(columns=["y"]).merge(il, on=["season", "mlbam_id"], how="left")
        done = rows["season"] <= last
        rows["il_days"] = rows["il_days"].fillna(0.0).where(done)
        rows["y"] = pd.Series(il_bin(rows["il_days"].fillna(0.0)), rows.index).where(done)
        rows["vol"] = 1.0
        rows = _with_extras(rows, kind, inputs, path)
        out[kind] = (rows, select_features(kind, feats, inputs))
    return out


def _with_extras(rows: pd.DataFrame, kind: str, inputs, path) -> pd.DataFrame:
    """rows with the EXTRAS inputs that `inputs` names merged in (season, mlbam_id)."""
    if "types" in inputs:
        from bucco.models.ml import injury_history

        rows = injury_history.with_defaults(
            rows.merge(injury_history.features(path), on=["season", "mlbam_id"], how="left"))
    if "load" in inputs or "load_core" in inputs:
        from bucco.models.ml import pitch_load

        rows = rows.merge(pitch_load.features(kind, path), on=["season", "mlbam_id"],
                          how="left")
    return rows


def base_rates(rows: pd.DataFrame, targets) -> pd.DataFrame:
    """The reference forecast: each target season's bin shares over every earlier season
    (season, mlbam_id, p0 ..)."""
    known = rows[rows["y"].notna() & ~rows["season"].isin(SHORTENED)]
    out = []
    for t in targets:
        prior = known[(known["season"] < t) & (known["season"] >= FIRST_TRAIN)]
        share = np.bincount(prior["y"].astype(int), minlength=N_BINS) / len(prior)
        r = rows[rows["season"] == t][["season", "mlbam_id"]]
        out.append(r.assign(**dict(zip(PROBS, share, strict=True))))
    return pd.concat(out, ignore_index=True)


def score(pred: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Holdout scores, overall and by season (completed seasons other than SHORTENED): log loss
    of the bins and RMSE of expected days, for the model and the base rates; RMSE of last
    season's days carried forward; the share of players with any injured-list time and the
    model's mean chance of it."""
    targets = sorted(pred["season"].unique())
    base = base_rates(rows, targets)
    x = rows[["season", "mlbam_id", "y", "il_days", "y1_il_days"]].merge(pred, on=["season",
                                                                               "mlbam_id"])
    x = x.merge(base, on=["season", "mlbam_id"], suffixes=("", "_base"))
    x = x[x["y"].notna() & ~x["season"].isin(SHORTENED)]

    def one(g):
        m, b = g[PROBS].to_numpy(), g[[f"{p}_base" for p in PROBS]].to_numpy()
        last = g["y1_il_days"].fillna(0.0)
        return {"log_loss": log_loss(m, g["y"]), "log_loss_base": log_loss(b, g["y"]),
                "days_rmse": float(np.sqrt(np.mean((expected_days(m) - g["il_days"]) ** 2))),
                "days_rmse_base": float(np.sqrt(np.mean((expected_days(b) - g["il_days"]) ** 2))),
                "days_rmse_last": float(np.sqrt(np.mean((last - g["il_days"]) ** 2))),
                "any_il": float((g["y"] > 0).mean()), "any_il_pred": float(1 - g["p0"].mean()),
                "players": len(g)}

    out = {"all": one(x)} | {int(s): one(g) for s, g in x.groupby("season")}
    return pd.DataFrame(out).T


def calibration(pred: pd.DataFrame, rows: pd.DataFrame, groups: int = 10) -> pd.DataFrame:
    """Players in tenths of expected injured-list days: mean expected and actual days, and the
    predicted and actual share with any time on the list."""
    x = rows[["season", "mlbam_id", "y", "il_days"]].merge(pred, on=["season", "mlbam_id"])
    x = x[x["y"].notna() & ~x["season"].isin(SHORTENED)].copy()
    x["expected"] = expected_days(x[PROBS].to_numpy())
    x["group"] = pd.qcut(x["expected"].rank(method="first"), groups, labels=False) + 1
    return x.groupby("group").agg(players=("y", "size"), expected_days=("expected", "mean"),
                                  actual_days=("il_days", "mean"),
                                  any_il_pred=("p0", lambda p: 1 - p.mean()),
                                  any_il=("y", lambda y: (y > 0).mean()))


def bin_shares(log_days: np.ndarray) -> np.ndarray:
    """Share of each row's simulated log day counts (rows, draws) in bins 1 .. N_BINS - 1, days
    rounded and held between 1 and SEASON_DAYS."""
    days = np.clip(np.rint(np.exp(log_days)), 1, SEASON_DAYS)
    k = il_bin(days.ravel()).reshape(days.shape)
    return np.stack([(k == b).mean(axis=1) for b in range(1, N_BINS)], axis=1)


def hurdle_proba(train_rows: pd.DataFrame, predict_rows: pd.DataFrame, feats: list[str],
                 targets) -> pd.DataFrame:
    """The hurdle alternative to `walk_forward_proba`, in the same bins: a yes/no tree model of
    any injured-list time, then, for players with some, a tree regressor of log days. His days if
    hurt are his predicted log days plus an error drawn from the regressor's out-of-sample errors
    in earlier target seasons (for the first target, the spread of log days around their mean
    before it), so the shape is learned rather than assumed. train_rows need il_days. Returns
    season, mlbam_id, p0 .. p5 (p0 = 1 - chance of any time) and hurt_log_days."""
    any_rows = train_rows.assign(y=(train_rows["il_days"] > 0).astype(float))
    p_any = walk_forward_proba(any_rows, predict_rows, feats, targets, 2)
    hurt = train_rows[train_rows["il_days"] > 0]
    hurt = hurt.assign(y=np.log(hurt["il_days"].astype(float)))
    mu = walk_forward(hurt, predict_rows, feats, targets, centered=False)
    out = p_any.rename(columns={"p1": "p_any"}).drop(columns="p0") \
        .merge(mu.rename(columns={"pred": "hurt_log_days"}), on=["season", "mlbam_id"])
    err = hurt[["season", "mlbam_id", "y"]].merge(mu, on=["season", "mlbam_id"])
    err = err.assign(e=err["y"] - err["pred"])
    parts = []
    for t in targets:
        pool = err.loc[err["season"] < t, "e"].to_numpy()
        if len(pool) < 100:                              # no earlier holdout: plain spread
            before = hurt[hurt["season"] < t]["y"]
            pool = (before - before.mean()).to_numpy()
        x = out[out["season"] == t]
        shares = bin_shares(x["hurt_log_days"].to_numpy()[:, None] + pool[None, :])
        probs = shares * x["p_any"].to_numpy()[:, None]
        parts.append(x[["season", "mlbam_id", "hurt_log_days"]].assign(
            p0=1 - x["p_any"].to_numpy(), **{f"p{k}": probs[:, k - 1] for k in range(1, N_BINS)}))
    return pd.concat(parts, ignore_index=True)[["season", "mlbam_id", *PROBS, "hurt_log_days"]]


def fit_and_save(path=DUCKDB_PATH, out=PREDICTIONS_OWN, method: str = "bins",
                 marcel: bool = False, inputs=PRODUCTION_INPUTS) -> pd.DataFrame:
    """Fit both kinds walk-forward for every season from FIRST_PREDICTED to the upcoming one and
    save season, mlbam_id, kind, p0 .. p5 and il_exp_days to `out` (None: don't save). `marcel`:
    with Marcel's inputs; `inputs`: see `select_features`. Holdout scores and calibration tables
    are in .attrs["scores"] and .attrs["calibration"]."""
    preds, scores, calib = [], {}, {}
    for kind, (rows, feats) in frames(path, marcel, inputs).items():
        upcoming = int(rows["season"].max())
        targets = [t for t in range(FIRST_PREDICTED, upcoming + 1) if t not in SHORTENED]
        train = rows[(rows["season"] >= FIRST_TRAIN) & rows["y"].notna()]
        log.info("Fitting %s injured-list time", kind)
        if method == "hurdle":
            pred = hurdle_proba(train, rows, feats, targets)
        else:
            models: dict = {}
            pred = walk_forward_proba(train, rows, feats, targets, N_BINS, models=models)
            if out == PREDICTIONS_OWN and not marcel and tuple(inputs) == PRODUCTION_INPUTS:
                save_upcoming(f"{kind}_injuries", upcoming, models[upcoming])
        scores[kind], calib[kind] = score(pred, rows), calibration(pred, rows)
        preds.append(pred.assign(kind=kind))
    preds = pd.concat(preds, ignore_index=True)
    preds["il_exp_days"] = expected_days(preds[PROBS].to_numpy())
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        preds.to_parquet(out)
    preds.attrs["scores"], preds.attrs["calibration"] = scores, calib
    return preds


def refresh_upcoming(path=DUCKDB_PATH, out=PREDICTIONS_OWN) -> pd.DataFrame:
    """Redo the upcoming season's probabilities on the current rosters with the production
    fit's saved models (`save_upcoming`; fitted for the upcoming season alone if none is saved,
    the same model as the full fit's). Reads the saved hitter and pitcher predictions, so run
    after their refresh. Replaces only the upcoming season's rows of `out`; returns them."""
    preds = []
    for kind, (rows, feats) in frames(path).items():
        upcoming = int(rows["season"].max())
        model = load_upcoming(f"{kind}_injuries", upcoming)
        if model is None:
            log.info("No saved %d %s injury model: fitting that season alone", upcoming, kind)
            train = rows[(rows["season"] >= FIRST_TRAIN) & rows["y"].notna()]
            models: dict = {}
            walk_forward_proba(train, rows, feats, [upcoming], N_BINS, models=models)
            model = models[upcoming]
            save_upcoming(f"{kind}_injuries", upcoming, model)
        now = rows[rows["season"] == upcoming]
        probs = pd.DataFrame(model.predict(now), columns=PROBS, index=now.index)
        preds.append(pd.concat([now[["season", "mlbam_id"]], probs], axis=1).assign(kind=kind))
    preds = pd.concat(preds, ignore_index=True)
    preds["il_exp_days"] = expected_days(preds[PROBS].to_numpy())
    if out is not None:
        keep = pd.read_parquet(out)
        seasons = preds["season"].unique()
        pd.concat([keep[~keep["season"].isin(seasons)], preds],
                  ignore_index=True).to_parquet(out)
    return preds


def load_predictions(path=PREDICTIONS) -> pd.DataFrame:
    if not path.exists():
        raise RuntimeError(f"{path} not found. Run `bucco fit-ml --targets injuries` first.")
    return pd.read_parquet(path)
