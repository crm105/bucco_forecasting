"""Learned fielding: each hitter's Statcast fielding runs per PA next season.

Predicts next season's fielding run value per 600 PA (Baseball Savant, relative to the average
fielder at each position; framing, throwing and blocking for catchers) for every hitter Marcel
projects who has Statcast fielding in one of the three seasons before. That is the population of
the weighted average it improves on (`player_inputs.statcast_fielding_rates`: 3:2:1 with 1,000 PA
of average mixed in), which is the starting point of both parts. The prediction is the average
of two corrections to it, each fitted walk-forward on earlier seasons only, weighted by PA, on
hitters with MIN_TRAIN_PA or more:

* trees (`core.walk_forward`, tuned per target season) on the gap between the season's fielding
  and the weighted average, from TREE_FEATURES;
* a ridge line (`linear_inputs`) on the season's fielding, from the weighted average, its
  negative part (the worst fielders are shrunk too little), age (centered at 28, with a hinge
  past 30), last season's sprint speed, the share of outs at SS, CF, C and 1B, and the borrowed
  Steamer/ZiPS fielding.

What they correct, on 2021-2026: the weighted average has no aging (hitters 25 and under beat it
by 1 run per 600, those over 29 fall 1 short), and gives too little credit to fast runners and
shortstops. With few seasons of Statcast fielding, more inputs (each part of fielding run value
weighted and shrunk on its own) overfitted. Statcast fielding starts in 2016, so the first target
season with two seasons to tune on and one to fit on is FIRST_PREDICTED; earlier seasons keep the
weighted average.

`fit_and_save` (`bucco fit-ml --targets fielding`) saves season, mlbam_id, ml_fld600 to
PREDICTIONS; `player_inputs.marcel_projections(ml_fielding=True)` uses them in place of the
weighted average. See docs/R&D/fielding.md.
"""

from __future__ import annotations

import logging

import duckdb
import pandas as pd
from sklearn.linear_model import Ridge

from bucco.config import CACHE_DIR, DUCKDB_PATH
from bucco.models.ml.core import DECAY, SHORTENED, lagged, score, walk_forward

log = logging.getLogger(__name__)

PREDICTIONS = CACHE_DIR / "derived" / "ml_fielding.parquet"
FIRST_TARGET = 2017             # the first season with a Statcast fielding season before it
FIRST_PREDICTED = 2021          # 2017-2019 to fit and tune on (2020 is left out)
MIN_TRAIN_PA = 100.0
SCORE_PA = 300.0                # holdout scores: hitters with this many PA
RIDGE_ALPHA = 1.0
PARTS = ["range", "arm", "dp", "receiving_1b", "framing", "throwing", "blocking"]
SPOTS = ["c", "1b", "2b", "3b", "ss", "lf", "cf", "rf"]
LAGS = ["pa", "outs", "fld600", *[f"{p}600" for p in PARTS],
        *[f"share_{s}" for s in SPOTS], "sprint_speed"]
VOLUMES = ("pa", "outs")
TREE_FEATURES = ["base600", "borrowed600", "pos600", "age", "y1_sprint_speed",
                 "y2_sprint_speed", "y1_share_c", "y1_share_ss", "y1_share_cf", "y1_share_1b",
                 "y1_pa", "y2_pa", "y1_fld600", "y2_fld600", "y3_fld600"]
LINEAR_SPOTS = ["ss", "cf", "c", "1b"]


def history(path=DUCKDB_PATH) -> pd.DataFrame:
    """One row per hitter and season from 2016 with PA: fielding runs and parts per 600 PA (0
    with no Savant fielding line), outs in the field, the share at each position, sprint
    speed."""
    with duckdb.connect(str(path), read_only=True) as con:
        h = con.sql("select b.season, b.mlbam_id, b.pa, f.* exclude (season, mlbam_id) "
                    "from marts.player_batting_seasons b left join staging.stg_savant__fielding f "
                    "using (season, mlbam_id) where not b.is_pitcher and b.pa > 0 "
                    "and b.season >= 2016").df()
        speed = con.sql("select season, mlbam_id, sprint_speed from staging.stg_savant__players "
                        "where player_type = 'batter'").df()
    pa = h["pa"].astype(float)
    out = pd.DataFrame({"season": h["season"], "mlbam_id": h["mlbam_id"], "pa": pa,
                        "outs": h["outs_total"].fillna(0).astype(float)})
    out["fld600"] = h["fielding_runs"].fillna(0.0) / pa * 600
    for p in PARTS:
        out[f"{p}600"] = h[f"{p}_runs"].fillna(0.0) / pa * 600
    outs = out["outs"].where(out["outs"] > 0)
    for s in SPOTS:
        out[f"share_{s}"] = (h[f"outs_{s}"] / outs).fillna(0.0)
    speed = speed.drop_duplicates(["season", "mlbam_id"])
    return out.merge(speed, on=["season", "mlbam_id"], how="left")


def frame(batters: pd.DataFrame, borrowed: pd.DataFrame, base: pd.DataFrame,
          path=DUCKDB_PATH) -> pd.DataFrame:
    """Rows to fit and predict: Marcel's batters (season, mlbam_id, age, pa, def_runs, fld_runs,
    has_position: positional Def, before fielding is added) from FIRST_TARGET with a weighted
    average in `base` (season, mlbam_id, fld_rate), with the history inputs, the borrowed
    fielding (`borrowed`: season, mlbam_id, fld_runs, pa: Marcel with Steamer/ZiPS Def), the
    target (y: fielding runs per 600 PA; unknown for a season not played) and vol (PA)."""
    b = batters[batters["season"] >= FIRST_TARGET]
    if "has_position" in b:
        b = b[b["has_position"].astype(bool)]
    pa = b["pa"].where(b["pa"] > 0)
    rows = pd.DataFrame({"season": b["season"], "mlbam_id": b["mlbam_id"], "age": b["age"],
                         "pos600": (b["def_runs"] / pa * 600).to_numpy()})
    rows = rows.drop_duplicates(["season", "mlbam_id"])
    rows = rows.merge(base[["season", "mlbam_id", "fld_rate"]], on=["season", "mlbam_id"])
    rows["base600"] = rows.pop("fld_rate") * 600
    bpa = borrowed["pa"].where(borrowed["pa"] > 0)
    bor = borrowed.assign(borrowed600=borrowed["fld_runs"] / bpa * 600)
    rows = rows.merge(bor[["season", "mlbam_id", "borrowed600"]]
                      .drop_duplicates(["season", "mlbam_id"]), on=["season", "mlbam_id"],
                      how="left")
    hist = history(path)
    rows = lagged(rows, hist, LAGS, VOLUMES)
    act = hist[["season", "mlbam_id", "pa", "fld600"]].rename(columns={"pa": "vol"})
    rows = rows.merge(act, on=["season", "mlbam_id"], how="left")
    rows["target"] = rows.pop("fld600")
    rows["vol"] = rows["vol"].fillna(0.0)
    rows["y"] = rows["target"] - rows["base600"]          # the trees fit the gap
    return rows


def linear_inputs(rows: pd.DataFrame) -> pd.DataFrame:
    """The ridge line's inputs for `frame` rows (see module notes)."""
    age = rows["age"].astype(float)
    speed = rows["y1_sprint_speed"].astype(float)
    x = pd.DataFrame({"base": rows["base600"], "base_neg": rows["base600"].clip(upper=0.0),
                      "age": age - 28.0, "age_hi": (age - 30.0).clip(lower=0.0),
                      "speed": (speed - 27.5).fillna(0.0),
                      "speed_na": speed.isna().astype(float),
                      "borrowed": rows["borrowed600"].fillna(rows["base600"])},
                     index=rows.index)
    for s in LINEAR_SPOTS:
        x[f"share_{s}"] = rows[f"y1_share_{s}"].astype(float).fillna(0.0)
    return x


def walk_forward_linear(train: pd.DataFrame, rows: pd.DataFrame, targets) -> pd.DataFrame:
    """Ridge predictions of the season's fielding (train["target"]) for each target season,
    fitted on earlier seasons (weighted as core.fit). Returns season, mlbam_id, pred."""
    usable = train[~train["season"].isin(SHORTENED)]
    x_all, x_rows = linear_inputs(usable), linear_inputs(rows)
    out = []
    for t in targets:
        fit_on = usable["season"] < t
        w = usable.loc[fit_on, "vol"] * DECAY ** (t - 1 - usable.loc[fit_on, "season"])
        model = Ridge(alpha=RIDGE_ALPHA).fit(x_all[fit_on], usable.loc[fit_on, "target"],
                                             sample_weight=w)
        now = rows["season"] == t
        out.append(rows.loc[now, ["season", "mlbam_id"]].assign(
            pred=model.predict(x_rows[now])))
    return pd.concat(out, ignore_index=True)


def _inputs(path=DUCKDB_PATH):
    from bucco.models.player_inputs import (
        marcel_projections,
        staff_projection_settings,
        statcast_fielding_rates,
    )

    # the learned models' Marcel settings up to roster_source, without Statcast fielding
    settings = list(staff_projection_settings())[:11]
    borrowed, _ = marcel_projections(*settings, statcast_fielding=False, path=path)
    settings[3] = False                                   # no fielding at all: positional Def
    positional, _ = marcel_projections(*settings, statcast_fielding=False, path=path)
    return positional, borrowed, statcast_fielding_rates(path)


def fit_and_save(path=DUCKDB_PATH, out=PREDICTIONS) -> pd.DataFrame:
    """Fit walk-forward for every season from FIRST_PREDICTED to the upcoming one and save
    season, mlbam_id, ml_fld600 to `out` (None: don't save). Holdout scores (fielding runs per
    600 PA, hitters with SCORE_PA or more, PA-weighted, against the weighted average) are in
    .attrs["scores"]."""
    positional, borrowed, base = _inputs(path)
    rows = frame(positional, borrowed, base, path)
    upcoming = int(rows["season"].max())
    targets = [t for t in range(FIRST_PREDICTED, upcoming + 1) if t != 2020]
    train = rows[rows["y"].notna() & (rows["vol"] >= MIN_TRAIN_PA)]
    log.info("Fitting fielding")
    tree = walk_forward(train, rows, TREE_FEATURES, targets, centered=False)
    line = walk_forward_linear(train, rows, targets)
    preds = rows[["season", "mlbam_id", "base600"]].merge(tree, on=["season", "mlbam_id"]) \
        .merge(line, on=["season", "mlbam_id"], suffixes=("_tree", "_line"))
    preds["ml_fld600"] = ((preds["base600"] + preds["pred_tree"]) + preds["pred_line"]) / 2.0
    preds = preds[["season", "mlbam_id", "ml_fld600"]]
    scored = rows[rows["vol"] >= SCORE_PA].assign(y=lambda d: d["target"])
    scores = {"fielding": score(preds.rename(columns={"ml_fld600": "pred"}), scored,
                                centered=False, baseline="base600")}
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        preds.to_parquet(out)
    preds.attrs["scores"] = scores
    return preds


def load_predictions(path=PREDICTIONS) -> pd.DataFrame:
    if not path.exists():
        raise RuntimeError(f"{path} not found. Run `bucco fit-ml --targets fielding` first.")
    return pd.read_parquet(path)


def rates(preds: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """season, mlbam_id, fld_rate (fielding runs per PA): the learned rate where there is one,
    else the weighted average (`base`, as statcast_fielding_rates)."""
    learned = preds.assign(fld_rate=preds["ml_fld600"] / 600)[["season", "mlbam_id", "fld_rate"]]
    keys = pd.MultiIndex.from_frame(learned[["season", "mlbam_id"]])
    rest = base[~pd.MultiIndex.from_frame(base[["season", "mlbam_id"]]).isin(keys)]
    return pd.concat([learned, rest[["season", "mlbam_id", "fld_rate"]]], ignore_index=True)
