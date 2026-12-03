"""A homebrew pitch-value model, in the spirit of Pitching+ (docs/R&D/stuff_models.md).

One joint model of a pitch's physics, location and count. Physics: speed, spin, arm-side and
induced vertical movement (mirrored so arm side is positive for both hands), release height,
side and extension, each as standard deviations from that season's league (NORMALIZED: the
tracking system changed in 2017 and 2020); its speed and movement minus the pitcher's primary
fastball in that season, on the same scale; and whether the batter stands on his side. Location: plate side mirrored by
batter side (negative is inside) and height scaled to the batter's zone (0 bottom, 1 top).
Count: balls and strikes. Never the outcome. Fitting them together lets location value depend
on the pitch (a riding fastball up, a sinker down).

Target: runs saved by the pitch (minus Savant's delta_run_exp) made count-neutral by removing
the mean for its count, so a ball at 3-0 is not charged against the fastballs thrown there. A
ball in play is charged the average for batted balls of its exit speed and launch angle (3 mph
by 4 degree bins, in the fitting seasons), so the defence and the hit's luck do not count.

A gradient-boosted model maps the physics to the target. `grades` scores the pitches of the
fitting seasons out of fold by pitcher (GroupKFold): no pitcher is graded by a model that saw
his own pitches. A pitcher-season becomes his runs saved per 100 pitches (pitching), overall
and for fastballs, breaking balls and offspeed pitches, with pitch counts; and, from the same
model, its two parts: stuff (each pitch valued at locations the league threw that pitch group
in that count, LOCATION_DRAWS draws averaged) and location (pitching minus stuff).

No look-ahead: season s is graded by a model fitted on seasons s - 2 to s only (`build`),
and the inputs for target season t (`features`) use the grades of seasons t - 3 to t - 1. A
grade never uses a pitch thrown after its season.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from bucco.config import CACHE_DIR
from bucco.extract.savant_pitches import PITCHES_DIR

log = logging.getLogger(__name__)

OUT_DIR = CACHE_DIR / "derived" / "pitch_value"
PHYSICS = ["speed", "spin", "hb", "ivb", "rel_side", "rel_height", "extension",
           "d_speed", "d_hb", "d_ivb", "same_side"]
NORMALIZED = ["speed", "spin", "hb", "ivb", "rel_side", "rel_height", "extension"]
LOCATION = ["loc_side", "loc_height"]
COUNT = ["balls", "strikes"]
INPUTS = PHYSICS + LOCATION + COUNT
LOCATION_DRAWS = 8
WINDOW = 3                  # seasons a grading model is fitted on, ending with the graded one
MAX_FIT_PITCHES = 750_000    # pitches each fold model is fitted on (a random sample)
FIRST_SEASON = 2015
SHRINK = 500                # pitches of league average added when shrinking
PITCH_GROUPS = ("fb", "brk", "off")
GROUP_PARTS = {"pv": "", "pvst": "stuff_", "pvloc": "location_"}   # input prefix: grade part
SHRINK_GROUP = 250          # pitches of league average added for a pitch group's grade
GRADE_COLUMNS = {"pv": "pv_rv100", "pvst": "pv_stuff_rv100", "pvloc": "pv_location_rv100"}
GROUPS = {"FF": "fb", "SI": "fb", "FC": "fb", "SL": "brk", "ST": "brk", "SV": "brk",
          "CU": "brk", "KC": "brk", "CS": "brk", "KN": "brk", "CH": "off", "FS": "off",
          "FO": "off", "SC": "off"}
EXCLUDE = {"PO", "IN", "EP", "AB", "UN"}       # pitchouts, intentional balls, eephus, unknown
FOLDS = 5
PARAMS = {"learning_rate": 0.05, "max_iter": 300, "max_leaf_nodes": 31,
          "min_samples_leaf": 500, "l2_regularization": 1.0}
SEED = 0
COLUMNS = ["pitch_type", "game_year", "pitcher", "p_throws", "stand", "balls", "strikes",
           "type", "release_speed", "release_spin_rate", "pfx_x", "pfx_z", "release_pos_x",
           "release_pos_z", "release_extension", "plate_x", "plate_z", "sz_top", "sz_bot",
           "launch_speed", "launch_angle", "delta_run_exp"]


def load(seasons) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(PITCHES_DIR / f"season={s}.parquet", columns=COLUMNS)
                      for s in seasons], ignore_index=True)


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Physics inputs, pitch group and the raw runs saved, one row per usable pitch."""
    df = raw[raw["pitch_type"].notna() & ~raw["pitch_type"].isin(EXCLUDE)
             & raw["release_speed"].notna() & raw["pfx_x"].notna()
             & raw["plate_x"].notna() & raw["delta_run_exp"].notna()].copy()
    arm = np.where(df["p_throws"] == "R", -1.0, 1.0)     # catcher's view: right-handers' arm
    df = df.assign(                                       # side is negative x
        season=df["game_year"].astype(int), mlbam_id=df["pitcher"].astype(int),
        speed=df["release_speed"], spin=df["release_spin_rate"],
        hb=df["pfx_x"] * 12 * arm, ivb=df["pfx_z"] * 12,
        rel_side=df["release_pos_x"] * arm, rel_height=df["release_pos_z"],
        extension=df["release_extension"],
        same_side=(df["stand"] == df["p_throws"]).astype(float),
        loc_side=df["plate_x"] * np.where(df["stand"] == "R", 1.0, -1.0),   # catcher's view:
        loc_height=(df["plate_z"] - df["sz_bot"]) / (df["sz_top"] - df["sz_bot"]),  # R inside
        balls=df["balls"].astype(float), strikes=df["strikes"].astype(float),       # is -x
        group=df["pitch_type"].map(GROUPS).fillna("other"),
        rs=-df["delta_run_exp"])
    # against the season's league (all its pitches): tracking changed from PITCHf/x to
    # TrackMan (2017) and Hawk-Eye (2020), and a grading model spans three seasons
    by_season = df.groupby("season")[NORMALIZED]
    df[NORMALIZED] = ((df[NORMALIZED] - by_season.transform("mean"))
                      / by_season.transform("std"))
    key = ["season", "mlbam_id"]
    fb = df[df["pitch_type"].isin(["FF", "SI", "FC"])]
    counts = fb.groupby(key + ["pitch_type"]).size().rename("n").reset_index()
    counts["rank"] = counts["pitch_type"].map({"FF": 0, "SI": 0, "FC": 1})
    primary = (counts.sort_values(key + ["rank", "n"], ascending=[True, True, True, False])
               .drop_duplicates(key)[key + ["pitch_type"]])
    fb_avg = (fb.merge(primary, on=key + ["pitch_type"])
              .groupby(key)[["speed", "hb", "ivb"]].mean().add_prefix("fb_").reset_index())
    df = df.merge(fb_avg, on=key, how="left")
    df["loc_height"] = df["loc_height"].replace([np.inf, -np.inf], np.nan)
    for c in ("speed", "hb", "ivb"):
        df[f"d_{c}"] = df[c] - df[f"fb_{c}"]
    return df.drop(columns=["fb_speed", "fb_hb", "fb_ivb"])


def target(df: pd.DataFrame) -> pd.Series:
    """Count-neutral runs saved, batted balls charged their exit-speed and angle average."""
    bip = df["type"] == "X"
    y = df["rs"].copy()
    bins = [(df["launch_speed"] // 3), (df["launch_angle"] // 4)]
    by_bin = y[bip].groupby([b[bip] for b in bins]).transform("mean")
    y.loc[bip] = by_bin.fillna(y[bip].mean())
    count = df["balls"].astype(str) + "-" + df["strikes"].astype(str)
    return y - y.groupby(count).transform("mean")


def model() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(random_state=SEED, **PARAMS)


def league_locations(df: pd.DataFrame, draws: int, seed: int = SEED) -> list[np.ndarray]:
    """`draws` arrays of locations, one per pitch, each drawn from the season's pitches of the
    same group and count (with replacement)."""
    rng = np.random.default_rng(seed)
    strata = df.groupby(["group", "balls", "strikes"]).indices
    out = []
    for _ in range(draws):
        loc = np.empty((len(df), len(LOCATION)))
        for idx in strata.values():
            loc[idx] = df[LOCATION].to_numpy()[rng.choice(idx, size=len(idx))]
        out.append(loc)
    return out


def grades(df: pd.DataFrame, score=None, draws: int = LOCATION_DRAWS,
           max_fit: int = MAX_FIT_PITCHES, inputs=None, y=None) -> pd.DataFrame:
    """Out-of-fold predicted runs saved (pitching) and its stuff part (the prediction averaged
    over league locations) for the pitches in `score` (a mask; all by default), folds grouped
    by pitcher: each fold's model is fitted on up to `max_fit` pitches (a random sample) of
    the other pitchers in `df`. `inputs` and the target `y` default to INPUTS and `target`."""
    inputs = INPUTS if inputs is None else inputs
    score = np.ones(len(df), bool) if score is None else np.asarray(score)
    y = (target(df) if y is None else y).to_numpy()
    x = df[inputs].to_numpy()
    cols = [inputs.index(c) for c in LOCATION]
    scored = np.flatnonzero(score)
    draws_ = league_locations(df.iloc[scored], draws)      # rows aligned with `scored`
    pos = np.full(len(df), -1)
    pos[scored] = np.arange(len(scored))
    out = pd.DataFrame(np.nan, index=df.index[scored], columns=["pitching", "stuff"])
    rng = np.random.default_rng(SEED)
    for k, (fit, test) in enumerate(GroupKFold(FOLDS).split(x, groups=df["mlbam_id"]), 1):
        test = test[score[test]]
        if len(fit) > max_fit:
            fit = rng.choice(fit, max_fit, replace=False)
        m = model().fit(x[fit], y[fit])
        rows = pos[test]
        out.iloc[rows, 0] = m.predict(x[test])
        moved = x[test].copy()
        total = np.zeros(len(test))
        for loc in draws_:
            moved[:, cols] = loc[rows]
            total += m.predict(moved)
        out.iloc[rows, 1] = total / len(draws_)
        log.info("fold %d of %d", k, FOLDS)
    return out


def pitcher_seasons(df: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """Runs saved per 100 pitches by pitcher-season: pitching overall and by pitch group, and
    its stuff and location parts."""
    key = ["season", "mlbam_id"]
    x = df[key + ["group"]].assign(pv=pred["pitching"] * 100, st=pred["stuff"] * 100)
    out = x.groupby(key).agg(pv_n=("pv", "size"), pv_rv100=("pv", "mean"),
                             pv_stuff_rv100=("st", "mean"))
    out["pv_location_rv100"] = out["pv_rv100"] - out["pv_stuff_rv100"]
    by = (x[x["group"] != "other"].groupby(key + ["group"])
          .agg(n=("pv", "size"), pv=("pv", "mean"), st=("st", "mean")).unstack("group"))
    for g in PITCH_GROUPS:
        out[f"pv_{g}_n"] = by.get(("n", g))
        out[f"pv_{g}_rv100"] = by.get(("pv", g))
        out[f"pv_{g}_stuff_rv100"] = by.get(("st", g))
        out[f"pv_{g}_location_rv100"] = out[f"pv_{g}_rv100"] - out[f"pv_{g}_stuff_rv100"]
    return out.reset_index()


def build(season: int) -> pd.DataFrame:
    """Grades for one season's pitchers from a model fitted on that season and the WINDOW - 1
    before it (out of fold by pitcher), saved to OUT_DIR: only pitches up to that season."""
    seasons = [t for t in range(season - WINDOW + 1, season + 1) if t >= FIRST_SEASON]
    df = prepare(load(seasons))
    score = (df["season"] == season).to_numpy()
    out = pitcher_seasons(df[score], grades(df, score))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_DIR / f"season={season}.parquet")
    log.info("graded %d pitchers for %d (fitted on %s)", len(out), season, seasons)
    return out


def load_grades(out_dir=OUT_DIR) -> pd.DataFrame:
    """Every saved season of grades (in `out_dir`)."""
    return pd.concat([pd.read_parquet(f) for f in sorted(out_dir.glob("season=*.parquet"))],
                     ignore_index=True)


def features(grades_: pd.DataFrame) -> pd.DataFrame:
    """Inputs by target season from pitcher-season grades: for the joint value (pv), its stuff
    part (pvst) and its location part (pvloc), last season (1_), the pitch-weighted average
    of the last three (avg_), and that average shrunk toward 0 (league average) by SHRINK
    pitches (s_); plus pitches graded last season and over three (pv1_n, pvavg_n). And for
    each pitch group (fastball, breaking, offspeed) the three-season average of each part
    shrunk by SHRINK_GROUP of its own pitches (pvfbs_, pvstbrks_, pvlocoffs_ ...) with its
    pitch count (pvfbavg_n ...); missing if he threw none of that group."""
    key = ["season", "mlbam_id"]
    by = grades_.set_index(key)
    spine = pd.concat([grades_[key].assign(season=grades_["season"] + k) for k in (1, 2, 3)]
                      ).drop_duplicates().reset_index(drop=True)
    lag = {k: by.reindex(pd.MultiIndex.from_arrays([spine["season"] - k, spine["mlbam_id"]]))
           .reset_index(drop=True) for k in (1, 2, 3)}
    n = {k: lag[k]["pv_n"].fillna(0.0) for k in (1, 2, 3)}
    tot = n[1] + n[2] + n[3]
    out = {"pv1_n": lag[1]["pv_n"], "pvavg_n": tot}
    for name, col in GRADE_COLUMNS.items():
        num = sum(lag[k][col].fillna(0.0) * n[k] for k in (1, 2, 3))
        out[f"{name}1_rv100"] = lag[1][col]
        out[f"{name}avg_rv100"] = num / tot.where(tot > 0)
        out[f"{name}s_rv100"] = (num / (tot + SHRINK)).where(tot > 0)
    for g in PITCH_GROUPS:                     # by pitch group, shrunk by its own pitches
        gn = {k: lag[k].get(f"pv_{g}_n", pd.Series(np.nan, index=spine.index)).fillna(0.0)
              for k in (1, 2, 3)}
        gtot = gn[1] + gn[2] + gn[3]
        out[f"pv{g}avg_n"] = gtot
        for name, part in GROUP_PARTS.items():
            col = f"pv_{g}_{part}rv100"
            num = sum(lag[k].get(col, pd.Series(np.nan, index=spine.index)).fillna(0.0) * gn[k]
                      for k in (1, 2, 3))
            out[f"{name}{g}s_rv100"] = (num / (gtot + SHRINK_GROUP)).where(gtot > 0)
    return pd.concat([spine, pd.DataFrame(out)], axis=1)


def feature_names(parts=("pv", "pvst", "pvloc"), groups: bool = False) -> list[str]:
    out = ["pv1_n", "pvavg_n"] + [f"{p}{s}_rv100" for p in parts for s in ("1", "avg", "s")]
    if groups:
        out += [f"pv{g}avg_n" for g in PITCH_GROUPS] + [
            f"{p}{g}s_rv100" for p in GROUP_PARTS for g in PITCH_GROUPS]
    return out
