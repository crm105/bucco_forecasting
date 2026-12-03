"""A homebrew pitch-value model, in the spirit of Pitching+ (docs/R&D/stuff_models.md).

One joint model of a pitch's physics, location and count. Physics: speed, spin, arm-side and
induced vertical movement (inches, mirrored so arm side is positive for both hands), release
height, side and extension, its speed and movement minus the pitcher's primary fastball in that
season, and whether the batter stands on the pitcher's side. Location: plate side mirrored by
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

No look-ahead when used as a feature for target season t: the model is fitted on seasons
before t, and only those seasons' pitches are graded.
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
LOCATION = ["loc_side", "loc_height"]
COUNT = ["balls", "strikes"]
INPUTS = PHYSICS + LOCATION + COUNT
LOCATION_DRAWS = 8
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


def grades(df: pd.DataFrame, draws: int = LOCATION_DRAWS) -> pd.DataFrame:
    """Out-of-fold predicted runs saved for every pitch (pitching), and its stuff part (the
    prediction averaged over league locations), folds grouped by pitcher."""
    y = target(df)
    x = df[INPUTS].to_numpy()
    cols = [INPUTS.index(c) for c in LOCATION]
    draws_ = league_locations(df, draws)
    out = pd.DataFrame(np.nan, index=df.index, columns=["pitching", "stuff"])
    for k, (fit, score) in enumerate(GroupKFold(FOLDS).split(df, groups=df["mlbam_id"]), 1):
        m = model().fit(x[fit], y.iloc[fit])
        out.iloc[score, 0] = m.predict(x[score])
        moved = x[score].copy()
        total = np.zeros(len(score))
        for loc in draws_:
            moved[:, cols] = loc[score]
            total += m.predict(moved)
        out.iloc[score, 1] = total / len(draws_)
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
    by = x[x["group"] != "other"].pivot_table(index=key, columns="group", values="pv",
                                              aggfunc=["mean", "size"])
    for g in ("fb", "brk", "off"):
        out[f"pv_{g}_rv100"] = by.get(("mean", g))
        out[f"pv_{g}_n"] = by.get(("size", g))
    return out.reset_index()


def build(season: int) -> pd.DataFrame:
    """Grades for one season's pitchers from a model fitted on that season (out of fold);
    saved to OUT_DIR. Input for target season + 1 onward."""
    df = prepare(load([season]))
    out = pitcher_seasons(df, grades(df))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_DIR / f"season={season}.parquet")
    return out
