"""Pitch value, version 2: more physics and an opponent- and park-adjusted target
(docs/R&D/stuff_models.md). Same model, fitting and grades as bucco.models.ml.pitch_value
(version 1), saved separately (OUT_DIR); version 1 is unchanged.

Inputs added to version 1's physics, location and count:

* approach angles: vertical and horizontal angle at the front of the plate (17 inches), from
  the trajectory at 50 feet (vx0, vy0, vz0, ax, ay, az); horizontal mirrored so arm side is
  positive;
* arm angle (Savant, from 2020; missing before);
* seam-shifted wake: Savant's spin axis minus the axis implied by the observed movement
  (tilt = 180 - atan2(pfx_x, pfx_z) degrees), mirrored for left-handers; from 2020, when the
  spin axis is measured;
* release consistency: the spread of his release point for that pitch type in the season, and
  the distance of that pitch type's mean release point from his primary fastball's;
* gaps from all his other pitches: distance (speed and both movements) to his nearest other
  pitch type thrown 5%+ of the time and the gaps to it, the number of such pitch types, and the
  usage-weighted spread of his arsenal.

Each physical measure is in standard deviations from the season's league (as in version 1)
and then adjusted for the park: how a pitch measures there against the same pitcher's same
pitch type elsewhere in the season, shrunk (PARK_PHYSICS_SHRINK pitches); this takes out air
(Coors) and each park's tracking calibration.

Target: version 1's (count-neutral runs saved, batted balls charged their exit speed and angle
average) less the batter's average over the fitting seasons (shrunk by BATTER_SHRINK pitches)
and then the park's average that season (shrunk by PARK_SHRINK), so a pitcher is not credited
for weak opponents or a pitcher's park.

No look-ahead: as version 1, season s is graded by a model fitted on seasons s - 2 to s, and
every adjustment uses those seasons only.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from bucco.config import GRADES_DIR
from bucco.extract.savant_pitches import PITCHES_DIR
from bucco.models.ml import pitch_value as v1

log = logging.getLogger(__name__)

# Grades live outside the cache: a season takes about 10 minutes to grade. VERSIONS records the
# MODEL_VERSION each season was graded with; bump MODEL_VERSION whenever the grading changes
# (inputs, target, fitting) and `grade` regrades every season, so the improvement reaches the
# pitcher inputs built from these grades (recent_form, the pv2 inputs).
MODEL_VERSION = "2.0"
OUT_DIR = GRADES_DIR / "pitch_value_v2"
VERSIONS = OUT_DIR / "versions.json"
COLUMNS = [*v1.COLUMNS, "vx0", "vy0", "vz0", "ax", "ay", "az", "arm_angle", "spin_axis",
           "home_team", "batter", "game_date", "game_pk", "at_bat_number", "pitch_number"]
PITCHES_OUT = OUT_DIR / "pitches"    # each graded pitch, for grades over part of a season
PITCH_KEEP = ["season", "mlbam_id", "game_date", "game_pk", "at_bat_number", "pitch_number",
              "pitch_type", "group"]
NORMALIZED = [*v1.NORMALIZED, "vaa", "haa", "arm_angle", "ssw"]
ADDED = ["vaa", "haa", "arm_angle", "ssw", "rel_sd", "rel_gap_fb", "near_dist", "near_dspeed",
         "near_dhb", "near_divb", "n_types", "spread"]
INPUTS = [*v1.PHYSICS, *ADDED, *v1.LOCATION, *v1.COUNT]
PLATE_Y = 17 / 12           # front of the plate, feet from its back point
START_Y = 50.0              # Statcast's trajectory starts here
MIN_USAGE = 0.05            # pitch types counted among his other pitches
PARK_PHYSICS_SHRINK = 2000
BATTER_SHRINK = 1500
PARK_SHRINK = 5000
SHAPE = ["speed", "hb", "ivb"]


def load(seasons) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(PITCHES_DIR / f"season={s}.parquet", columns=COLUMNS)
                      for s in seasons], ignore_index=True)


def approach_angles(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Vertical and horizontal approach angle (degrees) at the front of the plate."""
    vy = -np.sqrt(df["vy0"] ** 2 - 2 * df["ay"] * (START_Y - PLATE_Y))
    t = (vy - df["vy0"]) / df["ay"]
    vz = df["vz0"] + df["az"] * t
    vx = df["vx0"] + df["ax"] * t
    return -np.degrees(np.arctan(vz / vy)), -np.degrees(np.arctan(vx / vy))


def seam_shifted_wake(df: pd.DataFrame) -> pd.Series:
    """Measured spin axis minus the axis implied by the movement (degrees, -180 to 180),
    positive in the same direction for both hands."""
    tilt = 180 - np.degrees(np.arctan2(df["pfx_x"], df["pfx_z"]))
    gap = (df["spin_axis"] - tilt + 180) % 360 - 180
    return gap * np.where(df["p_throws"] == "R", 1.0, -1.0)


def _shrunk_mean(values: pd.Series, by, k: float) -> pd.Series:
    g = values.groupby(by)
    return g.transform("sum") / (g.transform("count") + k)


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Version 1's inputs plus the added ones (ADDED), one row per usable pitch."""
    df = raw[raw["pitch_type"].notna() & ~raw["pitch_type"].isin(v1.EXCLUDE)
             & raw["release_speed"].notna() & raw["pfx_x"].notna()
             & raw["plate_x"].notna() & raw["delta_run_exp"].notna()].copy()
    arm = np.where(df["p_throws"] == "R", -1.0, 1.0)
    vaa, haa = approach_angles(df)
    df = df.assign(
        season=df["game_year"].astype(int), mlbam_id=df["pitcher"].astype(int),
        speed=df["release_speed"], spin=df["release_spin_rate"],
        hb=df["pfx_x"] * 12 * arm, ivb=df["pfx_z"] * 12,
        rel_side=df["release_pos_x"] * arm, rel_height=df["release_pos_z"],
        extension=df["release_extension"], vaa=vaa, haa=haa * arm,
        ssw=seam_shifted_wake(df),
        same_side=(df["stand"] == df["p_throws"]).astype(float),
        loc_side=df["plate_x"] * np.where(df["stand"] == "R", 1.0, -1.0),
        loc_height=(df["plate_z"] - df["sz_bot"]) / (df["sz_top"] - df["sz_bot"]),
        balls=df["balls"].astype(float), strikes=df["strikes"].astype(float),
        group=df["pitch_type"].map(v1.GROUPS).fillna("other"),
        rs=-df["delta_run_exp"]).reset_index(drop=True)
    df["loc_height"] = df["loc_height"].replace([np.inf, -np.inf], np.nan)
    by_season = df.groupby("season")[NORMALIZED]
    df[NORMALIZED] = (df[NORMALIZED] - by_season.transform("mean")) / by_season.transform("std")
    # park: this park's reading against the same pitcher's same pitch type that season
    own = ["season", "mlbam_id", "pitch_type"]
    park = [df["season"], df["home_team"]]
    for c in NORMALIZED:
        dev = df[c] - df.groupby(own)[c].transform("mean")
        df[c] = df[c] - _shrunk_mean(dev, park, PARK_PHYSICS_SHRINK).fillna(0.0)
    return add_arsenal(df)


def add_arsenal(df: pd.DataFrame) -> pd.DataFrame:
    """Gaps from the primary fastball (as version 1), release consistency, gaps to the nearest
    other pitch type, the number of pitch types and the arsenal's spread."""
    key = ["season", "mlbam_id"]
    own = key + ["pitch_type"]
    types = df.groupby(own).agg(
        n=("speed", "size"), speed=("speed", "mean"), hb=("hb", "mean"), ivb=("ivb", "mean"),
        side=("rel_side", "mean"), height=("rel_height", "mean"),
        sd_side=("rel_side", "std"), sd_height=("rel_height", "std")).reset_index()
    types["usage"] = types["n"] / types.groupby(key)["n"].transform("sum")
    types["rel_sd"] = np.sqrt(types["sd_side"] ** 2 + types["sd_height"] ** 2)

    fb = types[types["pitch_type"].isin(["FF", "SI", "FC"])].assign(
        rank=lambda t: t["pitch_type"].map({"FF": 0, "SI": 0, "FC": 1}))
    primary = (fb.sort_values(key + ["rank", "n"], ascending=[True, True, True, False])
               .drop_duplicates(key)[key + SHAPE + ["side", "height"]])
    types = types.merge(primary.add_prefix("fb_").rename(
        columns={"fb_season": "season", "fb_mlbam_id": "mlbam_id"}), on=key, how="left")
    for c in SHAPE:
        types[f"d_{c}"] = types[c] - types[f"fb_{c}"]
    types["rel_gap_fb"] = np.sqrt((types["side"] - types["fb_side"]) ** 2
                                  + (types["height"] - types["fb_height"]) ** 2)

    main = types[types["usage"] >= MIN_USAGE]
    pairs = types[own + SHAPE].merge(main[own + SHAPE], on=key, suffixes=("", "_o"))
    pairs = pairs[pairs["pitch_type"] != pairs["pitch_type_o"]]
    pairs["near_dist"] = np.sqrt(sum((pairs[c] - pairs[f"{c}_o"]) ** 2 for c in SHAPE))
    near = pairs.loc[pairs.groupby(own)["near_dist"].idxmin()]
    for c in SHAPE:
        near[f"near_d{c}"] = near[c] - near[f"{c}_o"]
    types = types.merge(near[own + ["near_dist", "near_dspeed", "near_dhb", "near_divb"]],
                        on=own, how="left")

    centre = main.groupby(key).apply(
        lambda g: pd.Series({c: np.average(g[c], weights=g["usage"]) for c in SHAPE}),
        include_groups=False).add_prefix("c_").reset_index()
    m = main.merge(centre, on=key)
    m["dist"] = np.sqrt(sum((m[c] - m[f"c_{c}"]) ** 2 for c in SHAPE))
    arsenal = m.groupby(key).apply(
        lambda g: pd.Series({"n_types": float(len(g)),
                             "spread": np.average(g["dist"], weights=g["usage"])}),
        include_groups=False).reset_index()
    types = types.merge(arsenal, on=key, how="left")

    cols = ["d_speed", "d_hb", "d_ivb", "rel_sd", "rel_gap_fb", "near_dist", "near_dspeed",
            "near_dhb", "near_divb", "n_types", "spread"]
    return df.merge(types[own + cols], on=own, how="left")


def target(df: pd.DataFrame) -> pd.Series:
    """Version 1's target less the batter's average (fitting seasons) and the park's average
    (that season), each shrunk."""
    y = v1.target(df)
    y = y - _shrunk_mean(y, df["batter"], BATTER_SHRINK).fillna(0.0)
    return y - _shrunk_mean(y, [df["season"], df["home_team"]], PARK_SHRINK).fillna(0.0)


def build(season: int) -> pd.DataFrame:
    """Version 2 grades for one season's pitchers (see version 1's `build`), saved to OUT_DIR,
    and each graded pitch (PITCH_KEEP, pitching and stuff runs saved) to PITCHES_OUT."""
    seasons = [t for t in range(season - v1.WINDOW + 1, season + 1) if t >= v1.FIRST_SEASON]
    df = prepare(load(seasons))
    score = (df["season"] == season).to_numpy()
    inputs = [c for c in INPUTS if df[c].notna().any()]     # arm angle, spin axis: 2020 on
    pred = v1.grades(df, score, inputs=inputs, y=target(df))
    out = v1.pitcher_seasons(df[score], pred)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PITCHES_OUT.mkdir(parents=True, exist_ok=True)
    df[score][PITCH_KEEP].assign(pitching=pred["pitching"].to_numpy(),
                                 stuff=pred["stuff"].to_numpy()).to_parquet(
        PITCHES_OUT / f"season={season}.parquet")
    out.to_parquet(OUT_DIR / f"season={season}.parquet")
    log.info("v2: graded %d pitchers for %d (fitted on %s)", len(out), season, seasons)
    return out


def load_grades() -> pd.DataFrame:
    return v1.load_grades(OUT_DIR)


def _versions() -> dict[str, str]:
    return json.loads(VERSIONS.read_text()) if VERSIONS.exists() else {}


def stale(season: int) -> bool:
    """Not graded, half graded (no per-pitch file) or graded by another MODEL_VERSION."""
    return (not (OUT_DIR / f"season={season}.parquet").exists()
            or not (PITCHES_OUT / f"season={season}.parquet").exists()
            or _versions().get(str(season)) != MODEL_VERSION)


def gradable() -> list[int]:
    """Seasons whose pitches are saved (savant_pitches), from version 1's FIRST_SEASON."""
    return sorted(int(p.stem.split("=")[1]) for p in PITCHES_DIR.glob("season=*.parquet")
                  if int(p.stem.split("=")[1]) >= v1.FIRST_SEASON)


def grade(seasons=None, rebuild: bool = False) -> list[int]:
    """Grade each season in `seasons` (default: every gradable one) that is stale, or all of
    them if `rebuild`; returns the seasons graded. A season needs its own pitches and those of
    the WINDOW - 1 seasons before it."""
    have = set(gradable())
    done = []
    for season in sorted(seasons or have):
        if not (rebuild or stale(season)):
            continue
        need = [t for t in range(max(v1.FIRST_SEASON, season - v1.WINDOW + 1), season + 1)]
        if not set(need) <= have:
            log.warning("v2: cannot grade %d, pitches missing for %s", season,
                        sorted(set(need) - have))
            continue
        build(season)
        versions = _versions() | {str(season): MODEL_VERSION}
        VERSIONS.write_text(json.dumps(dict(sorted(versions.items())), indent=1))
        done.append(season)
    return done
