"""Pitch value from its parts (docs/R&D/stuff_models.md, "Predict the parts of a pitch's value").
Its grades replace the raw Statcast inputs in the production pitcher rate model (FEATURES,
`features`; adopted 2026-12-06).

Pitch value version 2 maps each pitch straight to its run value, which is mostly noise: the
outcome turns on whether the pitch is swung at, missed, taken for a strike, fouled or put in
play, and how hard. Here each part gets its own model, on version 2's inputs (physics, arsenal,
location, count; pitch_value_v2.prepare), and the parts are recombined into an expected value:

* swing: P(swing) over every pitch;
* whiff: P(whiff | swing) (swinging strikes and foul tips);
* called: P(called strike | take) (balls, blocked balls and hit batters are not strikes);
* foul: P(foul | contact);
* quality: the expected runs saved of a ball in play, given that it is in play: the mean runs
  saved of batted balls with its exit speed and launch angle (pitch_value.target's bins),
  less the mean of all balls in play.

Each outcome's value is its count's mean runs saved that season (VALUES: ball, called strike,
whiff, foul, in play), so

    E = sw * (wh * V_whiff + (1 - wh) * (fo * V_foul + (1 - fo) * (V_play + q)))
        + (1 - sw) * (cs * V_called + (1 - cs) * V_ball)

less its count's mean (count-neutral, as version 1's target). Bunts, pitchouts and automatic
balls and strikes are left out.

Fitting as version 1 (pitch_value.grades): season s is graded by models fitted on seasons s - 2
to s, out of fold by pitcher, each fold's models fitted on up to MAX_FIT pitches. Each pitch gets
E at its location (pitching) and averaged over DRAWS league locations for its pitch group and
count (stuff), and the parts' stuff values (sw, wh as whiffs per pitch, cs as called strikes per
pitch, q). Saved per pitch to OUT_DIR / pitches and per pitcher-season to OUT_DIR.

Rate inputs for target season t (`features`; pitch-weighted, centered on each season): for the
recombined stuff and pitching values and the parts, last graded season's grade shrunk by SHRINK
pitches (ppl_*) and the pitch-weighted average of the last three graded seasons shrunk the same
(ppa_*), with pitches graded (ppl_n, ppa_n). 2020 has no grades (2021 reads 2019).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from bucco.config import GRADES_DIR
from bucco.models.ml import pitch_value as v1
from bucco.models.ml import pitch_value_v2 as v2

log = logging.getLogger(__name__)

OUT_DIR = GRADES_DIR / "pitch_parts"
PITCHES_OUT = OUT_DIR / "pitches"
MAX_FIT = 400_000
GRADES = ("pitching", "stuff", "sw", "wh", "cs", "q")
SHRINK = 300.0                  # pitches
FIRST_TARGET = 2016             # grades start in 2015
FEATURES = ([f"ppl_{c}" for c in GRADES] + ["ppl_n"] + [f"ppa_{c}" for c in GRADES]
            + ["ppa_n"])
DRAWS = 4
SWINGS = {"foul", "foul_tip", "hit_into_play", "swinging_strike", "swinging_strike_blocked"}
WHIFFS = {"foul_tip", "swinging_strike", "swinging_strike_blocked"}
TAKES = {"ball", "blocked_ball", "called_strike", "hit_by_pitch"}
CLASSES = ("ball", "called", "whiff", "foul", "play")
PARTS = ("sw", "wh", "cs", "fo", "q")


def outcomes(df: pd.DataFrame) -> pd.DataFrame:
    """Usable pitches with their outcome class and the parts' targets."""
    d = df["description"]
    df = df[d.isin(SWINGS | TAKES)].copy()
    d = df["description"]
    df["cls"] = np.select([d.isin(WHIFFS), d == "foul", d == "hit_into_play",
                           d == "called_strike"], ["whiff", "foul", "play", "called"], "ball")
    df["is_sw"] = d.isin(SWINGS).astype(int)
    df["is_wh"] = (df["cls"] == "whiff").astype(int)
    df["is_cs"] = (df["cls"] == "called").astype(int)
    df["is_fo"] = (df["cls"] == "foul").astype(int)
    play = (df["cls"] == "play") & df["launch_speed"].notna() & df["launch_angle"].notna()
    bins = [df["launch_speed"] // 3, df["launch_angle"] // 4]
    qv = df.loc[play, "rs"].groupby([b[play] for b in bins]).transform("mean")
    df["qv"] = np.nan
    df.loc[play, "qv"] = qv - df.loc[play, "rs"].mean()
    return df


def values(df: pd.DataFrame) -> pd.DataFrame:
    """Mean runs saved by season, count and outcome class (wide: one column per class)."""
    v = df.groupby(["season", "balls", "strikes", "cls"])["rs"].mean().unstack("cls")
    return v.reindex(columns=list(CLASSES)).reset_index()


def expected(p: np.ndarray, v: np.ndarray) -> np.ndarray:
    """E from parts p (n x 5: sw, wh, cs, fo, q) and values v (n x 5: CLASSES)."""
    sw, wh, cs, fo, q = p.T
    ball, called, whiff, foul, play = v.T
    return (sw * (wh * whiff + (1 - wh) * (fo * foul + (1 - fo) * (play + q)))
            + (1 - sw) * (cs * called + (1 - cs) * ball))


def _fit(x, y, rows, rng, classify: bool):
    rows = rows if len(rows) <= MAX_FIT else rng.choice(rows, MAX_FIT, replace=False)
    m = (HistGradientBoostingClassifier if classify else HistGradientBoostingRegressor)(
        random_state=v1.SEED, **v1.PARAMS)
    return m.fit(x[rows], y[rows])


def grades(df: pd.DataFrame, score: np.ndarray, inputs: list[str]) -> pd.DataFrame:
    """Per scored pitch: E at its location (pitching) and over league locations (stuff), and
    the parts over league locations (sw, wh, cs per pitch; q per ball in play)."""
    x = df[inputs].to_numpy()
    cols = [inputs.index(c) for c in v1.LOCATION]
    targets = {"sw": df["is_sw"].to_numpy(), "wh": df["is_wh"].to_numpy(),
               "cs": df["is_cs"].to_numpy(), "fo": df["is_fo"].to_numpy(),
               "q": df["qv"].to_numpy()}
    among = {"sw": np.ones(len(df), bool), "wh": df["is_sw"].to_numpy() == 1,
             "cs": df["is_sw"].to_numpy() == 0,
             "fo": (df["is_sw"].to_numpy() == 1) & (df["is_wh"].to_numpy() == 0),
             "q": df["qv"].notna().to_numpy()}
    v = df[["season", "balls", "strikes"]].merge(values(df), how="left")[list(CLASSES)] \
        .to_numpy()
    scored = np.flatnonzero(score)
    draws = v1.league_locations(df.iloc[scored], DRAWS)
    pos = np.full(len(df), -1)
    pos[scored] = np.arange(len(scored))
    out = np.full((len(scored), 2 + 4), np.nan)
    rng = np.random.default_rng(v1.SEED)
    for k, (fit, test) in enumerate(GroupKFold(v1.FOLDS).split(x, groups=df["mlbam_id"]), 1):
        test = test[score[test]]
        models = {n: _fit(x, targets[n], fit[among[n][fit]], rng, n != "q") for n in PARTS}

        def parts(xx, models=models):
            return np.column_stack([models[n].predict_proba(xx)[:, 1] if n != "q"
                                    else models[n].predict(xx) for n in PARTS])

        rows = pos[test]
        out[rows, 0] = expected(parts(x[test]), v[test])
        moved = x[test].copy()
        acc = np.zeros((len(test), len(PARTS)))
        st = np.zeros(len(test))
        for loc in draws:
            moved[:, cols] = loc[rows]
            p = parts(moved)
            acc += p
            st += expected(p, v[test])
        acc /= len(draws)
        out[rows, 1] = st / len(draws)
        out[rows, 2] = acc[:, 0]                      # swings per pitch
        out[rows, 3] = acc[:, 0] * acc[:, 1]          # whiffs per pitch
        out[rows, 4] = (1 - acc[:, 0]) * acc[:, 2]    # called strikes per pitch
        out[rows, 5] = acc[:, 4]                      # contact quality
        log.info("parts: fold %d of %d", k, v1.FOLDS)
    o = pd.DataFrame(out, index=df.index[scored],
                     columns=["pitching", "stuff", "sw", "wh", "cs", "q"])
    count = df.loc[score, ["balls", "strikes"]].astype(str).agg("-".join, axis=1)
    for c in ("pitching", "stuff"):                   # count-neutral
        o[c] = o[c] - o[c].groupby(count.to_numpy()).transform("mean")
    return o


def build(season: int) -> pd.DataFrame:
    """Grades for one season's pitchers (models fitted on it and the two before), saved."""
    seasons = [t for t in range(season - v1.WINDOW + 1, season + 1) if t >= v1.FIRST_SEASON]
    raw = pd.concat([pd.read_parquet(v2.PITCHES_DIR / f"season={s}.parquet",
                                     columns=[*v2.COLUMNS, "description"]) for s in seasons],
                    ignore_index=True)
    df = outcomes(v2.prepare(raw)).reset_index(drop=True)
    score = (df["season"] == season).to_numpy()
    inputs = [c for c in v2.INPUTS if df[c].notna().any()]
    g = grades(df, score, inputs)
    p = df.loc[score, v2.PITCH_KEEP].join(g)
    PITCHES_OUT.mkdir(parents=True, exist_ok=True)
    p.to_parquet(PITCHES_OUT / f"season={season}.parquet")
    key = ["season", "mlbam_id"]
    out = p.groupby(key).agg(n=("stuff", "size"), pitching=("pitching", "mean"),
                             stuff=("stuff", "mean"), sw=("sw", "mean"), wh=("wh", "mean"),
                             cs=("cs", "mean"), q=("q", "mean")).reset_index()
    for c in ("pitching", "stuff"):
        out[c] *= 100                                  # runs saved per 100 pitches
    out.to_parquet(OUT_DIR / f"season={season}.parquet")
    log.info("parts: graded %d pitchers for %d (fitted on %s)", len(out), season, seasons)
    return out


def load_grades() -> pd.DataFrame:
    return pd.concat([pd.read_parquet(f) for f in sorted(OUT_DIR.glob("season=*.parquet"))],
                     ignore_index=True)


def grade() -> list[int]:
    """Grade every season with pitches (and the two before it, as available) that has no
    grades yet; returns the seasons graded. 2020 is skipped (shortened)."""
    have = {int(f.stem.split("=")[1]) for f in OUT_DIR.glob("season=*.parquet")}
    done = []
    for season in v2.gradable():
        if season in have or season == 2020 or season < v1.FIRST_SEASON:
            continue
        build(season)
        done.append(season)
    return done


def features() -> pd.DataFrame:
    """season (target), mlbam_id and FEATURES, for every target season from FIRST_TARGET to the
    season after the last graded one."""
    g = load_grades()
    for c in GRADES:
        g[c] = g[c] - (g[c] * g["n"]).groupby(g["season"]).transform("sum") \
            / g["n"].groupby(g["season"]).transform("sum")
    graded = sorted(g["season"].unique())
    by = g.set_index(["season", "mlbam_id"])
    rows = []
    for t in range(FIRST_TARGET, max(graded) + 2):
        prior = [s for s in graded if s < t][-3:]
        if not prior:
            continue
        last = by.loc[prior[-1]]
        f = pd.DataFrame(index=last.index)
        for c in GRADES:
            f[f"ppl_{c}"] = last[c] * last["n"] / (last["n"] + SHRINK)
        f["ppl_n"] = last["n"]
        three = g[g["season"].isin(prior)]
        n3 = three.groupby("mlbam_id")["n"].sum()
        for c in GRADES:
            s3 = (three[c] * three["n"]).groupby(three["mlbam_id"]).sum()
            f = f.join((s3 / (n3 + SHRINK)).rename(f"ppa_{c}"), how="outer")
        f = f.join(n3.rename("ppa_n"), how="outer")
        rows.append(f.reset_index().assign(season=t))
    return pd.concat(rows, ignore_index=True)[["season", "mlbam_id", *FEATURES]]
