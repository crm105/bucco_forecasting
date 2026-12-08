"""Pitch sequencing in the pitch-parts model: stuff, location and sequencing grades from one model
(docs/R&D/pitch_sequencing.md).

The pitch-parts model (bucco.models.ml.pitch_parts) grades each pitch alone: its physics, arsenal,
location and count. Here its five part models also see the pitch's setup in the plate appearance
(SEQUENCE, from `sequence`): how it differs from the pitch before it in speed, movement and
location, how far apart the two are at the batter's decision point (TUNNEL_S seconds before the
plate) and at the plate, how far apart their release points are, the previous pitch's group and
whether it is the same type, the pitch's number in the plate appearance and how many of its type
the batter has already seen. A first pitch, or one that follows another pitcher's, has no
previous pitch (missing). Only the pitcher's own choices enter, never an earlier outcome: the
count is the only memory of those, as before.

Each graded pitch is valued four ways (expected runs saved from the recombined parts,
count-neutral, as pitch_parts):
* pitching: as thrown (physics, location, setup);
* no_seq: its setup replaced by those of league pitches of the same group and count (DRAWS draws
  averaged);
* stuff: its location and setup replaced together, by those of the same league pitches;
* own_order: its previous pitch replaced by one of the same pitcher's pitches that season, to a
  batter on the same side, thrown at the previous pitch's count (`own_donors`), and the setup
  recomputed against it (`setup`): his own arsenal and his pitch mix by count, in random order.

Grades: stuff; location = no_seq - stuff; sequencing = pitching - no_seq (his setups against the
league's typical setups for that pitch, which credits what his arsenal makes possible, like a
large speed gap, as well as his choices); ordering = pitching - own_order (his pairings against
random pairings of his own pitches: the choice of what to throw when, net of his arsenal and
mix). stuff + location + sequencing = pitching. League setups are drawn as a whole (they are
relative to the pitch: differences from the previous one), so a drawn setup is a previous pitch
placed the same way relative to this one.

`build(season, sequence=False)` grades with the pitch-parts inputs alone (BASELINE_DIR), the
comparison for the pitch-level error; then no_seq = own_order = pitching.

Fitting as pitch_parts: season s graded by models fitted on seasons s - 2 to s, out of fold by
pitcher (each fold's models on up to pitch_parts.MAX_FIT pitches). Per pitch (PITCHES_OUT) the
four values, the parts at league locations and setups, and the part probabilities as thrown
(p_sw, p_wh, p_cs, p_fo, p_q) with the outcome (cls, qv) for scoring; per pitcher-season (OUT_DIR)
the grades per 100 pitches and the parts. Rate inputs by target season (`features`) as
pitch_parts.features: last graded season's grade and the three-season average, each shrunk by
pitch_parts.SHRINK pitches, centered on each season.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from bucco.config import GRADES_DIR
from bucco.models.ml import pitch_parts as pp
from bucco.models.ml import pitch_value as v1
from bucco.models.ml import pitch_value_v2 as v2

log = logging.getLogger(__name__)

OUT_DIR = GRADES_DIR / "pitch_sequence"
PITCHES_OUT = OUT_DIR / "pitches"
BASELINE_DIR = OUT_DIR / "baseline"         # graded without the setup inputs
TUNNEL_S = 0.17         # seconds before the plate: about where a batter must decide (~24 feet)
SETUP = ["prev_fb", "prev_brk", "prev_off", "prev_same", "prev_dspeed", "prev_dhb", "prev_divb",
         "prev_dside", "prev_dheight", "prev_tunnel", "prev_plate", "prev_release"]
SEQUENCE = ["seq_n", "seq_seen", *SETUP]
INPUTS = [*v2.INPUTS, *SEQUENCE]
# each pitch's own shape, to set up a pitch from any other (`setup`): speed (mph), arm-side and
# vertical movement (inches), plate side (feet, by the batter's side) and height (zone share),
# plate, decision-point and release positions (feet), group and type codes
SHAPE = ["a_speed", "a_hb", "a_ivb", "a_side", "a_height", "a_px", "a_pz", "a_tx", "a_tz",
         "a_rx", "a_rz", "a_group", "a_type"]
PREV_COUNT = ["prev_balls", "prev_strikes"]     # the count the previous pitch was thrown in
GROUP_CODE = {g: float(i) for i, g in enumerate(v1.PITCH_GROUPS)}
VALUES = ("pitching", "no_seq", "stuff", "own_order")
PARTS_AT = ("p_sw", "p_wh", "p_cs", "p_fo", "p_q")          # part probabilities as thrown
GRADES = ("pitching", "stuff", "location", "sequencing", "ordering", "sw", "wh", "cs", "q")
FEATURES = ([f"seql_{c}" for c in GRADES] + ["seql_n"] + [f"seqa_{c}" for c in GRADES]
            + ["seqa_n"])
SEQ_FEATURES = ["seql_sequencing", "seqa_sequencing", "seql_ordering", "seqa_ordering"]
RAW = ["game_pk", "at_bat_number", "pitch_number", "pitcher", "pitch_type", "release_speed",
       "pfx_x", "pfx_z", "p_throws", "stand", "plate_x", "plate_z", "sz_top", "sz_bot", "vx0",
       "vy0", "vz0", "ax", "ay", "az", "release_pos_x", "release_pos_z", "balls", "strikes"]
KEEP = [*v2.PITCH_KEEP, "balls", "strikes", "cls", "qv"]
OUTCOME = ["cls", "rs", "qv", "is_sw", "is_wh", "is_cs", "is_fo"]


def tunnel_position(df: pd.DataFrame, tau: float = TUNNEL_S) -> tuple[pd.Series, pd.Series]:
    """Ball position (x, z, feet, catcher's view) `tau` seconds before it reaches the front of
    the plate, from Statcast's trajectory (velocity and acceleration at 50 feet) run back from
    its plate position."""
    vy = -np.sqrt(df["vy0"] ** 2 - 2 * df["ay"] * (v2.START_Y - v2.PLATE_Y))
    t = (vy - df["vy0"]) / df["ay"]
    vx = df["vx0"] + df["ax"] * t
    vz = df["vz0"] + df["az"] * t
    return (df["plate_x"] - vx * tau + 0.5 * df["ax"] * tau ** 2,
            df["plate_z"] - vz * tau + 0.5 * df["az"] * tau ** 2)


def shape(d: pd.DataFrame) -> pd.DataFrame:
    """SHAPE of each pitch in `d` (RAW columns; same index). Movement is mirrored so arm side is
    positive, plate side so inside is negative; the type code is the pitch type's position in
    `d` (missing types missing)."""
    arm = np.where(d["p_throws"] == "R", -1.0, 1.0)
    tx, tz = tunnel_position(d)
    height = (d["plate_z"] - d["sz_bot"]) / (d["sz_top"] - d["sz_bot"])
    code = pd.Series(pd.factorize(d["pitch_type"])[0], index=d.index).astype(float)
    return pd.DataFrame({
        "a_speed": d["release_speed"], "a_hb": d["pfx_x"] * 12 * arm, "a_ivb": d["pfx_z"] * 12,
        "a_side": d["plate_x"] * np.where(d["stand"] == "R", 1.0, -1.0),
        "a_height": height.replace([np.inf, -np.inf], np.nan),
        "a_px": d["plate_x"], "a_pz": d["plate_z"], "a_tx": tx, "a_tz": tz,
        "a_rx": d["release_pos_x"], "a_rz": d["release_pos_z"],
        "a_group": d["pitch_type"].map(v1.GROUPS).map(GROUP_CODE),
        "a_type": code.where(code >= 0)}, index=d.index)[SHAPE].astype(float)


def setup(cur: np.ndarray, prev: np.ndarray) -> np.ndarray:
    """SETUP (columns in that order) of pitches with shapes `cur` after pitches with shapes
    `prev` (rows aligned; SHAPE columns): this pitch minus the previous one in speed, movement,
    plate side and height; distances (inches) at the decision point, at the plate and at release;
    the previous pitch's group and whether it is the same type."""
    c = {k: cur[:, i] for i, k in enumerate(SHAPE)}
    p = {k: prev[:, i] for i, k in enumerate(SHAPE)}

    def known(flag, *cols):
        return np.where(np.any([np.isnan(v) for v in cols], axis=0), np.nan, flag.astype(float))

    out = [known(p["a_group"] == g, p["a_group"]) for g in GROUP_CODE.values()]
    out.append(known(p["a_type"] == c["a_type"], p["a_type"], c["a_type"]))
    out += [c[k] - p[k] for k in ("a_speed", "a_hb", "a_ivb", "a_side", "a_height")]
    out += [np.hypot(c[a] - p[a], c[b] - p[b]) * 12
            for a, b in (("a_tx", "a_tz"), ("a_px", "a_pz"), ("a_rx", "a_rz"))]
    return np.column_stack(out)


def sequence(raw: pd.DataFrame) -> pd.DataFrame:
    """For every pitch in `raw` (RAW columns; same index): SEQUENCE, its setup in the plate
    appearance (missing where no previous pitch by the same pitcher in the plate appearance),
    its SHAPE, and PREV_COUNT, the count of that previous pitch."""
    d = raw[RAW].sort_values(["game_pk", "at_bat_number", "pitch_number"])
    a = shape(d)
    pa = [d["game_pk"], d["at_bat_number"]]
    prev = a.groupby(pa, sort=False).shift(1)
    pc = d[["pitcher", "balls", "strikes"]].groupby(pa, sort=False).shift(1)
    has = (pc["pitcher"] == d["pitcher"]).to_numpy()
    s = pd.DataFrame(setup(a.to_numpy(), prev.to_numpy()), index=d.index, columns=SETUP)
    s.loc[~has, SETUP] = np.nan
    s["seq_n"] = (d["pitch_number"] - 1).astype(float)
    s["seq_seen"] = d.groupby([*pa, d["pitch_type"].fillna("")], sort=False).cumcount() \
        .astype(float)
    for c in ("balls", "strikes"):
        s[f"prev_{c}"] = pc[c].where(has).astype(float)
    return pd.concat([s[[*SEQUENCE, *PREV_COUNT]], a], axis=1).reindex(raw.index)


def prepare(seasons) -> pd.DataFrame:
    """Usable pitches of `seasons` with version 2's inputs, their outcome (pitch_parts.outcomes),
    SEQUENCE, SHAPE and PREV_COUNT (computed on every pitch, so a pitch left out still sets up
    the next), and only the other columns grading needs."""
    raw = pd.concat([pd.read_parquet(v2.PITCHES_DIR / f"season={s}.parquet",
                                     columns=[*v2.COLUMNS, "description"]) for s in seasons],
                    ignore_index=True)
    seq = sequence(raw)
    raw["rid"] = np.arange(len(raw))
    df = pp.outcomes(v2.prepare(raw)).reset_index(drop=True)
    del raw
    keep = list(dict.fromkeys([*KEEP, *v2.INPUTS, *OUTCOME, "stand", "rid"]))
    df = df[keep].join(seq, on="rid").drop(columns="rid")
    for c in ("pitch_type", "group", "cls", "stand"):       # memory: a season is ~700,000 rows
        df[c] = df[c].astype("category")
    return df


def own_donors(df: pd.DataFrame, draws: int, seed: int) -> list[np.ndarray]:
    """`draws` arrays, one position per row of `df`: for a pitch with a previous pitch
    (PREV_COUNT known), one of the same pitcher's pitches in `df` to a batter on the same side
    thrown at the previous pitch's count (with replacement); -1 for the others."""
    rng = np.random.default_rng(seed)
    at = df.groupby(["mlbam_id", "stand", "balls", "strikes"], observed=True).indices
    want = df.groupby(["mlbam_id", "stand", *PREV_COUNT], observed=True, dropna=True).indices
    out = []
    for _ in range(draws):
        pick = np.full(len(df), -1, dtype=np.int64)
        for k, idx in want.items():
            pool = at.get(k)
            if pool is not None:
                pick[idx] = rng.choice(pool, size=len(idx))
        out.append(pick)
    return out


def donors(df: pd.DataFrame, by: list[str], draws: int, seed: int) -> list[np.ndarray]:
    """`draws` arrays, one position per row of `df`: a row drawn (with replacement) from the rows
    sharing its values of `by`."""
    rng = np.random.default_rng(seed)
    strata = df.groupby(by, observed=True).indices
    out = []
    for _ in range(draws):
        pick = np.empty(len(df), dtype=np.int64)
        for idx in strata.values():
            pick[idx] = rng.choice(idx, size=len(idx))
        out.append(pick)
    return out


def grades(df: pd.DataFrame, score: np.ndarray, inputs: list[str],
           draws: int = pp.DRAWS) -> pd.DataFrame:
    """Per scored pitch: VALUES (count-neutral expected runs saved), the parts at league
    locations and setups (sw, wh and cs per pitch, q), and the part probabilities as thrown
    (PARTS_AT). Without SEQUENCE in `inputs`, no_seq and own_order equal pitching."""
    x = df[inputs].to_numpy(dtype=np.float32)      # memory; the models fit in float64
    loc = [inputs.index(c) for c in v1.LOCATION]
    seq = [inputs.index(c) for c in SEQUENCE if c in inputs]
    targets = {"sw": df["is_sw"].to_numpy(), "wh": df["is_wh"].to_numpy(),
               "cs": df["is_cs"].to_numpy(), "fo": df["is_fo"].to_numpy(),
               "q": df["qv"].to_numpy()}
    sw = df["is_sw"].to_numpy() == 1
    among = {"sw": np.ones(len(df), bool), "wh": sw, "cs": ~sw,
             "fo": sw & (df["is_wh"].to_numpy() == 0), "q": df["qv"].notna().to_numpy()}
    v = df[["season", "balls", "strikes"]].merge(pp.values(df), how="left")[list(pp.CLASSES)] \
        .to_numpy()
    scored = np.flatnonzero(score)
    sub = df.iloc[scored]
    league = donors(sub, ["group", "balls", "strikes"], draws, v1.SEED)
    own = own_donors(sub, draws, v1.SEED + 1) if seq else None
    shapes = sub[SHAPE].to_numpy()
    set_in = [inputs.index(c) for c in SETUP if c in inputs]
    set_out = [SETUP.index(c) for c in SETUP if c in inputs]
    pos = np.full(len(df), -1)
    pos[scored] = np.arange(len(scored))
    cols = [*VALUES, "sw", "wh", "cs", "q", *PARTS_AT]
    out = np.full((len(scored), len(cols)), np.nan)
    xs = x[scored]
    rng = np.random.default_rng(v1.SEED)
    for k, (fit, test) in enumerate(GroupKFold(v1.FOLDS).split(x, groups=df["mlbam_id"]), 1):
        test = test[score[test]]
        models = {n: pp._fit(x, targets[n], fit[among[n][fit]], rng, n != "q") for n in pp.PARTS}

        def parts(xx, models=models):
            return np.column_stack([models[n].predict_proba(xx)[:, 1] if n != "q"
                                    else models[n].predict(xx) for n in pp.PARTS])

        rows = pos[test]
        xt, vt = x[test], v[test]
        p = parts(xt)
        out[rows, 0] = pp.expected(p, vt)
        out[rows, len(VALUES) + 4:] = p
        no_seq = np.zeros(len(test))
        stuff = np.zeros(len(test))
        acc = np.zeros((len(test), len(pp.PARTS)))
        for d in league:
            donor = xs[d[rows]]
            if seq:
                moved = xt.copy()
                moved[:, seq] = donor[:, seq]
                no_seq += pp.expected(parts(moved), vt)
            moved = xt.copy()
            moved[:, loc] = donor[:, loc]
            moved[:, seq] = donor[:, seq]
            ps = parts(moved)
            acc += ps
            stuff += pp.expected(ps, vt)
        out[rows, 1] = no_seq / draws if seq else out[rows, 0]
        out[rows, 2] = stuff / draws
        if seq:
            mine = np.zeros(len(test))
            for d in own:
                moved = xt.copy()
                j = d[rows]
                ok = np.flatnonzero(j >= 0)
                new = setup(shapes[rows[ok]], shapes[j[ok]])
                moved[np.ix_(ok, set_in)] = new[:, set_out]
                mine += pp.expected(parts(moved), vt)
            out[rows, 3] = mine / draws
        else:
            out[rows, 3] = out[rows, 0]
        acc /= draws
        out[rows, 4] = acc[:, 0]                      # swings per pitch
        out[rows, 5] = acc[:, 0] * acc[:, 1]          # whiffs per pitch
        out[rows, 6] = (1 - acc[:, 0]) * acc[:, 2]    # called strikes per pitch
        out[rows, 7] = acc[:, 4]                      # contact quality
        log.info("sequence: fold %d of %d", k, v1.FOLDS)
    o = pd.DataFrame(out, index=df.index[scored], columns=cols)
    count = sub[["balls", "strikes"]].astype(str).agg("-".join, axis=1).to_numpy()
    for c in VALUES:                                  # count-neutral
        o[c] = o[c] - o[c].groupby(count).transform("mean")
    return o


def pitcher_seasons(p: pd.DataFrame) -> pd.DataFrame:
    """Grades per pitcher-season from graded pitches (VALUES and the league-location parts):
    pitches, runs saved per 100 pitches (pitching, stuff, location, sequencing, ordering) and
    the parts' means."""
    key = ["season", "mlbam_id"]
    out = p.groupby(key).agg(n=("pitching", "size"),
                             **{c: (c, "mean") for c in (*VALUES, "sw", "wh", "cs", "q")})
    out["location"] = out["no_seq"] - out["stuff"]
    out["sequencing"] = out["pitching"] - out["no_seq"]
    out["ordering"] = out["pitching"] - out["own_order"]
    for c in ("pitching", "stuff", "location", "sequencing", "ordering"):
        out[c] *= 100
    return out[["n", *GRADES]].reset_index()


def build(season: int, sequence: bool = True) -> pd.DataFrame:
    """Grade one season (models fitted on it and the two before it); saved per pitch and per
    pitcher-season to OUT_DIR, or BASELINE_DIR without the setup inputs."""
    seasons = [t for t in range(season - v1.WINDOW + 1, season + 1) if t >= v1.FIRST_SEASON]
    df = prepare(seasons)
    score = (df["season"] == season).to_numpy()
    want = INPUTS if sequence else v2.INPUTS
    inputs = [c for c in want if df[c].notna().any()]
    g = grades(df, score, inputs)
    p = df.loc[score, KEEP].join(g)
    base = OUT_DIR if sequence else BASELINE_DIR
    (base / "pitches").mkdir(parents=True, exist_ok=True)
    p.to_parquet(base / "pitches" / f"season={season}.parquet")
    out = pitcher_seasons(p)
    out.to_parquet(base / f"season={season}.parquet")
    log.info("sequence: graded %d pitchers for %d (fitted on %s, %d inputs)", len(out), season,
             seasons, len(inputs))
    return out


def load_grades(base=OUT_DIR) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(f) for f in sorted(base.glob("season=*.parquet"))],
                     ignore_index=True)


def load_pitches(season: int, base=OUT_DIR) -> pd.DataFrame:
    return pd.read_parquet(base / "pitches" / f"season={season}.parquet")


def features(g: pd.DataFrame | None = None) -> pd.DataFrame:
    """season (target), mlbam_id and FEATURES for every target season from
    pitch_parts.FIRST_TARGET to the season after the last graded one (as pitch_parts.features)."""
    g = load_grades() if g is None else g.copy()
    for c in GRADES:
        g[c] = g[c] - (g[c] * g["n"]).groupby(g["season"]).transform("sum") \
            / g["n"].groupby(g["season"]).transform("sum")
    graded = sorted(g["season"].unique())
    by = g.set_index(["season", "mlbam_id"])
    rows = []
    for t in range(pp.FIRST_TARGET, max(graded) + 2):
        prior = [s for s in graded if s < t][-3:]
        if not prior:
            continue
        last = by.loc[prior[-1]]
        f = pd.DataFrame(index=last.index)
        for c in GRADES:
            f[f"seql_{c}"] = last[c] * last["n"] / (last["n"] + pp.SHRINK)
        f["seql_n"] = last["n"]
        three = g[g["season"].isin(prior)]
        n3 = three.groupby("mlbam_id")["n"].sum()
        for c in GRADES:
            s3 = (three[c] * three["n"]).groupby(three["mlbam_id"]).sum()
            f = f.join((s3 / (n3 + pp.SHRINK)).rename(f"seqa_{c}"), how="outer")
        f = f.join(n3.rename("seqa_n"), how="outer")
        rows.append(f.reset_index().assign(season=t))
    return pd.concat(rows, ignore_index=True)[["season", "mlbam_id", *FEATURES]]
