"""Arsenal archetypes for the pitcher models (representation 2 of docs/R&D/pitcher_embedding.md).

Every pitch type a pitcher threw in a season (intermediate.int__pitch_arsenal: speed, spin and
arm-side and induced vertical break against that season's league, and the speed and break gaps
from his primary fastball) is a point. A Gaussian mixture is fitted on those points, with no
pitch-type label, so a pitch is placed by its physics whatever Savant called it; its size (up to
MAX_ARCHETYPES) is chosen by BIC from K_GRID. A pitcher-season becomes:

* mix_k: usage-weighted membership over the archetypes (sums to 1);
* q{speed,ivb,hb}_k: how far his pitches in archetype k sit from its centre in speed, vertical
  and arm-side break (league standard deviations; usage- and membership-weighted), missing when
  he throws next to nothing of it.

`features` turns the season lines into inputs by target season, as the dbt Statcast inputs do:
last season and the one before (am1_, am2_ for the mix; aq1_ for the shape), the PA-weighted
average over three seasons (amavg_, aqavg_), the change in the mix (amd_) and its size
(am_moved: half the summed absolute change, 0 the same arsenal, 1 a new one), and the mix shrunk
toward the season's league mix by SHRINK_PA of PA weighted 5/4/3 (ams_).

No look-ahead: the mixture sees pitch physics only, never outcomes, and `by_target` fits one
mixture per target season on the seasons before it, so a target season's model (trained on the
seasons before it) and its predictions describe every row with archetypes learned from earlier
pitches only. Archetype numbers mean different things for different target seasons; each target
season's model sees one mixture. Columns for archetypes a smaller mixture lacks are missing.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from bucco.config import DUCKDB_PATH

POINT = ["z_speed", "z_spin", "z_hb", "z_ivb", "d_speed", "d_hb", "d_ivb"]
QUALITY = {"speed": "z_speed", "ivb": "z_ivb", "hb": "z_hb"}
MAX_ARCHETYPES = 14
K_GRID = (4, 6, 8, 10, 12, 14)
MIN_USAGE = 0.05            # pitches the mixture is fitted on: thrown 5%+ ...
MIN_PA = 50                 # ... by pitchers with 50+ PA against
MIN_QUALITY_SHARE = 0.03    # usage x membership below which an archetype's shape is missing
SHRINK_PA = 300
SEED = 0


def load_pitches(path=DUCKDB_PATH) -> pd.DataFrame:
    with duckdb.connect(str(path), read_only=True) as con:
        return con.sql("select season, mlbam_id, pa, pitch_type, usage, "
                       + ", ".join(POINT) + " from intermediate.int__pitch_arsenal "
                       "order by season, mlbam_id, pitch_type").df()   # fixed order: the
    # mixture's initialization depends on row order


def fit_mixture(pitches: pd.DataFrame, k: int | None = None, fit_seasons=None,
                seed: int = SEED) -> GaussianMixture:
    """The mixture on `fit_seasons` (all by default) with k components, or the size in K_GRID
    with the lowest BIC if k is None."""
    pts = pitches[(pitches["usage"] >= MIN_USAGE) & (pitches["pa"] >= MIN_PA)].dropna(subset=POINT)
    if fit_seasons is not None:
        pts = pts[pts["season"].isin(set(fit_seasons))]
    x = pts[POINT].to_numpy()
    fits = [GaussianMixture(n, covariance_type="full", n_init=5, random_state=seed).fit(x)
            for n in ([k] if k else K_GRID)]
    return min(fits, key=lambda g: g.bic(x))


def season_lines(pitches: pd.DataFrame, gmm: GaussianMixture) -> pd.DataFrame:
    """One row per season and pitcher: pa, mix_k and q{measure}_k."""
    x = pitches.dropna(subset=POINT).reset_index(drop=True)
    k = gmm.n_components
    proba = gmm.predict_proba(x[POINT].to_numpy())
    key = ["season", "mlbam_id"]
    w = proba * x["usage"].to_numpy()[:, None]                  # usage x membership
    cols = {f"mix_{j}": w[:, j] for j in range(k)}
    for name, col in QUALITY.items():
        centre = gmm.means_[:, POINT.index(col)]
        dev = x[col].to_numpy()[:, None] - centre[None, :]
        cols |= {f"_wq{name}_{j}": w[:, j] * dev[:, j] for j in range(k)}
    parts = pd.concat([x[key], pd.DataFrame(cols)], axis=1).groupby(key).sum()
    mix = parts[[f"mix_{j}" for j in range(k)]]
    out = mix.div(mix.sum(axis=1), axis=0)
    for name in QUALITY:
        for j in range(k):
            share = parts[f"mix_{j}"]
            out[f"q{name}_{j}"] = (parts[f"_wq{name}_{j}"] / share).where(
                share >= MIN_QUALITY_SHARE)
    pa = pitches.groupby(key)["pa"].max()
    return out.join(pa).reset_index()


def features(lines: pd.DataFrame) -> pd.DataFrame:
    """Inputs by target season (see the module docstring) from `season_lines`."""
    lines = lines.reindex(columns=["season", "mlbam_id", "pa", *_line_columns()])
    mix = [f"mix_{j}" for j in range(MAX_ARCHETYPES)]
    qual = [f"q{n}_{j}" for n in QUALITY for j in range(MAX_ARCHETYPES)]
    league = lines.groupby("season").apply(
        lambda g: pd.Series(np.average(g[mix], axis=0, weights=g["pa"]), index=mix),
        include_groups=False)
    by = lines.set_index(["season", "mlbam_id"])
    spine = pd.concat([lines[["season", "mlbam_id"]].assign(season=lines["season"] + k)
                       for k in (1, 2, 3)]).drop_duplicates().reset_index(drop=True)
    lag = {}
    for k in (1, 2, 3):
        idx = pd.MultiIndex.from_arrays([spine["season"] - k, spine["mlbam_id"]])
        lag[k] = by.reindex(idx).reset_index(drop=True)
    out = {}
    pa = {k: lag[k]["pa"].fillna(0.0) for k in (1, 2, 3)}
    tot = pa[1] + pa[2] + pa[3]
    for c in mix:
        out[f"am1_{c}"] = lag[1][c]
        out[f"am2_{c}"] = lag[2][c]
        out[f"amavg_{c}"] = sum(lag[k][c].fillna(0.0) * pa[k] for k in (1, 2, 3)) \
            / tot.where(tot > 0)
        out[f"amd_{c}"] = lag[1][c] - lag[2][c]
    change = pd.DataFrame({c: lag[1][c] - lag[2][c] for c in mix})
    out["am_moved"] = 0.5 * change.abs().sum(axis=1, min_count=1)   # archetypes it has
    # shrunk toward the league mix of the latest season he has, 5/4/3 by PA
    ws = {1: 1.25, 2: 1.0, 3: 0.75}
    wpa = {k: ws[k] * pa[k] for k in (1, 2, 3)}
    den = wpa[1] + wpa[2] + wpa[3] + SHRINK_PA
    for c in mix:
        lg = {k: league[c].reindex(spine["season"] - k).to_numpy() for k in (1, 2, 3)}
        dev = sum(np.nan_to_num((lag[k][c] - lg[k]).to_numpy()) * wpa[k] for k in (1, 2, 3))
        latest = np.where(~np.isnan(lg[1]), lg[1], np.where(~np.isnan(lg[2]), lg[2], lg[3]))
        out[f"ams_{c}"] = np.where(tot > 0, dev / den + latest, np.nan)
    for c in qual:
        out[f"aq1_{c}"] = lag[1][c]
        num = sum((lag[k][c] * pa[k]).fillna(0.0) for k in (1, 2, 3))
        has = sum(pa[k].where(lag[k][c].notna(), 0.0) for k in (1, 2, 3))
        out[f"aqavg_{c}"] = num / has.where(has > 0)
    return pd.concat([spine, pd.DataFrame(out)], axis=1)


def _line_columns() -> list[str]:
    return ([f"mix_{j}" for j in range(MAX_ARCHETYPES)]
            + [f"q{n}_{j}" for n in QUALITY for j in range(MAX_ARCHETYPES)])


def feature_names(k: int = MAX_ARCHETYPES) -> list[str]:
    mix = [f"mix_{j}" for j in range(k)]
    qual = [f"q{n}_{j}" for n in QUALITY for j in range(k)]
    return ([f"{p}_{c}" for p in ("am1", "am2", "amavg", "amd", "ams") for c in mix]
            + ["am_moved"] + [f"{p}_{c}" for p in ("aq1", "aqavg") for c in qual])


def by_target(targets, path=DUCKDB_PATH) -> dict[int, pd.DataFrame]:
    """target season -> season, mlbam_id and `feature_names()` for every target season, from a
    mixture fitted on the seasons before that target (empty before any arsenal season). Each
    frame's .attrs["mixture"] is its mixture."""
    pitches = load_pitches(path)
    out = {}
    for t in targets:
        seasons = sorted(s for s in pitches["season"].unique() if s < t)
        if not seasons:
            out[t] = pd.DataFrame({"season": pd.Series(dtype="int64"),
                                   "mlbam_id": pd.Series(dtype="int64"),
                                   **{c: pd.Series(dtype="float64") for c in feature_names()}})
            continue
        gmm = fit_mixture(pitches, fit_seasons=seasons)
        f = features(season_lines(pitches[pitches["season"] < t], gmm))
        f.attrs["mixture"] = gmm
        out[t] = f[f["season"] <= t]
    return out
