"""Learned positions: where each rostered hitter will play next season.

For every hitter on an Opening Day 40-man roster who played in the majors in one of the three
seasons before, a tree classifier (`core.walk_forward_proba`, fitted walk-forward and tuned on
log loss per target season) gives his share of next season's games at each of POSITIONS (C, 1B,
2B, 3B, SS, LF, CF, RF, DH). It is fitted on one row per player and position he played, weighted
by his games there, so the class probabilities are expected shares of his games.

Inputs: his share of games at each position and his games in each of the three seasons before
(marts.player_position_games), age, Marcel's positional adjustment and Statcast fielding per 600
PA (`fielding.history`, from 2016; unknown before), last season's sprint speed (from 2015), and
roster context (`hitters.roster_context`: his rank among his team's hitters and among those whose
main position last season was his, how many share it and the gap to the best of them).

The lineup optimizer reads where a player can play from last season's games
(`lineup_optimizer.natives_from_games`: most-played position as the anchor, others with MIN_GAMES).
`as_position_games` turns the predicted shares into games out of GAMES_SCALE, so the same rule
gives the predicted main position as the anchor and every position with a share of
MIN_GAMES / GAMES_SCALE or more as one he plays. `fit_and_save` (`bucco fit-ml --targets
positions`) saves season, mlbam_id and p_<position> to PREDICTIONS. See docs/R&D/positions.md.
"""

from __future__ import annotations

import logging

import duckdb
import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR, DUCKDB_PATH
from bucco.models.ml.core import SHORTENED, walk_forward_proba

log = logging.getLogger(__name__)

PREDICTIONS = CACHE_DIR / "derived" / "ml_positions.parquet"
POSITIONS = ("C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH")
FIELD = POSITIONS[:-1]
PROBS = [f"p_{q}" for q in POSITIONS]
FIRST_TRAIN = 2009              # the first Opening Day roster season (roster context)
FIRST_PREDICTED = 2012          # as the learned hitter models
GAMES_SCALE = 162.0
SHARES = [f"share_{q}" for q in POSITIONS]
LAGS = [*SHARES, "games"]
CONTEXT = ["ctx_rank_team", "ctx_team_n", "ctx_rank_pos", "ctx_n_pos", "ctx_gap_pos"]
FEATURES = ["age", "season", "pos600", "base_fld600", "sprint_speed", *CONTEXT] \
    + [f"y{k}_{c}" for k in (1, 2, 3) for c in LAGS]


def games_by_season(path=DUCKDB_PATH) -> pd.DataFrame:
    """One row per hitter and season he played (the season the games were played in): games
    and his share of them at each position. A game at two positions counts at each."""
    with duckdb.connect(str(path), read_only=True) as con:
        g = con.sql("select prior_season as season, mlbam_id, position, games "
                    "from marts.player_position_games where position in "
                    f"({', '.join(repr(q) for q in POSITIONS)})").df()
    wide = g.pivot_table(index=["season", "mlbam_id"], columns="position", values="games",
                         aggfunc="sum", fill_value=0.0).reindex(columns=list(POSITIONS),
                                                                fill_value=0.0)
    total = wide.sum(axis=1)
    out = wide.div(total, axis=0).add_prefix("share_")
    out["games"] = total.clip(upper=GAMES_SCALE)
    return out.reset_index().astype({"season": int})


def frame(batters: pd.DataFrame, roster: pd.DataFrame, path=DUCKDB_PATH) -> pd.DataFrame:
    """One row per rostered hitter (Marcel's batters: season, mlbam_id, age, pa, def_runs, war,
    positional Def) who played in one of the three seasons before, with the inputs and his
    actual shares next season (a_<position>; unknown if he did not play or the season is not
    over)."""
    from bucco.models.ml.core import lagged
    from bucco.models.ml.fielding import history as fielding_history
    from bucco.models.ml.hitters import roster_context
    from bucco.models.player_inputs import on_rosters, statcast_fielding_rates

    with duckdb.connect(str(path), read_only=True) as con:
        positions = con.sql("select season, mlbam_id, position, games "
                            "from marts.player_position_games").df()
    on = on_rosters(batters[["season", "mlbam_id", "age", "pa", "def_runs", "war"]],
                    roster, "batter").drop_duplicates(["season", "mlbam_id"])
    on = on[on["season"] >= FIRST_TRAIN]
    pa = on["pa"].where(on["pa"] > 0)
    rows = on.assign(pos600=on["def_runs"] / pa * 600, marcel_war600=on["war"] / pa * 600,
                     pipe=on["pa"])
    rows = roster_context(rows, positions)
    hist = games_by_season(path)
    rows = lagged(rows, hist, LAGS, ("games",))
    played = rows[[f"y{k}_games" for k in (1, 2, 3)]].sum(axis=1) > 0
    rows = rows[played].copy()
    base = statcast_fielding_rates(path)
    rows = rows.merge(base.assign(base_fld600=base["fld_rate"] * 600)[
        ["season", "mlbam_id", "base_fld600"]], on=["season", "mlbam_id"], how="left")
    speed = fielding_history(path)[["season", "mlbam_id", "sprint_speed"]]
    rows = rows.merge(speed.assign(season=speed["season"] + 1), on=["season", "mlbam_id"],
                      how="left")
    actual = hist.rename(columns={c: f"a_{c.removeprefix('share_')}" for c in SHARES}) \
        .rename(columns={"games": "a_games"})
    return rows.merge(actual, on=["season", "mlbam_id"], how="left")


def training_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """`frame` rows expanded to one per player and position he played next season: y = the
    position's index in POSITIONS, vol = his games there."""
    done = rows[rows["a_games"].notna() & (rows["a_games"] > 0)]
    parts = []
    for k, q in enumerate(POSITIONS):
        g = done["a_games"] * done[f"a_{q}"]
        parts.append(done[g > 0].assign(y=k, vol=g[g > 0]))
    return pd.concat(parts, ignore_index=True)


def last_season_shares(rows: pd.DataFrame) -> np.ndarray:
    """The baseline: last season's shares (the latest season he played, of the three)."""
    out = rows[[f"y1_{s}" for s in SHARES]].to_numpy(dtype=float, copy=True)
    for k in (2, 3):
        missing = np.isnan(out).all(axis=1) | (out.sum(axis=1) == 0)
        later = rows[[f"y{k}_{s}" for s in SHARES]].to_numpy(dtype=float)
        out[missing] = later[missing]
    return np.nan_to_num(out)


def scores(pred: pd.DataFrame, rows: pd.DataFrame, min_games: float = 50.0) -> pd.DataFrame:
    """Holdout comparison of predicted and baseline (last season's) shares, for hitters with
    `min_games` or more next season, by season and overall: the share of games put at the
    wrong position (half the summed absolute difference, weighted by games), whether the main
    fielding position is right, and the share of his games at positions counted as his (share
    of MIN_GAMES / GAMES_SCALE or more, and the main one) with how many there are."""
    from bucco.models.lineup_optimizer import MIN_GAMES

    x = rows.merge(pred, on=["season", "mlbam_id"])
    x = x[(x["a_games"] >= min_games) & ~x["season"].isin(SHORTENED)].reset_index(drop=True)
    actual = x[[f"a_{q}" for q in POSITIONS]].to_numpy(dtype=float)
    ways = {"model": x[PROBS].to_numpy(dtype=float), "baseline": last_season_shares(x)}
    w = x["a_games"].to_numpy(dtype=float)
    cut = MIN_GAMES / GAMES_SCALE
    field = slice(0, len(FIELD))
    out = {}
    for name, p in ways.items():
        main = p[:, field].argmax(axis=1)
        natives = (p >= cut) | (np.arange(len(POSITIONS)) == main[:, None])
        natives[p[:, field].sum(axis=1) == 0] = p[p[:, field].sum(axis=1) == 0] > 0
        out[name] = pd.DataFrame({
            "season": x["season"], "w": w,
            "misplaced": 0.5 * np.abs(p - actual).sum(axis=1),
            "main_right": (main == actual[:, field].argmax(axis=1)).astype(float),
            "covered": (actual * natives).sum(axis=1),
            "n_natives": natives.sum(axis=1).astype(float)})

    def summarize(d):
        return pd.Series({c: np.average(d[c], weights=d["w"])
                          for c in ("misplaced", "main_right", "covered", "n_natives")})

    table = {}
    for name, d in out.items():
        table[(name, "all")] = summarize(d)
        for s, g in d.groupby("season"):
            table[(name, int(s))] = summarize(g)
    return pd.DataFrame(table).T


def fit_and_save(path=DUCKDB_PATH, out=PREDICTIONS) -> pd.DataFrame:
    """Fit walk-forward for every season from FIRST_PREDICTED to the upcoming one and save
    season, mlbam_id, p_<position> to `out` (None: don't save). Holdout scores against last
    season's shares are in .attrs["scores"]."""
    from bucco.models.player_inputs import (
        marcel_projections,
        marcel_rosters,
        staff_projection_settings,
    )

    batters, _ = marcel_projections(*staff_projection_settings(), path=path)
    rows = frame(batters, marcel_rosters("mlb", path), path)
    upcoming = int(rows["season"].max())
    targets = [t for t in range(FIRST_PREDICTED, upcoming + 1) if t != 2020]
    log.info("Fitting positions")
    pred = walk_forward_proba(training_rows(rows), rows, FEATURES, targets, len(POSITIONS))
    pred = pred.rename(columns={f"p{k}": p for k, p in enumerate(PROBS)})
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        pred.to_parquet(out)
    pred.attrs["scores"] = scores(pred, rows)
    return pred


def load_predictions(path=PREDICTIONS) -> pd.DataFrame:
    if not path.exists():
        raise RuntimeError(f"{path} not found. Run `bucco fit-ml --targets positions` first.")
    return pd.read_parquet(path)


def as_position_games(positions: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    """`positions` (season, mlbam_id, position, games: last season's games, as the optimizer
    reads them) with each predicted player's rows replaced by his predicted shares times
    GAMES_SCALE; other players keep last season's games."""
    long = preds.melt(id_vars=["season", "mlbam_id"], value_vars=PROBS, var_name="position",
                      value_name="share")
    long["position"] = long["position"].str.removeprefix("p_")
    long = long[long["share"] > 0].assign(games=lambda d: d["share"] * GAMES_SCALE)
    keys = pd.MultiIndex.from_frame(preds[["season", "mlbam_id"]])
    keep = ~pd.MultiIndex.from_frame(positions[["season", "mlbam_id"]]).isin(keys)
    return pd.concat([positions[keep], long[["season", "mlbam_id", "position", "games"]]],
                     ignore_index=True)
