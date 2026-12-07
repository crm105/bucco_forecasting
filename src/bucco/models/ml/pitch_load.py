"""Pitch counts, velocity, mechanics and command from the pitches: optional injured-list inputs.

From every MLB regular-season pitch (bucco.extract.savant_pitches, from 2015), per player and
season s, given to target season s + 1 (a season with no pitches before it has none: missing).

Pitchers (`pitcher_season`):

* workload: pl_pitches (total), pl_start_mean and pl_start_max (pitches per start), pl_starts_105
  (starts of 105+), pl_b2b (relief outings the day after another), pl_long_relief (relief
  outings of 30+ pitches), pl_jump (pitches minus his most in the three seasons before; missing
  without one);
* velocity, on his primary fastball (the most thrown of four-seamer, sinker and two-seamer):
  pl_fb_max (95th percentile), pl_fb_late (mean over his last LATE_DAYS minus his first
  EARLY_DAYS, each with MIN_WINDOW fastballs), pl_fb_ingame (in starts of 76+ pitches, pitches
  76 on minus 1-25);
* mechanics: pl_relz_late (fastball release height, late minus early), pl_arm_late (arm angle,
  late minus early; from 2020) and pl_arm_chg (season arm angle minus the season before's);
* command: pl_zone (share of pitches in the strike zone), pl_ball (share called balls or hit
  batters, intentional and automatic balls left out), pl_spread (spread of fastball locations
  around his mean for each batter side, in feet), pl_hbp100 (batters hit per 100 pitches), each
  of pl_zone, pl_ball and pl_spread late minus early (`_late`), and pl_ball_chg (minus the
  season before's).

Hitters (`batter_season`): hb_hbp (times hit per PA), hb_hbp3 (times hit, three seasons),
hb_bat_late (bat speed on swings, late minus early; from 2023) and hb_c_games (games caught).

See docs/R&D/injury_inputs.md.
"""

from __future__ import annotations

import logging

import duckdb
import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR, DUCKDB_PATH
from bucco.extract.savant_pitches import PITCHES_DIR

log = logging.getLogger(__name__)

CACHE = CACHE_DIR / "derived" / "pitch_load"
FASTBALLS = ("FF", "SI", "FT")
EARLY_DAYS = 60
LATE_DAYS = 30
MIN_WINDOW = 30            # fastballs (or swings, or pitches for command) in each window
BALLS = ("ball", "blocked_ball", "hit_by_pitch", "pitchout")
NOT_COUNTED = ("intent_ball", "automatic_ball", "automatic_strike")
PITCHER = ["pl_pitches", "pl_start_mean", "pl_start_max", "pl_starts_105", "pl_b2b",
           "pl_long_relief", "pl_jump", "pl_fb_max", "pl_fb_late", "pl_fb_ingame",
           "pl_relz_late", "pl_arm_late", "pl_arm_chg", "pl_zone", "pl_ball", "pl_spread",
           "pl_hbp100", "pl_zone_late", "pl_ball_late", "pl_spread_late", "pl_ball_chg"]
BATTER = ["hb_hbp", "hb_hbp3", "hb_bat_late", "hb_c_games"]
FEATURES = {"pitcher": PITCHER, "batter": BATTER}
# the few with a direction in the univariate checks (docs/R&D/injury_inputs.md): velocity fade,
# command lost late in the season, arm-angle change; none for hitters
CORE = {"pitcher": ["pl_fb_late", "pl_fb_ingame", "pl_ball_late", "pl_zone_late", "pl_arm_chg"],
        "batter": []}

_COLS = ["game_pk", "game_date", "game_type", "pitcher", "batter", "fielder_2", "inning",
         "inning_topbot", "at_bat_number", "pitch_number", "pitch_type", "release_speed",
         "release_pos_z", "arm_angle", "zone", "plate_x", "plate_z", "stand", "description",
         "events", "bat_speed", "pitcher_days_since_prev_game"]


def read_season(f) -> pd.DataFrame:
    """One season file's regular-season pitches, the columns these inputs need, in order."""
    cols = ", ".join(c if c != "arm_angle" else "try_cast(arm_angle as double) as arm_angle"
                     for c in _COLS)
    p = duckdb.sql(f"select {cols} from read_parquet('{f}', union_by_name = true) "
                   "where game_type = 'R'").df()
    p["game_date"] = pd.to_datetime(p["game_date"])
    return p.sort_values(["game_pk", "at_bat_number", "pitch_number"]).reset_index(drop=True)


def _windows(dates: pd.Series, ids: pd.Series) -> tuple[pd.Series, pd.Series]:
    """(early, late) flags: within EARLY_DAYS of the player's first date, LATE_DAYS of his last."""
    first = dates.groupby(ids).transform("min")
    last = dates.groupby(ids).transform("max")
    return dates <= first + pd.Timedelta(days=EARLY_DAYS), \
        dates >= last - pd.Timedelta(days=LATE_DAYS)


def _late_minus_early(value: pd.Series, ids: pd.Series, early, late,
                      fn="mean") -> pd.Series:
    """Per player: fn of value over his late window minus over his early one (each needs
    MIN_WINDOW values)."""
    out = {}
    for name, m in (("e", early), ("l", late)):
        ok = m & value.notna()
        g = value[ok].groupby(ids[ok])
        out[name] = g.agg(fn).where(g.size() >= MIN_WINDOW)
    return out["l"] - out["e"]


def _spread(x: pd.DataFrame) -> float:
    """Root mean squared distance of locations from their mean for each batter side."""
    d = x[["plate_x", "plate_z"]] - x.groupby("stand")[["plate_x", "plate_z"]].transform("mean")
    return float(np.sqrt((d ** 2).sum(axis=1).mean()))


def pitcher_season(p: pd.DataFrame) -> pd.DataFrame:
    """mlbam_id and the per-season pitcher inputs (pl_jump, pl_arm_chg, pl_ball_chg: see
    `features`) from one season's pitches; also pl_arm (season arm angle)."""
    p = p.copy()
    ids = p["pitcher"]
    p["k"] = p.groupby(["game_pk", "pitcher"]).cumcount() + 1
    starters = p.groupby(["game_pk", "inning_topbot"])["pitcher"].first().rename("starter")
    games = p.groupby(["pitcher", "game_pk", "inning_topbot"]).agg(
        n=("k", "max"), rest=("pitcher_days_since_prev_game", "first")).reset_index()
    games = games.merge(starters.reset_index(), on=["game_pk", "inning_topbot"])
    games["start"] = games["pitcher"] == games["starter"]
    st, rl = games[games["start"]], games[~games["start"]]
    out = pd.DataFrame({"pl_pitches": ids.value_counts()})
    out["pl_start_mean"] = st.groupby("pitcher")["n"].mean()
    out["pl_start_max"] = st.groupby("pitcher")["n"].max()
    out["pl_starts_105"] = (st["n"] >= 105).groupby(st["pitcher"]).sum()
    out["pl_b2b"] = (rl["rest"] == 1).groupby(rl["pitcher"]).sum()
    out["pl_long_relief"] = (rl["n"] >= 30).groupby(rl["pitcher"]).sum()
    for c in ("pl_starts_105", "pl_b2b", "pl_long_relief"):
        out[c] = out[c].fillna(0.0)

    fb = p[p["pitch_type"].isin(FASTBALLS)]
    primary = fb.groupby(["pitcher", "pitch_type"]).size().reset_index(name="n") \
        .sort_values("n").groupby("pitcher").last()["pitch_type"]
    fb = fb[fb["pitch_type"] == fb["pitcher"].map(primary)]
    early, late = _windows(p["game_date"], ids)
    fe, fl = early[fb.index], late[fb.index]
    out["pl_fb_max"] = fb.groupby("pitcher")["release_speed"].quantile(0.95)
    out["pl_fb_late"] = _late_minus_early(fb["release_speed"], fb["pitcher"], fe, fl)
    out["pl_relz_late"] = _late_minus_early(fb["release_pos_z"], fb["pitcher"], fe, fl)
    s = fb.merge(games[games["start"] & (games["n"] >= 76)][["pitcher", "game_pk"]],
                 on=["pitcher", "game_pk"])
    g = s.assign(hi=s["k"] >= 76, lo=s["k"] <= 25)
    v = g[g["hi"] | g["lo"]].groupby(["pitcher", "game_pk", "hi"])["release_speed"].mean() \
        .unstack()
    if True in v and False in v:
        out["pl_fb_ingame"] = (v[True] - v[False]).groupby(level="pitcher").mean()
    else:
        out["pl_fb_ingame"] = np.nan
    out["pl_arm"] = p.groupby("pitcher")["arm_angle"].mean()
    out["pl_arm_late"] = _late_minus_early(p["arm_angle"], ids, early, late)

    c = p[~p["description"].isin(NOT_COUNTED)]
    ce, cl = early[c.index], late[c.index]
    in_zone = c["zone"].between(1, 9).astype(float).where(c["zone"].notna())
    ball = c["description"].isin(BALLS).astype(float)
    out["pl_zone"] = in_zone.groupby(c["pitcher"]).mean()
    out["pl_ball"] = ball.groupby(c["pitcher"]).mean()
    out["pl_hbp100"] = (c["description"] == "hit_by_pitch").groupby(c["pitcher"]).mean() * 100
    out["pl_zone_late"] = _late_minus_early(in_zone, c["pitcher"], ce, cl)
    out["pl_ball_late"] = _late_minus_early(ball, c["pitcher"], ce, cl)
    loc = fb.dropna(subset=["plate_x", "plate_z"])
    out["pl_spread"] = loc.groupby("pitcher").apply(_spread, include_groups=False)
    spread = {}
    for name, m in (("e", fe), ("l", fl)):
        x = loc[m[loc.index]]
        n = x.groupby("pitcher").size()
        spread[name] = x.groupby("pitcher").apply(_spread, include_groups=False) \
            .where(n >= MIN_WINDOW)
    out["pl_spread_late"] = spread["l"] - spread["e"]
    return out.rename_axis("mlbam_id").reset_index()


def batter_season(p: pd.DataFrame) -> pd.DataFrame:
    """mlbam_id and hb_hbp, hb_hits (times hit), hb_bat_late, hb_c_games from one season."""
    ids = p["batter"]
    pa = p[p["events"].notna()]
    hits = (pa["events"] == "hit_by_pitch").groupby(pa["batter"])
    out = pd.DataFrame({"hb_hits": hits.sum(), "hb_hbp": hits.mean()})
    early, late = _windows(p["game_date"], ids)
    out["hb_bat_late"] = _late_minus_early(p["bat_speed"], ids, early, late)
    out["hb_c_games"] = p.groupby("fielder_2")["game_pk"].nunique()
    out["hb_c_games"] = out["hb_c_games"].fillna(0.0)
    return out.rename_axis("mlbam_id").reset_index()


def seasons(pitches=PITCHES_DIR, cache=CACHE, rebuild: bool = False
            ) -> dict[str, pd.DataFrame]:
    """kind -> per-season inputs (season, mlbam_id, ...) for every saved season; each season is
    cached under `cache` (the last saved season is always rebuilt: it may still be growing)."""
    files = sorted(pitches.glob("season=*.parquet"))
    if not files:
        raise FileNotFoundError(f"no saved pitches in {pitches}: run "
                                "`bucco extract savant-pitches`")
    cache.mkdir(parents=True, exist_ok=True)
    parts: dict[str, list] = {"pitcher": [], "batter": []}
    for i, f in enumerate(files):
        s = int(f.stem.split("=")[1])
        paths = {k: cache / f"{k}_{s}.parquet" for k in parts}
        if rebuild or i == len(files) - 1 or not all(q.exists() for q in paths.values()):
            log.info("Pitch load inputs for %d", s)
            p = read_season(f)
            pitcher_season(p).to_parquet(paths["pitcher"])
            batter_season(p).to_parquet(paths["batter"])
        for k, path in paths.items():
            parts[k].append(pd.read_parquet(path).assign(season=s))
    return {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}


def to_targets(per_season: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """kind -> season (target, the pitch season + 1), mlbam_id and FEATURES[kind], with the
    inputs that need earlier seasons (pl_jump, pl_arm_chg, pl_ball_chg, hb_hbp3)."""
    pit = per_season["pitcher"].sort_values(["mlbam_id", "season"]).copy()
    prev = pit[["mlbam_id", "season", "pl_arm", "pl_ball"]].assign(season=pit["season"] + 1)
    pit = pit.merge(prev, on=["mlbam_id", "season"], how="left", suffixes=("", "_prev"))
    pit["pl_arm_chg"] = pit["pl_arm"] - pit["pl_arm_prev"]
    pit["pl_ball_chg"] = pit["pl_ball"] - pit["pl_ball_prev"]
    hist = per_season["pitcher"][["mlbam_id", "season", "pl_pitches"]]
    most = []
    for k in (1, 2, 3):
        most.append(hist.assign(season=hist["season"] + k))
    most = pd.concat(most).groupby(["mlbam_id", "season"])["pl_pitches"].max() \
        .rename("most_before").reset_index()
    pit = pit.merge(most, on=["mlbam_id", "season"], how="left")
    pit["pl_jump"] = pit["pl_pitches"] - pit["most_before"]

    bat = per_season["batter"].copy()
    h = bat[["mlbam_id", "season", "hb_hits"]]
    three = pd.concat([h.assign(season=h["season"] + k) for k in (0, 1, 2)]) \
        .groupby(["mlbam_id", "season"])["hb_hits"].sum().rename("hb_hbp3").reset_index()
    bat = bat.merge(three, on=["mlbam_id", "season"], how="left")
    out = {}
    for kind, x in (("pitcher", pit), ("batter", bat)):
        out[kind] = x.assign(season=x["season"] + 1)[["season", "mlbam_id", *FEATURES[kind]]]
    return out


def features(kind: str, path=DUCKDB_PATH, pitches=PITCHES_DIR) -> pd.DataFrame:
    """season (target), mlbam_id and FEATURES[kind]. (path: unused, for a common signature.)"""
    return to_targets(seasons(pitches))[kind]
