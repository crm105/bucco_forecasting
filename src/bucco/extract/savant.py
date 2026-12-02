"""Baseball Savant (Statcast) season leaderboards: contact quality and plate discipline.

Three CSV requests per season, from 2015 (the first Statcast season):

* the custom leaderboard for batters and for pitchers (what hitters did against them), every
  player with at least one PA: PA, strikeout and walk rates, xwOBA, average exit velocity and
  launch angle, barrel, hard-hit and sweet-spot rates, whiff rate, swing rates outside and inside
  the zone, contact rate inside the zone; for batters sprint speed and, from 2023, bat tracking
  (average swing speed, fast-swing and squared-up rates, attack angle); for pitchers spin rate
  and induced vertical break of the four-seam and sinker, and spin and horizontal break of the
  slider;
* the pitch-arsenal leaderboard: each pitcher's average speed by pitch type (four-seam, sinker,
  cutter, slider), joined to his row.

Rates are percentages as Savant gives them (whiff_percent 25.3 means 25.3%). player_id is the
MLBAM id. One file per season with batters and pitchers (player_type).

Arsenals (`extract_arsenal`), from 2015: one custom-leaderboard request per season, every
pitcher with a PA against: for each of ten pitch types (PITCH_TYPES: four-seam, sinker, cutter,
slider, sweeper, slurve, curveball, changeup, splitter, knuckleball) its usage (percent of his
pitches), average speed (mph), spin (rpm), horizontal break and induced vertical break (inches,
as Savant gives them: horizontal from the catcher's view, so its sign depends on the hand), and
arm angle (degrees, from 2020). A pitch type he did not throw is blank.

Fielding (`extract_fielding`), from 2016 (the first season with fielding run value): each
fielder's Statcast fielding run value in runs, total and by part (range, arm, double plays,
receiving at first; for catchers framing, throwing and blocking), and the outs he was on the
field for at each position (outs_2 catcher ... outs_9 right field). Savant's fielding run value
counts framing only from 2018; for 2016 and 2017 the framing runs of the older catcher-framing
leaderboard are added to framing, catching and total runs (framing_source "framing_leaderboard").

Saved files (rebuildable, so they live in the gitignored cache):
    data/cache/savant/players/season=<year>.parquet
    data/cache/savant/fielding/season=<year>.parquet
    data/cache/savant/arsenal/season=<year>.parquet
"""

from __future__ import annotations

import io
import logging

import pandas as pd

from bucco.config import CACHE_DIR
from bucco.extract._io import get_text, record_run, utc_now_iso, write_parquet
from bucco.extract.mlb_api import SEASONS_PATH, completed_seasons, extract_seasons

log = logging.getLogger(__name__)

SOURCE = "baseball_savant"
PLAYERS_DIR = CACHE_DIR / "savant" / "players"
FIELDING_DIR = CACHE_DIR / "savant" / "fielding"
ARSENAL_DIR = CACHE_DIR / "savant" / "arsenal"
FIRST_FIELDING_SEASON = 2016
FIRST_FRV_FRAMING = 2018          # fielding run value includes framing from this season
FRV_URL = "https://baseballsavant.mlb.com/leaderboard/fielding-run-value"
FRAMING_URL = "https://baseballsavant.mlb.com/catcher_framing"
FIELDING_RUNS = ["total_runs", "inf_of_runs", "range_runs", "arm_runs", "dp_runs",
                 "fielding_runs_prevented_on_rec1b", "catching_runs", "framing_runs",
                 "throwing_runs", "blocking_runs"]
OUTS = ["outs_total", *[f"outs_{p}" for p in range(2, 10)]]
FIELDING_COLUMNS = ["season", "mlbam_id", *FIELDING_RUNS, *OUTS, "framing_source", "fetched_at"]
MIN_FIELDERS = 500
MIN_OUTS = 300_000        # outs on the field in a season, all fielders (2020: about 370,000)
FIRST_SEASON = 2015
CUSTOM_URL = "https://baseballsavant.mlb.com/leaderboard/custom"
ARSENAL_URL = "https://baseballsavant.mlb.com/leaderboard/pitch-arsenals"
STATS = ["pa", "k_percent", "bb_percent", "xwoba", "exit_velocity_avg", "launch_angle_avg",
         "barrel_batted_rate", "hard_hit_percent", "sweet_spot_percent", "whiff_percent",
         "oz_swing_percent", "z_swing_percent", "iz_contact_percent"]
BATTER_ONLY = ["sprint_speed", "avg_swing_speed", "fast_swing_rate", "squared_up_swing",
               "attack_angle"]
PITCHER_ONLY = ["ff_avg_spin", "ff_avg_break_z_induced", "si_avg_spin", "si_avg_break_z_induced",
                "sl_avg_spin", "sl_avg_break_x"]
SPEEDS = {"ff_avg_speed": "ff_speed", "si_avg_speed": "si_speed", "fc_avg_speed": "fc_speed",
          "sl_avg_speed": "sl_speed"}
COLUMNS = ["season", "mlbam_id", "player_type", *STATS, *BATTER_ONLY, *PITCHER_ONLY,
           *SPEEDS.values(),
           "fetched_at"]
MIN_ROWS = 400            # players of each type in a season (2020: about 500)
MIN_PA = 60_000           # plate appearances of each type in a season (2020: about 66,000)
MIN_SPEED_SHARE = 0.9     # of pitchers with 100+ PA against, the share with a pitch speed


def parse_custom(text: str, season: int, player_type: str, fetched_at: str) -> pd.DataFrame:
    """One custom-leaderboard CSV to our columns, exact repeats dropped (a player listed twice
    with different numbers is left for `validate_players` to refuse)."""
    df = pd.read_csv(io.StringIO(text))
    out = pd.DataFrame({"season": season, "mlbam_id": df["player_id"].astype("int64"),
                        "player_type": player_type})
    for c in STATS + BATTER_ONLY + PITCHER_ONLY:
        out[c] = pd.to_numeric(df[c], errors="coerce") if c in df else float("nan")
    out[PITCHER_ONLY if player_type == "batter" else BATTER_ONLY] = float("nan")
    out["fetched_at"] = fetched_at
    out = out.drop_duplicates(ignore_index=True)     # Savant sometimes repeats a row exactly
    # a pitcher who throws with both hands (Pat Venditte) is listed once per hand, the same
    # except for his pitches: keep one row, with no pitch value where the two disagree
    rest = [c for c in out.columns if c not in PITCHER_ONLY]
    twice = out.duplicated(rest, keep=False)
    if twice.any():
        one = out[twice].groupby(rest, dropna=False, as_index=False)[PITCHER_ONLY].agg(
            lambda v: v.iloc[0] if v.nunique(dropna=False) == 1 else float("nan"))
        out = pd.concat([out[~twice], one[out.columns]], ignore_index=True)
    return out


def parse_speeds(text: str) -> pd.DataFrame:
    """The pitch-arsenal CSV: mlbam_id and average speed by pitch type."""
    df = pd.read_csv(io.StringIO(text))
    out = pd.DataFrame({"mlbam_id": df["pitcher"].astype("int64")})
    for api, ours in SPEEDS.items():
        out[ours] = pd.to_numeric(df[api], errors="coerce") if api in df else float("nan")
    return out.drop_duplicates("mlbam_id")


def fetch_players(season: int) -> pd.DataFrame:
    fetched_at = utc_now_iso()
    frames = []
    for player_type in ("batter", "pitcher"):
        selections = STATS + (BATTER_ONLY if player_type == "batter" else PITCHER_ONLY)
        text = get_text(CUSTOM_URL, params={
            "year": season, "type": player_type, "filter": "", "min": 1,
            "selections": ",".join(selections), "chart": "false", "csv": "true"}, pause=2.0)
        frames.append(parse_custom(text, season, player_type, fetched_at))
    speeds = parse_speeds(get_text(ARSENAL_URL, params={
        "year": season, "min": 1, "type": "avg_speed", "hand": "", "csv": "true"}, pause=2.0))
    players = pd.concat(frames, ignore_index=True)
    pitchers = players["player_type"] == "pitcher"
    joined = players.loc[pitchers, ["mlbam_id"]].merge(speeds, on="mlbam_id", how="left")
    for c in SPEEDS.values():
        players[c] = float("nan")
        players.loc[pitchers, c] = joined[c].to_numpy()
    return players[COLUMNS]


def validate_players(df: pd.DataFrame, season: int) -> None:
    """Enough batters and pitchers with enough PA, no player twice in a type, and a pitch speed
    for nearly every pitcher who faced 100 or more batters."""
    problems = []
    if df.duplicated(["mlbam_id", "player_type"]).any():
        problems.append("a player appears twice in one type")
    for kind in ("batter", "pitcher"):
        rows = df[df["player_type"] == kind]
        if len(rows) < MIN_ROWS:
            problems.append(f"only {len(rows)} {kind}s")
        if rows["pa"].sum() < MIN_PA:
            problems.append(f"only {int(rows['pa'].sum()):,} {kind} PA")
    busy = df[(df["player_type"] == "pitcher") & (df["pa"] >= 100)]
    has_speed = busy[list(SPEEDS.values())].notna().any(axis=1)
    if len(busy) and has_speed.mean() < MIN_SPEED_SHARE:
        problems.append(f"pitch speed for only {has_speed.mean():.0%} of busy pitchers")
    if problems:
        raise ValueError(f"Savant players for {season} failed checks: " + "; ".join(problems))


def extract_players(seasons: list[int] | None = None, refresh: bool = False) -> None:
    """Statcast batter and pitcher leaderboards for completed seasons from FIRST_SEASON, one file
    per season."""
    if not SEASONS_PATH.exists():
        extract_seasons()
    available = [s for s in completed_seasons(pd.read_parquet(SEASONS_PATH))
                 if s >= FIRST_SEASON]
    for season in seasons if seasons else available:
        if season not in available:
            log.warning("Skipping %d: not a completed Statcast season", season)
            continue
        out = PLAYERS_DIR / f"season={season}.parquet"
        if out.exists() and not refresh:
            log.info("Skipping %d: already saved (use --refresh to fetch again)", season)
            continue
        df = fetch_players(season)
        validate_players(df, season)
        write_parquet(df, out)
        record_run(SOURCE, "savant_players", out, rows=len(df), season=season, url=CUSTOM_URL)
        log.info("Saved %d Savant player rows for %d", len(df), season)


# ---- fielding --------------------------------------------------------------------------------
def parse_fielding(text: str, season: int, fetched_at: str) -> pd.DataFrame:
    """The fielding-run-value CSV to our columns: runs blank -> 0 for anyone with outs on the
    field (a part he had no chance at), rows with no outs dropped."""
    df = pd.read_csv(io.StringIO(text))
    out = pd.DataFrame({"season": season, "mlbam_id": df["id"].astype("int64")})
    def column(c: str) -> pd.Series:                    # a part Savant leaves out counts 0
        return pd.to_numeric(df[c], errors="coerce").fillna(0) if c in df \
            else pd.Series(0, index=df.index)

    for c in OUTS:
        out[c] = column(c).astype("int64")
    for c in FIELDING_RUNS:
        out[c] = column(c).astype(float)
    out["framing_source"] = "fielding_run_value" if season >= FIRST_FRV_FRAMING else "none"
    out["fetched_at"] = fetched_at
    return out[out["outs_total"] > 0].drop_duplicates(ignore_index=True)


def parse_framing(text: str) -> pd.DataFrame:
    """The older catcher-framing CSV: mlbam_id and framing runs."""
    df = pd.read_csv(io.StringIO(text))
    out = pd.DataFrame({"mlbam_id": pd.to_numeric(df["player_id"], errors="coerce"),
                        "framing": pd.to_numeric(df["runs_extra_strikes"], errors="coerce")})
    out = out.dropna()                                  # summary rows have no player
    return out.astype({"mlbam_id": "int64"}).drop_duplicates("mlbam_id")


def add_framing(fielding: pd.DataFrame, framing: pd.DataFrame) -> pd.DataFrame:
    """Before FIRST_FRV_FRAMING: the framing leaderboard's runs into framing, catching and total
    runs, for catchers on it."""
    f = fielding.merge(framing, on="mlbam_id", how="left")
    has = f["framing"].notna()
    for c in ("framing_runs", "catching_runs", "total_runs"):
        f.loc[has, c] = f.loc[has, c] + f.loc[has, "framing"]
    f.loc[has, "framing_source"] = "framing_leaderboard"
    return f.drop(columns="framing")


def fetch_fielding(season: int) -> pd.DataFrame:
    fetched_at = utc_now_iso()
    text = get_text(FRV_URL, params={
        "gameType": "Regular", "seasonStart": season, "seasonEnd": season, "type": "fielder",
        "position": "", "minInnings": 0, "minResults": 1, "csv": "true"}, pause=3.0)
    df = parse_fielding(text, season, fetched_at)
    if season < FIRST_FRV_FRAMING:
        framing = parse_framing(get_text(FRAMING_URL, params={
            "year": season, "team": "", "min": 1, "type": "catcher", "csv": "true"}, pause=3.0))
        df = add_framing(df, framing)
    return df[FIELDING_COLUMNS]


def validate_fielding(df: pd.DataFrame, season: int) -> None:
    """Enough fielders and outs, nobody twice, the parts adding up to the total, and framing for
    the catchers."""
    problems = []
    if len(df) < MIN_FIELDERS:
        problems.append(f"only {len(df)} fielders")
    if df["mlbam_id"].duplicated().any():
        problems.append("a fielder appears twice")
    if df["outs_total"].sum() < MIN_OUTS:
        problems.append(f"only {int(df['outs_total'].sum()):,} outs on the field")
    gap = (df["total_runs"] - df["inf_of_runs"] - df["catching_runs"]).abs().max()
    if gap > 0.01:
        problems.append(f"total runs differ from their parts by up to {gap:.2f}")
    catchers = df[df["outs_2"] >= 1500]                 # 500 innings or more behind the plate
    if len(catchers) and (catchers["framing_runs"] == 0).mean() > 0.2:
        problems.append("no framing for most catchers")
    if problems:
        raise ValueError(f"Savant fielding for {season} failed checks: " + "; ".join(problems))


def extract_fielding(seasons: list[int] | None = None, refresh: bool = False) -> None:
    """Statcast fielding run value for completed seasons from FIRST_FIELDING_SEASON, one file
    per season."""
    if not SEASONS_PATH.exists():
        extract_seasons()
    available = [s for s in completed_seasons(pd.read_parquet(SEASONS_PATH))
                 if s >= FIRST_FIELDING_SEASON]
    for season in seasons if seasons else available:
        if season not in available:
            log.warning("Skipping %d: not a completed season with fielding run value", season)
            continue
        out = FIELDING_DIR / f"season={season}.parquet"
        if out.exists() and not refresh:
            log.info("Skipping %d: already saved (use --refresh to fetch again)", season)
            continue
        df = fetch_fielding(season)
        validate_fielding(df, season)
        write_parquet(df, out)
        record_run(SOURCE, "savant_fielding", out, rows=len(df), season=season, url=FRV_URL)
        log.info("Saved %d Savant fielding rows for %d", len(df), season)


# ---- arsenals --------------------------------------------------------------------------------
PITCH_TYPES = ["ff", "si", "fc", "sl", "st", "sv", "cu", "ch", "fs", "kn"]
PITCH_MEASURES = {"speed": "avg_speed", "spin": "avg_spin", "hbreak": "avg_break_x",
                  "ivb": "avg_break_z_induced"}
ARSENAL_PITCH = [f"{t}_usage" for t in PITCH_TYPES] + [
    f"{t}_{m}" for t in PITCH_TYPES for m in PITCH_MEASURES]
ARSENAL_COLUMNS = ["season", "mlbam_id", "pa", "arm_angle", *ARSENAL_PITCH, "fetched_at"]
FIRST_ARM_ANGLE = 2020
MIN_ARSENAL_PITCHERS = 400        # pitchers in a season (2020: about 700)
MIN_USAGE_SHARE = 0.9             # of pitchers with 100+ PA against, the share with usages
USAGE_TOTAL = (95.0, 101.0)       # their usages should add up to about 100 percent


def arsenal_selections() -> list[str]:
    return (["pa", "arm_angle"] + [f"n_{t}_formatted" for t in PITCH_TYPES]
            + [f"{t}_{api}" for t in PITCH_TYPES for api in PITCH_MEASURES.values()])


def parse_arsenal(text: str, season: int, fetched_at: str) -> pd.DataFrame:
    """The arsenal CSV to our columns (ARSENAL_COLUMNS). A pitcher listed once per throwing
    hand keeps one row, with no pitch value where the two disagree (as in `parse_custom`)."""
    df = pd.read_csv(io.StringIO(text))
    out = pd.DataFrame({"season": season, "mlbam_id": df["player_id"].astype("int64")})

    def num(c: str) -> pd.Series:
        return pd.to_numeric(df[c], errors="coerce") if c in df \
            else pd.Series(float("nan"), index=df.index)

    out["pa"] = num("pa")
    out["arm_angle"] = num("arm_angle")
    for t in PITCH_TYPES:
        out[f"{t}_usage"] = num(f"n_{t}_formatted")
        for ours, api in PITCH_MEASURES.items():
            out[f"{t}_{ours}"] = num(f"{t}_{api}")
    out["fetched_at"] = fetched_at
    out = out.drop_duplicates(ignore_index=True)
    vary = ["arm_angle", *ARSENAL_PITCH]
    rest = [c for c in out.columns if c not in vary]
    twice = out.duplicated(rest, keep=False)
    if twice.any():
        one = out[twice].groupby(rest, dropna=False, as_index=False)[vary].agg(
            lambda v: v.iloc[0] if v.nunique(dropna=False) == 1 else float("nan"))
        out = pd.concat([out[~twice], one[out.columns]], ignore_index=True)
    return out[ARSENAL_COLUMNS]


def fetch_arsenal(season: int) -> pd.DataFrame:
    text = get_text(CUSTOM_URL, params={
        "year": season, "type": "pitcher", "filter": "", "min": 1,
        "selections": ",".join(arsenal_selections()), "chart": "false", "csv": "true"},
        pause=2.0)
    return parse_arsenal(text, season, utc_now_iso())


def validate_arsenal(df: pd.DataFrame, season: int) -> None:
    """Enough pitchers, nobody twice, usages for nearly every pitcher who faced 100 or more
    batters and adding up to about 100 percent, and arm angles from FIRST_ARM_ANGLE."""
    problems = []
    if len(df) < MIN_ARSENAL_PITCHERS:
        problems.append(f"only {len(df)} pitchers")
    if df["mlbam_id"].duplicated().any():
        problems.append("a pitcher appears twice")
    busy = df[df["pa"] >= 100]
    usage = busy[[f"{t}_usage" for t in PITCH_TYPES]]
    has = usage.notna().any(axis=1)
    if len(busy) and has.mean() < MIN_USAGE_SHARE:
        problems.append(f"pitch usage for only {has.mean():.0%} of busy pitchers")
    total = usage[has].sum(axis=1)
    lo, hi = USAGE_TOTAL
    if len(total) and ((total < lo) | (total > hi)).mean() > 0.05:
        problems.append("pitch usages do not add up to 100 percent")
    if season >= FIRST_ARM_ANGLE and len(busy) and busy["arm_angle"].notna().mean() < 0.9:
        problems.append("arm angle missing")
    if problems:
        raise ValueError(f"Savant arsenals for {season} failed checks: " + "; ".join(problems))


def extract_arsenal(seasons: list[int] | None = None, refresh: bool = False) -> None:
    """Pitch arsenals for completed seasons from FIRST_SEASON, one file per season."""
    if not SEASONS_PATH.exists():
        extract_seasons()
    available = [s for s in completed_seasons(pd.read_parquet(SEASONS_PATH))
                 if s >= FIRST_SEASON]
    for season in seasons if seasons else available:
        if season not in available:
            log.warning("Skipping %d: not a completed Statcast season", season)
            continue
        out = ARSENAL_DIR / f"season={season}.parquet"
        if out.exists() and not refresh:
            log.info("Skipping %d: already saved (use --refresh to fetch again)", season)
            continue
        df = fetch_arsenal(season)
        validate_arsenal(df, season)
        write_parquet(df, out)
        record_run(SOURCE, "savant_arsenal", out, rows=len(df), season=season, url=CUSTOM_URL)
        log.info("Saved %d Savant arsenal rows for %d", len(df), season)
