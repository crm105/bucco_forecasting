"""Baseball Savant pitch-by-pitch Statcast data, for the stuff model (docs/R&D/stuff_models.md).

One Statcast search CSV request per day of the regular season (Savant caps a request at about
25,000 rows; a day is about 4,500 pitches), every column Savant gives (about 120): pitch type,
speed, spin, movement (pfx_x and pfx_z in feet, from the catcher's view), release point and
extension, plate location, count, outcome (description, events), batted-ball measures and the
change in run expectancy (delta_run_exp). Arm angle exists from 2020; spin axis from 2020.

Days are saved as they arrive under a temporary folder, so an interrupted season resumes where
it stopped; the season is then written as one file and the day files removed. A season is
large (2015: about 705,000 pitches, about 100 MB), so it is not part of `bucco extract all`.

Saved files (rebuildable, so they live in the gitignored cache):
    data/cache/savant/pitches/season=<year>.parquet
"""

from __future__ import annotations

import io
import logging
import shutil

import pandas as pd

from bucco.config import CACHE_DIR
from bucco.extract._io import get_text, record_run, write_parquet
from bucco.extract.mlb_api import SEASONS_PATH, completed_seasons, extract_seasons
from bucco.extract.savant import FIRST_SEASON, SOURCE

log = logging.getLogger(__name__)

PITCHES_DIR = CACHE_DIR / "savant" / "pitches"
SEARCH_URL = "https://baseballsavant.mlb.com/statcast_search/csv"
MIN_GAMES = 850            # regular-season games with pitches (2,430 in a full season; 2020: 898)
MIN_GAME_PITCHES = 200     # median pitches per game is about 290
MAX_MISSING = 0.02         # share of pitches without speed or movement
MAX_MISSING_SPIN = 0.15    # 2015 TrackMan misses about 8% of spin readings
TEXT = ["pitch_type", "game_date", "player_name", "events", "description", "des", "game_type",
        "stand", "p_throws", "home_team", "away_team", "type", "bb_type", "inning_topbot",
        "pitch_name", "if_fielding_alignment", "of_fielding_alignment"]


def day_params(day: str) -> dict:
    return {"all": "true", "type": "details", "player_type": "pitcher", "hfGT": "R|",
            "game_date_gt": day, "game_date_lt": day}


def parse_day(text: str) -> pd.DataFrame:
    """One day's CSV: text columns as strings, the rest numeric."""
    df = pd.read_csv(io.StringIO(text.lstrip("﻿")), low_memory=False,
                     dtype={c: "string" for c in TEXT})
    for c in df.columns:
        if c not in TEXT and df[c].dtype == object:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def season_days(season: int) -> list[str]:
    seasons = pd.read_parquet(SEASONS_PATH)
    row = seasons[seasons["season_id"].astype(int) == season].iloc[0]
    days = pd.date_range(row["regular_season_start_date"], row["regular_season_end_date"])
    return [d.strftime("%Y-%m-%d") for d in days]


def fetch_season(season: int) -> pd.DataFrame:
    parts = PITCHES_DIR / f"_days_{season}"
    parts.mkdir(parents=True, exist_ok=True)
    days = season_days(season)
    for i, day in enumerate(days, 1):
        out = parts / f"{day}.parquet"
        if out.exists():
            continue
        df = parse_day(get_text(SEARCH_URL, day_params(day), retries=7,
                                timeout=180, pause=3.0))
        if len(df) >= 25_000:
            raise RuntimeError(f"{day}: {len(df)} rows, at Savant's cap; split the request")
        write_parquet(df, out)
        if i % 20 == 0:
            log.info("%d: %d of %d days", season, i, len(days))
    frames = [pd.read_parquet(p) for p in sorted(parts.glob("*.parquet"))]
    return pd.concat([f for f in frames if len(f)], ignore_index=True)


def validate_season(df: pd.DataFrame, season: int) -> None:
    problems = []
    if df["game_pk"].nunique() < MIN_GAMES:
        problems.append(f"{df['game_pk'].nunique()} games (expected {MIN_GAMES}+)")
    if (df["game_type"] != "R").any():
        problems.append("non-regular-season pitches")
    if df["game_year"].ne(season).any():
        problems.append("pitches from another season")
    per_game = df.groupby("game_pk").size()
    if per_game.median() < MIN_GAME_PITCHES:
        problems.append(f"median {per_game.median():.0f} pitches per game")
    for c in ("release_speed", "pfx_x", "pfx_z", "plate_x", "delta_run_exp"):
        if df[c].isna().mean() > MAX_MISSING:
            problems.append(f"{c} missing for {df[c].isna().mean():.1%}")
    if df["release_spin_rate"].isna().mean() > MAX_MISSING_SPIN:
        problems.append(f"spin missing for {df['release_spin_rate'].isna().mean():.1%}")
    if df.duplicated(["game_pk", "at_bat_number", "pitch_number"]).any():
        problems.append("duplicate pitches")
    if problems:
        raise ValueError(f"Savant pitches {season}: " + "; ".join(problems))


def extract_pitches(seasons: list[int] | None = None, refresh: bool = False) -> None:
    """Pitch-by-pitch data for completed seasons from FIRST_SEASON, one file per season."""
    if not SEASONS_PATH.exists():
        extract_seasons()
    available = [s for s in completed_seasons(pd.read_parquet(SEASONS_PATH))
                 if s >= FIRST_SEASON]
    for season in seasons if seasons else available:
        if season not in available:
            log.warning("Skipping %d: not a completed Statcast season", season)
            continue
        out = PITCHES_DIR / f"season={season}.parquet"
        if out.exists() and not refresh:
            log.info("Skipping %d: already saved (use --refresh to fetch again)", season)
            continue
        df = fetch_season(season)
        validate_season(df, season)
        write_parquet(df, out)
        record_run(SOURCE, "savant_pitches", out, rows=len(df), season=season, url=SEARCH_URL)
        shutil.rmtree(PITCHES_DIR / f"_days_{season}")
        log.info("Saved %d Savant pitches for %d", len(df), season)
