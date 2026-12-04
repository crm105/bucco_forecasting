"""Baseball Savant's minor-league pitch-by-pitch Statcast data (statcast-search-minors), for
stuff grades of pitchers before they reach MLB (docs/R&D/stuff_models.md).

Savant tracks, regular season only:
* Triple-A ("AAA"): Pacific Coast League games and Charlotte home games in 2022, every game
  from 2023;
* Single-A Florida State League ("A") from 2021.
Its 2021 Triple-A coverage is partial too. The columns are those of the MLB search
(savant_pitches): speed, spin, movement, release, plate location, count, outcome and
delta_run_exp, plus `level`.

One CSV request per day and level (a day is about 1,000 Single-A and 4,000 Triple-A pitches,
below Savant's cap of about 25,000 rows), over a window that covers the minor-league season
(SEASON_START to SEASON_END; days without games come back empty). Days are saved as they arrive
under a temporary folder, so an interrupted season resumes where it stopped; the season is then
written as one file. Not part of `bucco extract all` (large).

Saved files (rebuildable, in the gitignored cache):
    data/cache/savant/minor_pitches/season=<year>.parquet
"""

from __future__ import annotations

import logging
import shutil
import time

import pandas as pd

from bucco.config import CACHE_DIR
from bucco.extract._io import get_text, record_run, write_parquet
from bucco.extract.savant import SOURCE
from bucco.extract.savant_pitches import parse_day

log = logging.getLogger(__name__)

MINOR_PITCHES_DIR = CACHE_DIR / "savant" / "minor_pitches"
SEARCH_URL = "https://baseballsavant.mlb.com/statcast-search-minors/csv"
FIRST_SEASON = 2021
LEVELS = ("AAA", "A")
SEASON_START = "03-25"
SEASON_END = "09-30"
MIN_GAMES = 300            # tracked regular-season games per season, all levels
CAP = 25_000


def day_params(day: str, level: str) -> dict:
    return {"all": "true", "type": "details", "player_type": "pitcher", "hfGT": "R|",
            "hfLevel": f"{level}|", "minors": "true",
            "game_date_gt": day, "game_date_lt": day}


def fetch_text(day: str, level: str, attempts: int = 6) -> str:
    """One day's CSV. A day without games comes back as the header alone; a body with no header
    at all is Savant throttling, so wait and ask again."""
    for k in range(attempts):
        text = get_text(SEARCH_URL, day_params(day, level), retries=7, timeout=180, pause=3.0)
        if text.strip():
            return text
        time.sleep(30 * (k + 1))
    raise RuntimeError(f"{day} {level}: empty responses from Savant {attempts} times")


def season_days(season: int) -> list[str]:
    days = pd.date_range(f"{season}-{SEASON_START}", f"{season}-{SEASON_END}")
    return [d.strftime("%Y-%m-%d") for d in days]


def fetch_season(season: int) -> pd.DataFrame:
    parts = MINOR_PITCHES_DIR / f"_days_{season}"
    parts.mkdir(parents=True, exist_ok=True)
    days = season_days(season)
    for i, day in enumerate(days, 1):
        for level in LEVELS:
            out = parts / f"{day}_{level}.parquet"
            if out.exists():
                continue
            df = parse_day(fetch_text(day, level))
            if len(df) >= CAP:
                raise RuntimeError(f"{day} {level}: {len(df)} rows, at Savant's cap")
            write_parquet(df.assign(level=level) if len(df) else df, out)
        if i % 20 == 0:
            log.info("%d minors: %d of %d days", season, i, len(days))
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
    if df.duplicated(["game_pk", "at_bat_number", "pitch_number"]).any():
        problems.append("duplicate pitches")
    if problems:
        raise ValueError(f"Savant minor-league pitches {season}: " + "; ".join(problems))


def extract_minor_pitches(seasons: list[int] | None = None, refresh: bool = False) -> None:
    """Minor-league pitch-by-pitch data, one file per season, from FIRST_SEASON through the
    last finished season (an unfinished one is skipped)."""
    today = pd.Timestamp.today()
    last = today.year if today >= pd.Timestamp(f"{today.year}-{SEASON_END}") else today.year - 1
    for season in seasons or range(FIRST_SEASON, last + 1):
        if not FIRST_SEASON <= season <= last:
            log.warning("Skipping %d: no finished minor-league Statcast season", season)
            continue
        out = MINOR_PITCHES_DIR / f"season={season}.parquet"
        if out.exists() and not refresh:
            log.info("Skipping %d: already saved (use --refresh to fetch again)", season)
            continue
        df = fetch_season(season)
        validate_season(df, season)
        write_parquet(df, out)
        record_run(SOURCE, "savant_minor_pitches", out, rows=len(df), season=season,
                   url=SEARCH_URL)
        shutil.rmtree(MINOR_PITCHES_DIR / f"_days_{season}")
        log.info("Saved %d minor-league Savant pitches for %d (%s)", len(df), season,
                 df["level"].value_counts().to_dict())
