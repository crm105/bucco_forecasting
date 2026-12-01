"""Baseball-Reference's WAR batting table: fielding runs from Defensive Runs Saved.

One request: Baseball-Reference publishes the inputs of its WAR as a download
(https://www.baseball-reference.com/data/war_daily_bat.txt; columns explained at
https://www.baseball-reference.com/about/war_explained_glossary.shtml). Its fielding runs
(`runs_field`) are Sports Info Solutions' Defensive Runs Saved from 2003, Total Zone before, so
only seasons from FIRST_SEASON are kept. One row per player, season and team stint (the current
season may come as one row per player), pitchers included (`is_pitcher`).

DRS is a second measure of fielding next to Statcast's fielding run value (bucco.extract.savant):
charted from video by SIS rather than tracked, so their errors are partly independent.

Kept: PA, games, innings in the field, fielding runs (total, infield, outfield, catcher, good
and bad plays) and the positional adjustment, all in runs.

Saved file (rebuildable, so it lives in the gitignored cache):
    data/cache/bref/war_batting.parquet
"""

from __future__ import annotations

import io
import logging

import pandas as pd

from bucco.config import CACHE_DIR
from bucco.extract._io import get_text, record_run, utc_now_iso, write_parquet

log = logging.getLogger(__name__)

SOURCE = "baseball_reference"
URL = "https://www.baseball-reference.com/data/war_daily_bat.txt"
OUTPUT_PATH = CACHE_DIR / "bref" / "war_batting.parquet"
FIRST_SEASON = 2003           # DRS from here; Total Zone before
RUNS = {"runs_field": "fielding_runs", "runs_infield": "infield_runs",
        "runs_outfield": "outfield_runs", "runs_catcher": "catcher_runs",
        "runs_good_plays": "good_plays_runs", "runs_position": "position_runs"}
COLUMNS = ["season", "mlbam_id", "bref_id", "player_name", "team", "stint", "is_pitcher", "pa",
           "games", "innings", *RUNS.values(), "fetched_at"]
MIN_PA = 60_000               # plate appearances in a season (2020: about 66,000)
MIN_ID_SHARE = 0.99           # rows with an MLBAM id
MIN_FIELD_SHARE = 0.99        # rows with fielding runs


def parse_war(text: str, fetched_at: str) -> pd.DataFrame:
    """The WAR batting CSV to our columns, seasons from FIRST_SEASON. 'NULL' is missing."""
    df = pd.read_csv(io.StringIO(text), na_values=["NULL"], low_memory=False)
    df = df[df["year_ID"] >= FIRST_SEASON]
    out = pd.DataFrame({
        "season": df["year_ID"].astype("int64"),
        "mlbam_id": pd.to_numeric(df["mlb_ID"], errors="coerce").astype("Int64"),
        "bref_id": df["player_ID"].astype(str),
        "player_name": df["name_common"].astype(str),
        "team": df["team_ID"].astype(str),
        "stint": pd.to_numeric(df["stint_ID"], errors="coerce").astype("Int64"),
        "is_pitcher": df["pitcher"].eq("Y"),
        "pa": pd.to_numeric(df["PA"], errors="coerce").fillna(0).astype("int64"),
        "games": pd.to_numeric(df["G"], errors="coerce").fillna(0).astype("int64"),
        "innings": pd.to_numeric(df["Inn"], errors="coerce"),
    })
    for raw, ours in RUNS.items():
        out[ours] = pd.to_numeric(df[raw], errors="coerce")
    out["fetched_at"] = fetched_at
    return out[COLUMNS].reset_index(drop=True)


def validate_war(df: pd.DataFrame, seasons: list[int]) -> None:
    """Every expected season present with a full season's PA, ids and fielding runs on almost
    every row, and no player-stint twice."""
    problems = []
    for season in seasons:
        rows = df[df["season"] == season]
        if rows["pa"].sum() < MIN_PA:
            problems.append(f"{season}: only {int(rows['pa'].sum()):,} PA")
            continue
        if rows["mlbam_id"].notna().mean() < MIN_ID_SHARE:
            problems.append(f"{season}: {rows['mlbam_id'].isna().sum()} rows with no MLBAM id")
        if rows["fielding_runs"].notna().mean() < MIN_FIELD_SHARE:
            problems.append(f"{season}: {rows['fielding_runs'].isna().sum()} rows with no "
                            "fielding runs")
    if df.duplicated(["season", "bref_id", "stint"]).any():
        problems.append("a player-stint appears twice")
    if problems:
        raise ValueError("Baseball-Reference WAR table failed checks: " + "; ".join(problems))


def extract_war(seasons: list[int] | None = None, refresh: bool = False) -> None:
    """Download the table (all seasons in one file) and check `seasons` (default: from
    FIRST_SEASON through the latest in the file)."""
    if OUTPUT_PATH.exists() and not refresh:
        log.info("Skipping Baseball-Reference WAR: already saved (use --refresh to fetch again)")
        return
    df = parse_war(get_text(URL, pause=3.0), utc_now_iso())
    check = seasons or list(range(FIRST_SEASON, int(df["season"].max()) + 1))
    validate_war(df, check)
    write_parquet(df, OUTPUT_PATH)
    record_run(SOURCE, "bref_war_batting", OUTPUT_PATH, rows=len(df), url=URL)
    log.info("Saved %d Baseball-Reference WAR rows (%d-%d)", len(df), df["season"].min(),
             df["season"].max())
