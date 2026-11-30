"""MLB Stats API: players' season lines before and after the All-Star break.

Two league-wide requests per season (hitting and pitching, situation codes `preas` and
`posas`). One row per player, group and half ("first", "second"), with the counts the learned
models use: for batters PA, at-bats, hits by type, walks, hit by pitch, strikeouts, steals, sac
flies and games; for pitchers batters faced, outs, starts, games, strikeouts, walks, hit
batsmen, home runs and ground and air outs. A traded player's line covers all his teams.

Saved files (rebuildable, so they live in the gitignored cache):
    data/cache/mlb_api/half_splits/season=<year>.parquet
"""

from __future__ import annotations

import logging

import pandas as pd

from bucco.config import CACHE_DIR
from bucco.extract._io import get_json, record_run, utc_now_iso, write_parquet
from bucco.extract.mlb_api import BASE_URL, SEASONS_PATH, completed_seasons, extract_seasons

log = logging.getLogger(__name__)

SOURCE = "mlb_api"
HALF_DIR = CACHE_DIR / "mlb_api" / "half_splits"
STATS_LIMIT = 10_000
HALVES = {"preas": "first", "posas": "second"}
GROUPS = {"hitting": "batting", "pitching": "pitching"}
# API stat -> our column; a column missing from one group is left empty for it
STATS = {"plateAppearances": "pa", "battersFaced": "bf", "atBats": "ab", "hits": "h",
         "doubles": "doubles", "triples": "triples", "homeRuns": "hr", "baseOnBalls": "bb",
         "intentionalWalks": "ibb", "hitByPitch": "hbp", "strikeOuts": "so",
         "stolenBases": "sb", "sacFlies": "sf", "gamesPlayed": "games", "outs": "outs",
         "gamesStarted": "gs", "groundOuts": "ground_outs", "airOuts": "air_outs"}
KEEP = {"batting": ["pa", "ab", "h", "doubles", "triples", "hr", "bb", "ibb", "hbp", "so", "sb",
                    "sf", "games"],
        "pitching": ["bf", "outs", "gs", "games", "so", "bb", "ibb", "hbp", "hr", "ground_outs",
                     "air_outs"]}
COLUMNS = ["season", "mlbam_id", "group", "half", "last_team_id",
           *dict.fromkeys(KEEP["batting"] + KEEP["pitching"]), "fetched_at"]
SHARE_RANGE = (0.45, 0.65)      # the first half's share of a season's PA (the break is mid-July)


def parse_half_splits(payload: dict, season: int, group: str, fetched_at: str) -> list[dict]:
    rows = []
    for block in payload.get("stats") or []:
        for split in block.get("splits") or []:
            code = (split.get("split") or {}).get("code")
            if code not in HALVES:
                continue
            stat = split["stat"]
            row = {"season": season, "mlbam_id": split["player"]["id"], "group": group,
                   "half": HALVES[code], "last_team_id": (split.get("team") or {}).get("id")}
            row.update({ours: int(stat.get(api) or 0) for api, ours in STATS.items()
                        if ours in KEEP[group]})
            row["fetched_at"] = fetched_at
            rows.append(row)
    return rows


def fetch_half_splits(season: int) -> pd.DataFrame:
    fetched_at = utc_now_iso()
    rows: list[dict] = []
    for api_group, group in GROUPS.items():
        params = {"stats": "statSplits", "group": api_group, "sitCodes": ",".join(HALVES),
                  "season": season, "sportId": 1, "playerPool": "ALL", "limit": STATS_LIMIT,
                  "gameType": "R"}
        rows += parse_half_splits(get_json(f"{BASE_URL}/stats", params=params), season, group,
                                  fetched_at)
    return pd.DataFrame(rows, columns=COLUMNS)


def validate_half_splits(df: pd.DataFrame, season: int) -> None:
    """Both halves of both groups present, no player twice in a half, at least 60,000 PA, the
    first half's share of PA within SHARE_RANGE (2020 had no All-Star break: skipped), and
    batters' PA within 0.5% of pitchers' batters faced in each half."""
    problems = []
    if len(df) >= STATS_LIMIT:
        problems.append(f"{len(df)} rows reaches the request limit; some are missing")
    if df.duplicated(["mlbam_id", "group", "half"]).any():
        problems.append("a player appears twice in one half")
    pa = df[df["group"] == "batting"].groupby("half")["pa"].sum()
    bf = df[df["group"] == "pitching"].groupby("half")["bf"].sum()
    total = pa.sum()
    if season != 2020:
        if set(pa.index) != set(HALVES.values()) or set(bf.index) != set(HALVES.values()):
            problems.append("a half is missing")
        elif not SHARE_RANGE[0] <= pa["first"] / total <= SHARE_RANGE[1]:
            problems.append(f"first half has {pa['first'] / total:.0%} of PA")
        else:
            for h in HALVES.values():
                if abs(pa[h] - bf[h]) > 0.005 * pa[h]:
                    problems.append(f"{h} half: PA {pa[h]:,} vs batters faced {bf[h]:,}")
    if total < 60_000 and season != 2020:
        problems.append(f"only {total:,} plate appearances")
    if problems:
        raise ValueError(f"Half splits for {season} failed checks: " + "; ".join(problems))


def extract_half_splits(seasons: list[int] | None = None, refresh: bool = False) -> None:
    """Pre- and post-All-Star lines for completed seasons, one file per season."""
    if not SEASONS_PATH.exists():
        extract_seasons()
    available = completed_seasons(pd.read_parquet(SEASONS_PATH))
    for season in seasons if seasons else available:
        if season not in available:
            log.warning("Skipping %d: not a completed season in the calendar", season)
            continue
        out = HALF_DIR / f"season={season}.parquet"
        if out.exists() and not refresh:
            log.info("Skipping %d: already saved (use --refresh to fetch again)", season)
            continue
        df = fetch_half_splits(season)
        validate_half_splits(df, season)
        write_parquet(df, out)
        record_run(SOURCE, "half_splits", out, rows=len(df), season=season,
                   url=f"{BASE_URL}/stats?stats=statSplits&sitCodes=preas,posas")
        log.info("Saved %d half-season rows for %d", len(df), season)
