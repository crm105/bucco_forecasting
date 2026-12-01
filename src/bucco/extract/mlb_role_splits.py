"""MLB Stats API: pitchers' season lines as a starter and as a reliever.

One league-wide request per season (pitching, situation codes `sp` and `rp`). One row per
pitcher and role ("starter", "reliever") with games, starts, outs and batters faced. It tells an
opener (a reliever who starts and pitches an inning) from a starter: Mason Montgomery's five
2026 starts were five innings in all.

Saved files (rebuildable, so they live in the gitignored cache):
    data/cache/mlb_api/role_splits/season=<year>.parquet
"""

from __future__ import annotations

import logging

import pandas as pd

from bucco.config import CACHE_DIR
from bucco.extract._io import get_json, record_run, utc_now_iso, write_parquet
from bucco.extract.mlb_api import BASE_URL, SEASONS_PATH, completed_seasons, extract_seasons

log = logging.getLogger(__name__)

SOURCE = "mlb_api"
ROLE_DIR = CACHE_DIR / "mlb_api" / "role_splits"
STATS_LIMIT = 10_000
ROLES = {"sp": "starter", "rp": "reliever"}
COLUMNS = ["season", "mlbam_id", "role", "games", "gs", "outs", "bf", "fetched_at"]


def parse_role_splits(payload: dict, season: int, fetched_at: str) -> list[dict]:
    rows = []
    for block in payload.get("stats") or []:
        for split in block.get("splits") or []:
            code = (split.get("split") or {}).get("code")
            if code not in ROLES:
                continue
            stat = split["stat"]
            rows.append({"season": season, "mlbam_id": split["player"]["id"], "role": ROLES[code],
                         "games": int(stat.get("gamesPlayed") or 0),
                         "gs": int(stat.get("gamesStarted") or 0),
                         "outs": int(stat.get("outs") or 0),
                         "bf": int(stat.get("battersFaced") or 0), "fetched_at": fetched_at})
    return rows


def fetch_role_splits(season: int) -> pd.DataFrame:
    params = {"stats": "statSplits", "group": "pitching", "sitCodes": ",".join(ROLES),
              "season": season, "sportId": 1, "playerPool": "ALL", "limit": STATS_LIMIT,
              "gameType": "R"}
    return pd.DataFrame(parse_role_splits(get_json(f"{BASE_URL}/stats", params=params), season,
                                          utc_now_iso()), columns=COLUMNS)


def validate_role_splits(df: pd.DataFrame, season: int) -> None:
    """Both roles present, no pitcher twice in a role, every start in the starter line (a
    reliever line has none), and two starts per game: between 23 and 29 per 1,000 batters faced
    (4,858 starts in a 162-game season's ~185,000 batters faced)."""
    problems = []
    if len(df) >= STATS_LIMIT:
        problems.append(f"{len(df)} rows reaches the request limit; some are missing")
    if set(df["role"]) != set(ROLES.values()):
        problems.append(f"roles present: {sorted(set(df['role']))}")
    if df.duplicated(["mlbam_id", "role"]).any():
        problems.append("a pitcher appears twice in one role")
    if (df.loc[df["role"] == "reliever", "gs"] > 0).any():
        problems.append("a reliever line has starts")
    starts, bf = df["gs"].sum(), df["bf"].sum()
    if bf and not 23.0 <= starts / bf * 1000 <= 29.0:
        problems.append(f"{starts:,} starts for {bf:,} batters faced")
    if problems:
        raise ValueError(f"Role splits for {season} failed checks: " + "; ".join(problems))


def extract_role_splits(seasons: list[int] | None = None, refresh: bool = False) -> None:
    """Starter and reliever lines for completed seasons, one file per season."""
    if not SEASONS_PATH.exists():
        extract_seasons()
    available = completed_seasons(pd.read_parquet(SEASONS_PATH))
    for season in seasons if seasons else available:
        if season not in available:
            log.warning("Skipping %d: not a completed season in the calendar", season)
            continue
        out = ROLE_DIR / f"season={season}.parquet"
        if out.exists() and not refresh:
            log.info("Skipping %d: already saved (use --refresh to fetch again)", season)
            continue
        df = fetch_role_splits(season)
        validate_role_splits(df, season)
        write_parquet(df, out)
        record_run(SOURCE, "role_splits", out, rows=len(df), season=season,
                   url=f"{BASE_URL}/stats?stats=statSplits&sitCodes=sp,rp")
        log.info("Saved %d starter and reliever rows for %d", len(df), season)
