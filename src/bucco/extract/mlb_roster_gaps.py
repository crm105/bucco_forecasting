"""MLB Stats API: players the Opening Day 40-man roster snapshot leaves out, recovered from
offseason transactions.

The API's dated 40-man roster (bucco.extract.mlb_rosters) is missing some players who were on it,
and so is every other view of its roster history: free agents who re-signed (Aaron Judge, 2023),
some on the injured list (Seiya Suzuki, 2023), and some with no move at all (Framber Valdez,
2022-2024). About 20-40 established players a season, worth 8-27 WAR league-wide.

For each season S, the candidates are players who played in the majors in S-1 or S-2 and are on
no team's dated 40-man for S. Each starts from the last Opening Day 40-man he is on (within
LOOKBACK seasons; none if he is on none) and replays every transaction since that Opening Day,
in-season moves included, up to S's first Opening Day:

- he leaves (no team): declared free agency, released, retired, outrighted, designated for
  assignment, returned (Rule 5), or signed by any team to a minor-league contract;
- he joins a team's 40-man: signed as a free agent to a major-league deal, traded to it, claimed
  off waivers by it, selected to its 40-man or recalled by it.

A player with a team at Opening Day is added to its roster as active (`status_code` A), on its
Opening Day date. So an unsigned free agent (last move: declared free agency) is not added. What
this can get wrong: a retirement or release the API never recorded.

Saved files (rebuildable, in the gitignored cache):
    data/cache/mlb_api/transactions/season=<year>.parquet   transactions from the previous
                                                            Opening Day to this one, raw
    data/cache/mlb_api/roster_gaps/season=<year>.parquet    players added, roster columns
"""

from __future__ import annotations

import logging
from datetime import date

import pandas as pd

from bucco.config import CACHE_DIR
from bucco.extract._io import get_json, record_run, utc_now_iso, write_parquet
from bucco.extract.mlb_api import BASE_URL
from bucco.extract.mlb_positions import team_ids
from bucco.extract.mlb_rosters import (
    COLUMNS,
    FIRST_SEASON,
    ROSTER_DIR,
    SCHEDULE_DIR,
    first_game_dates,
    snapshot_dates,
)

log = logging.getLogger(__name__)

SOURCE = "mlb_api"
TRANSACTION_DIR = CACHE_DIR / "mlb_api" / "transactions"
GAP_DIR = CACHE_DIR / "mlb_api" / "roster_gaps"
SEASON_ROSTER_DIR = CACHE_DIR / "mlb_api" / "season_rosters"
OPENING_GAME_DIR = CACHE_DIR / "mlb_api" / "opening_games"
BATTING_DIR = CACHE_DIR / "mlb_api" / "batting"
PITCHING_DIR = CACHE_DIR / "mlb_api" / "pitching"

LEAVES = {"DFA", "REL", "RET", "OUT", "DES", "RTN"}   # off the team's 40-man
JOINS = {"TR", "CLW", "SE", "CU"}                    # onto the receiving team's 40-man
LOOKBACK = 4                                         # seasons back to find his last roster
TX_COLUMNS = ["season", "id", "date", "mlbam_id", "to_team_id", "from_team_id", "type_code",
              "type_desc", "description", "fetched_at"]


def opening_day(season: int) -> date:
    """The season's first Opening Day (March 1 if its schedule is not saved)."""
    try:
        return min(first_game_dates(season).values())
    except RuntimeError:
        return date(season, 3, 1)


def fetch_transactions(season: int, today: date | None = None) -> pd.DataFrame:
    """Every MLB transaction from the season before's first Opening Day to this season's."""
    start = opening_day(season - 1)
    end = min(min(first_game_dates(season).values()), today or date.today())
    payload = get_json(f"{BASE_URL}/transactions",
                       params={"startDate": start.isoformat(), "endDate": end.isoformat(),
                               "sportId": 1})
    fetched_at = utc_now_iso()
    rows = [{"season": season, "id": t.get("id"), "date": t.get("date"),
             "mlbam_id": (t.get("person") or {}).get("id"),
             "to_team_id": (t.get("toTeam") or {}).get("id"),
             "from_team_id": (t.get("fromTeam") or {}).get("id"),
             "type_code": t.get("typeCode"), "type_desc": t.get("typeDesc"),
             "description": t.get("description"), "fetched_at": fetched_at}
            for t in payload.get("transactions", [])]
    return pd.DataFrame(rows, columns=TX_COLUMNS)


def team_at_opening_day(start_team: int | None, moves: pd.DataFrame) -> int | None:
    """The team whose 40-man a player is on after `moves` (date order), starting on start_team's
    (see the module notes)."""
    team = start_team
    for m in moves.itertuples(index=False):
        code, to = m.type_code, m.to_team_id
        if code == "SFA":
            minor = "minor league" in str(m.description).lower()
            team = None if minor or pd.isna(to) else int(to)
        elif code in JOINS and not pd.isna(to):
            team = int(to)
        elif code in LEAVES:
            team = None
    return team


def fetch_season_rosters(season: int) -> pd.DataFrame:
    """Every team's 40-man roster for the season as a whole (no date): season, team_id,
    mlbam_id, player_name, position. It lists players the dated roster misses, along with
    players who joined during the season, so it is only a pool of candidates."""
    rows = []
    for team in team_ids():
        payload = get_json(f"{BASE_URL}/teams/{team}/roster",
                           params={"rosterType": "40Man", "season": season})
        for p in payload.get("roster", []):
            rows.append({"season": season, "team_id": team, "mlbam_id": p["person"]["id"],
                         "player_name": p["person"].get("fullName"),
                         "position": p.get("position", {}).get("abbreviation")})
    return pd.DataFrame(rows, columns=["season", "team_id", "mlbam_id", "player_name",
                                       "position"])


def _joins(moves: pd.DataFrame, team: int) -> pd.Series:
    """Moves that put a player on `team`'s 40-man (see the module notes)."""
    major = ~moves["description"].astype(str).str.lower().str.contains("minor league")
    to = moves["to_team_id"] == team
    return to & (moves["type_code"].isin(JOINS) | ((moves["type_code"] == "SFA") & major))


def _leaves(moves: pd.DataFrame) -> pd.Series:
    minor = (moves["type_code"] == "SFA") & moves["description"].astype(str).str.lower() \
        .str.contains("minor league")
    return moves["type_code"].isin(LEAVES) | minor


def fetch_opening_games(season: int, schedule_dir=SCHEDULE_DIR) -> pd.DataFrame:
    """Each team's active players in its first regular-season game (its boxscore): season,
    team_id, mlbam_id, player_name, position. Active players are on the 40-man, and the list is
    fixed on Opening Day, so it catches players whose roster records the API lacks (Framber
    Valdez, 2022-2023, has no Astros roster entry before 2025)."""
    games = pd.read_parquet(schedule_dir / f"season={season}.parquet")
    games = games[games["status"].astype(str).str.lower().str.contains("final")] \
        if "status" in games else games
    rows = []
    for team in team_ids():
        mine = games[(games["home_team_id"] == team) | (games["away_team_id"] == team)]
        if mine.empty:
            continue
        first = mine.sort_values(["game_date", "game_pk"]).iloc[0]
        side = "home" if int(first["home_team_id"]) == team else "away"
        box = get_json(f"{BASE_URL}/game/{int(first['game_pk'])}/boxscore")
        for p in box["teams"][side].get("players", {}).values():
            if (p.get("status") or {}).get("code") != "A":
                continue
            person = p.get("person", {})
            rows.append({"season": season, "team_id": team, "mlbam_id": person.get("id"),
                         "player_name": person.get("fullName"),
                         "position": (p.get("position") or {}).get("abbreviation")})
    return pd.DataFrame(rows, columns=["season", "team_id", "mlbam_id", "player_name",
                                       "position"])


def recover(season: int, season_rosters: pd.DataFrame, dated: pd.DataFrame,
            transactions: pd.DataFrame, fetched_at: str,
            today: date | None = None, opening: pd.DataFrame | None = None) -> pd.DataFrame:
    """Players to add to season's Opening Day 40-man rosters (roster columns): on a team's
    season roster, not on any dated Opening Day roster, with no move onto that team after its
    Opening Day and no unreversed move off a 40-man before it (`transactions`: every move from
    the previous Opening Day to the end of this season)."""
    dates = snapshot_dates(season, today)
    listed = set(dated["mlbam_id"])
    cand = season_rosters[~season_rosters["mlbam_id"].isin(listed)] \
        .drop_duplicates(["team_id", "mlbam_id"])
    tx = transactions.dropna(subset=["mlbam_id"]).sort_values(["date", "id"])
    by_player = {int(k): g for k, g in tx.groupby("mlbam_id")}
    rows = []
    for c in cand.itertuples(index=False):
        team, pid = int(c.team_id), int(c.mlbam_id)
        if team not in dates:
            continue
        od = dates[team].isoformat()
        moves = by_player.get(pid, tx.iloc[:0])
        after, before = moves[moves["date"] > od], moves[moves["date"] <= od]
        if _joins(after, team).any():                  # joined during the season
            continue
        key = before[_joins(before, team) | _leaves(before)]
        if len(key) and _leaves(key).iloc[-1]:         # last pre-season move took him off
            continue
        rows.append({"season": season, "team_id": team, "snapshot_date": od, "mlbam_id": pid,
                     "player_name": c.player_name, "position": c.position, "status_code": "A",
                     "status_description": "Active (season roster, not on the dated one)",
                     "fetched_at": fetched_at})
    out = pd.DataFrame(rows, columns=COLUMNS)
    if opening is not None and len(opening):        # active in the team's first game
        have = listed | set(out["mlbam_id"])
        extra = opening[~opening["mlbam_id"].isin(have)].drop_duplicates("mlbam_id")
        extra = extra[extra["team_id"].isin(dates)]
        out = pd.concat([out, pd.DataFrame({
            "season": season, "team_id": extra["team_id"],
            "snapshot_date": extra["team_id"].map(lambda t: dates[int(t)].isoformat()),
            "mlbam_id": extra["mlbam_id"], "player_name": extra["player_name"],
            "position": extra["position"], "status_code": "A",
            "status_description": "Active (in the team's first game, not on the dated roster)",
            "fetched_at": fetched_at})], ignore_index=True)
    return out.drop_duplicates("mlbam_id", keep="first")   # on two teams' season rosters: first


def extract_roster_gaps(seasons: list[int] | None = None, refresh: bool = False,
                        today: date | None = None) -> None:
    """Fetch offseason transactions (one request a season) and save the players they put back
    on Opening Day 40-man rosters. Seasons that have not started are always fetched again."""
    today = today or date.today()
    available = sorted(int(p.stem.split("=")[1]) for p in SCHEDULE_DIR.glob("season=*.parquet"))
    for season in seasons if seasons else [s for s in available if s >= FIRST_SEASON]:
        roster_path = ROSTER_DIR / f"season={season}.parquet"
        if season not in available or not roster_path.exists():
            log.warning("Skipping %d: no schedule or roster saved", season)
            continue
        out = GAP_DIR / f"season={season}.parquet"
        upcoming = min(first_game_dates(season).values()) > today
        if out.exists() and not refresh and not upcoming:
            log.info("Skipping %d: already saved (use --refresh to fetch again)", season)
            continue
        for y in (season, season + 1):              # moves before and after Opening Day
            p = TRANSACTION_DIR / f"season={y}.parquet"
            if y in available and (not p.exists() or (y == season and (refresh or upcoming))):
                write_parquet(fetch_transactions(y, today), p)
        tx = pd.concat([pd.read_parquet(TRANSACTION_DIR / f"season={y}.parquet")
                        for y in (season, season + 1)
                        if (TRANSACTION_DIR / f"season={y}.parquet").exists()], ignore_index=True)
        sr_path = SEASON_ROSTER_DIR / f"season={season}.parquet"
        if refresh or upcoming or not sr_path.exists():
            write_parquet(fetch_season_rosters(season), sr_path)
        og_path = OPENING_GAME_DIR / f"season={season}.parquet"
        if not upcoming and (refresh or not og_path.exists()):
            write_parquet(fetch_opening_games(season), og_path)
        opening = pd.read_parquet(og_path) if og_path.exists() else None
        gaps = recover(season, pd.read_parquet(sr_path), pd.read_parquet(roster_path), tx,
                       utc_now_iso(), today, opening)
        write_parquet(gaps, out)
        record_run(SOURCE, "roster_gaps", out, rows=len(gaps), season=season,
                   url=f"{BASE_URL}/transactions")
        log.info("%d: %d players recovered for Opening Day rosters", season, len(gaps))
