"""Player-level inputs read from the database: preseason rosters (with what-if moves), outside
and Statcast defense, the outlook's park-fit inputs, and Steamer's projections for the
steamer_optimized benchmark."""

from __future__ import annotations

from functools import lru_cache

import duckdb
import pandas as pd

from bucco.config import DUCKDB_PATH
from bucco.models import player_value
from bucco.models.depth_chart_model import DepthChartModel, PlayerData

IL_SIMS = 50          # injury draws per team-season in the frontier's injured-list simulation


@lru_cache(maxsize=1)
def load_steamer_data(path=DUCKDB_PATH) -> PlayerData:
    """Steamer's player projections on Steamer's own team assignments: batters through the
    lineup optimizer, pitchers' innings as given (a raw list of every pitcher, as in 2013, goes
    through the depth chart)."""
    if not path.exists():
        raise RuntimeError(f"{path} not found. Run `bucco extract all` and `bucco build` first.")
    with duckdb.connect(str(path), read_only=True) as con:
        proj = con.execute("select * from marts.player_projections where source = 'steamer' "
                           "and team_id is not null and mlbam_id is not null").df()
        positions = con.sql("select season, mlbam_id, position, games "
                            "from marts.player_position_games").df()
        matchups = con.sql("select season, team_id, opponent_id, games "
                           "from marts.team_matchups").df()
    batters = proj[proj["player_type"] == "batter"].rename(
        columns={"plate_appearances": "pa", "bsr_runs": "bsr"})
    pitchers = proj[proj["player_type"] == "pitcher"].rename(
        columns={"innings_pitched": "ip", "games_started": "gs"})
    return PlayerData(batters, pitchers, positions, source="Steamer",
                      matchups=matchups)


def make_steamer_optimized_model() -> DepthChartModel:
    """Factory for the registry: the outside benchmark, Steamer through our lineup optimizer."""
    return DepthChartModel(load_steamer_data(), name="steamer_optimized")


FIELDING_SOURCES = ("steamer", "zips")    # whose projected Def hitters borrow


def external_def_rates(sources: tuple[str, ...] = FIELDING_SOURCES,
                       path=DUCKDB_PATH) -> pd.DataFrame:
    """season, mlbam_id, def_rate: the mean over `sources` of each batter's projected Def per
    PA, over the sources that project him (any team or none). The files are made before
    Opening Day, so the target season's may be used."""
    with duckdb.connect(str(path), read_only=True) as con:
        rows = con.execute(
            "select source, season, mlbam_id, def_runs / plate_appearances as def_rate "
            "from marts.player_projections where player_type = 'batter' "
            "and mlbam_id is not null and plate_appearances > 0 and def_runs is not null "
            "and source in (select unnest(?)) "
            "qualify row_number() over (partition by source, season, mlbam_id "
            "order by plate_appearances desc) = 1", [list(sources)]).df()
    return rows.groupby(["season", "mlbam_id"], as_index=False)["def_rate"].mean()


FIELDING_WEIGHTS = (3.0, 2.0, 1.0)      # last season first; see docs/R&D/fielding.md
FIELDING_REG_PA = 1000.0                # PA of league-average (0) fielding added in


def statcast_fielding_rates(path=DUCKDB_PATH, weights: tuple = FIELDING_WEIGHTS,
                            reg_pa: float = FIELDING_REG_PA) -> pd.DataFrame:
    """season (target), mlbam_id, fld_rate: each batter's Statcast fielding run value per PA
    over the three seasons before (`weights`, last first), with `reg_pa` PA of zero added in. For
    target seasons with at least one fielding season before (from 2017), batters with any."""
    with duckdb.connect(str(path), read_only=True) as con:
        hist = con.sql("select f.season, f.mlbam_id, f.fielding_runs, b.pa "
                       "from staging.stg_savant__fielding f join marts.player_batting_seasons b "
                       "using (season, mlbam_id) where not b.is_pitcher and b.pa > 0").df()
    parts = []
    for k, w in enumerate(weights, 1):
        parts.append(hist.assign(season=hist["season"] + k,
                                 runs=w * hist["fielding_runs"], wpa=w * hist["pa"]))
    tot = pd.concat(parts).groupby(["season", "mlbam_id"], as_index=False)[["runs", "wpa"]].sum()
    tot["fld_rate"] = tot["runs"] / (tot["wpa"] + reg_pa)
    return tot[["season", "mlbam_id", "fld_rate"]]


DRS_REG_PA = 1500.0          # PA of league-average (0) DRS added in; see docs/R&D/fielding.md
DRS_WEIGHT = 0.5             # share of a non-catcher's fielding projection taken from DRS
CATCHER_SHARE = 0.5          # share of his games at catcher, last three seasons, to count as one


def drs_fielding_rates(path=DUCKDB_PATH, weights: tuple = FIELDING_WEIGHTS,
                       reg_pa: float = DRS_REG_PA) -> pd.DataFrame:
    """season (target), mlbam_id, drs_rate, is_catcher: each batter's Defensive Runs Saved per
    PA (Baseball-Reference, centered on the league's rate each season) over the three seasons
    before (`weights`, last first), with `reg_pa` PA of zero added in; a season he batted with
    no DRS row counts 0. is_catcher: at least CATCHER_SHARE of his games in those seasons at
    catcher (Baseball-Reference's catcher DRS has no framing, so catchers keep Statcast's)."""
    with duckdb.connect(str(path), read_only=True) as con:
        hist = con.sql("select b.season, b.mlbam_id, b.pa, coalesce(d.drs_runs, 0) as drs "
                       "from marts.player_batting_seasons b left join staging.stg_bref__fielding d "
                       "using (season, mlbam_id) where not b.is_pitcher and b.pa > 0 "
                       "and b.season >= 2003").df()
        games = con.sql("select season, mlbam_id, sum(games) as games, "
                        "sum(case when position = 'C' then games else 0 end) as c_games "
                        "from marts.player_position_games group by 1, 2").df()
    league = hist.groupby("season")["drs"].sum() / hist.groupby("season")["pa"].sum()
    hist["drs"] = hist["drs"] - hist["pa"] * hist["season"].map(league)
    parts = []
    for k, w in enumerate(weights, 1):
        parts.append(hist.assign(season=hist["season"] + k, runs=w * hist["drs"],
                                 wpa=w * hist["pa"]))
    tot = pd.concat(parts).groupby(["season", "mlbam_id"], as_index=False)[["runs", "wpa"]].sum()
    tot["drs_rate"] = tot["runs"] / (tot["wpa"] + reg_pa)
    g = pd.concat([games.assign(season=games["season"] + k) for k in range(1, len(weights) + 1)])
    g = g.groupby(["season", "mlbam_id"], as_index=False)[["games", "c_games"]].sum()
    g["is_catcher"] = g["c_games"] >= CATCHER_SHARE * g["games"].where(g["games"] > 0)
    tot = tot.merge(g[["season", "mlbam_id", "is_catcher"]], on=["season", "mlbam_id"],
                    how="left")
    tot["is_catcher"] = tot["is_catcher"].fillna(False).astype(bool)
    return tot[["season", "mlbam_id", "drs_rate", "is_catcher"]]


PLAY_REG_PA = 2000.0         # PA of zero play-level fielding added in; docs/R&D/fielding_play_model.md
OUTFIELD = (7, 8, 9)


def play_fielding_rates(path=DUCKDB_PATH, weights: tuple = FIELDING_WEIGHTS,
                        reg_pa: float = PLAY_REG_PA, plays=None) -> pd.DataFrame:
    """season (target), mlbam_id, play_rate, of_share: each batter's play-level fielding runs
    per PA (scripts/fielding_play_model/plays_v2.py, the model with the ballpark; teammates'
    outs cost nothing) over the three seasons before (`weights`, last first) with `reg_pa` PA of
    zero added in, and his weighted share of fielding chances in the outfield. Seasons before
    the plays file (2016) or players with no plays are absent. `plays`: the plays file, read
    from the derived cache when None."""
    from bucco.config import CACHE_DIR

    if plays is None:
        plays = pd.read_parquet(CACHE_DIR / "derived" / "fielding_plays_v2.parquet",
                                columns=["season", "mlbam_id", "pos", "made", "out", "q_park",
                                         "pout_park", "opp"])
    credit = (plays["made"] * (1.0 - plays["pout_park"])).where(plays["out"] == 1,
                                                                 -plays["q_park"])
    if "adj" in plays:      # thrower/receiver split of infield throws (receiving_split.py)
        credit = credit + plays["adj"].fillna(0.0)
    p = plays.assign(runs=0.8 * credit,
                     of_opp=plays["opp"].where(plays["pos"].isin(OUTFIELD), 0.0))
    per = p.groupby(["season", "mlbam_id"], as_index=False)[["runs", "opp", "of_opp"]].sum()
    with duckdb.connect(str(path), read_only=True) as con:
        pa = con.sql("select season, mlbam_id, pa from marts.player_batting_seasons "
                     "where not is_pitcher and pa > 0").df()
    per = per.merge(pa, on=["season", "mlbam_id"])
    parts = [per.assign(season=per["season"] + k, runs=w * per["runs"], wpa=w * per["pa"],
                        opp=w * per["opp"], of_opp=w * per["of_opp"])
             for k, w in enumerate(weights, 1)]
    tot = pd.concat(parts).groupby(["season", "mlbam_id"], as_index=False)[
        ["runs", "wpa", "opp", "of_opp"]].sum()
    tot["play_rate"] = tot["runs"] / (tot["wpa"] + reg_pa)
    tot["of_share"] = tot["of_opp"] / tot["opp"].where(tot["opp"] > 0)
    return tot[["season", "mlbam_id", "play_rate", "of_share"]].fillna({"of_share": 0.0})


@lru_cache(maxsize=1)
def park_fit_inputs(path=DUCKDB_PATH) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(batter profiles, team parks, league constants) for the outlook's park fit. Team parks for
    season S are the side factors through S - 1 at the ballpark the team plays in during S (from
    the schedule, so known before Opening Day); a team in a new ballpark gets none (neutral)."""
    with duckdb.connect(str(path), read_only=True) as con:
        league = con.sql("select * from marts.league_seasons").df()
        frame = con.sql("select f.*, p.bats from marts.batter_projection_frame f "
                        "left join staging.stg_mlb__people p using (mlbam_id)").df()
        parks = con.sql(
            "select hp.season, hp.team_id, pf.* exclude (season, team_id, venue_id, venue_name, "
            "seasons_pooled) from intermediate.int__team_home_parks hp "
            "join marts.park_factors_by_side pf on pf.team_id = hp.team_id "
            "and pf.season = hp.season - 1 and pf.venue_id = hp.venue_id").df()
    return player_value.batter_profiles(frame, league), parks, league


ROSTER_SOURCES = ("mlb", "mlb_org")


_ROSTER_MOVES: pd.DataFrame | None = None


def set_roster_moves(moves: pd.DataFrame | None) -> None:
    """What-if roster moves applied to every `preseason_rosters` result from now on (None:
    none): season, player_type, mlbam_id, team_id, one row per move; a missing team_id releases
    the player."""
    global _ROSTER_MOVES
    _ROSTER_MOVES = None if moves is None or moves.empty else moves.copy()


def _with_moves(roster: pd.DataFrame) -> pd.DataFrame:
    """`roster` with _ROSTER_MOVES: each moved player's rows for that season and type replaced
    by one on his new team, dated like the season's other rows."""
    m = _ROSTER_MOVES
    if m is None:
        return roster
    moved = set(zip(m["season"], m["player_type"], m["mlbam_id"], strict=True))
    keep = roster[[k not in moved for k in zip(roster["season"], roster["player_type"],
                                               roster["mlbam_id"], strict=True)]]
    add = m.dropna(subset=["team_id"]).astype({"team_id": int})
    add = add.assign(as_of_date=add["season"].map(roster.groupby("season")["as_of_date"].min()))
    return pd.concat([keep, add[list(keep.columns)]], ignore_index=True)


def preseason_rosters(roster_source: str = "mlb", path=DUCKDB_PATH) -> pd.DataFrame:
    """`_preseason_rosters` with any what-if moves (`set_roster_moves`)."""
    return _with_moves(_preseason_rosters(roster_source, path))


def _preseason_rosters(roster_source: str = "mlb", path=DUCKDB_PATH) -> pd.DataFrame:
    """Preseason rosters: season, player_type, mlbam_id, team_id, as_of_date. "mlb": each team's
    Opening Day 40-man roster from the MLB Stats API (marts.player_preseason_status, from 2009),
    pitchers by roster position (two-way players are both). "mlb_org": the same plus each
    organization's minor-league depth (marts.organization_depth: last season's affiliates), less
    anyone on a 40-man roster that Opening Day."""
    if roster_source not in ROSTER_SOURCES:
        raise ValueError(f"roster_source must be one of {ROSTER_SOURCES}, not {roster_source!r}")
    with duckdb.connect(str(path), read_only=True) as con:
        status = con.sql("select season, mlbam_id, team_id, snapshot_date as as_of_date, "
                         "position from marts.player_preseason_status").df()
    # each team's snapshot is its own Opening Day; date them all to the season's first, so a
    # forecast made on Opening Day keeps teams that open later (the openers abroad)
    status["as_of_date"] = status.groupby("season")["as_of_date"].transform("min")
    keep = ["season", "player_type", "mlbam_id", "team_id", "as_of_date"]
    pitchers = status[status["position"].isin(["P", "TWP"])].assign(player_type="pitcher")
    batters = status[status["position"] != "P"].assign(player_type="batter")
    roster = pd.concat([batters[keep], pitchers[keep]], ignore_index=True)
    if roster_source == "mlb_org":
        with duckdb.connect(str(path), read_only=True) as con:
            depth = con.sql("select season, mlbam_id, team_id, player_type "
                            "from marts.organization_depth").df()
        on_40 = set(zip(status["season"], status["mlbam_id"], strict=True))
        depth = depth[[k not in on_40 for k in zip(depth["season"], depth["mlbam_id"],
                                                   strict=True)]]
        depth = depth[depth["season"].isin(set(status["season"]))]
        dates = status.groupby("season")["as_of_date"].first()
        depth = depth.assign(as_of_date=depth["season"].map(dates).to_numpy())
        roster = pd.concat([roster, depth[keep]], ignore_index=True)
    return roster


def on_rosters(projections: pd.DataFrame, roster: pd.DataFrame, player_type: str) -> pd.DataFrame:
    """Projections of the players on a preseason roster, with their team."""
    rows = roster[roster["player_type"] == player_type].drop(columns="player_type")
    return projections.merge(rows, on=["season", "mlbam_id"])
