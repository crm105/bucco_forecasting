"""Gather everything a team outlook shows into one plain dictionary. No HTML in this module.

The outlook explains one team's forecast from a player-projection model (for example
`steamer_optimized`): where its value comes from position by position, how it compares with the
league and its division, and which unsigned players would help most. Every number is computed
here from the database and the projection files, so the page can be rebuilt at any time
(`bucco outlook`). See docs/R&D/lineup_optimizer.md for the lineup optimizer it relies on.

Batting comes from the lineup optimizer (every team fills the same PA at every position).
Pitching is what the forecast uses: the projection as given for Steamer, and the depth chart's
innings for our own Marcel projections (which list every pitcher with his own innings), or the
staff optimizer's for `marcel_staff_optimized`. For Marcel, rosters and the unsigned list come
from the Steamer file; every number is Marcel's. For `marcel_ml_hitter_pa`, whose forecast takes
hitters' learned PA as given, the lineup optimizer still decides who plays where, but no rostered
hitter gets more PA than the learned model expects (`pa_cap`), so the page follows the forecast's
playing time. For `marcel_ml_il_sim`, whose forecast averages lineups and staffs over simulated
injured-list draws (bucco.models.injury_sim), the page shows those averages: each batter's mean PA
at each position and each pitcher's mean innings in the rotation and the bullpen; free agents are
still valued by re-optimizing the team's lineup once.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from bucco.config import DUCKDB_PATH
from bucco.evaluate.metrics import Z_80
from bucco.extract.projections import INPUT_DIR
from bucco.models import lineup_optimizer as lo
from bucco.models import marcel
from bucco.models import staff_optimizer as so
from bucco.models.base import GAMES
from bucco.models.scenario import compare_lineups, unsigned_players
from bucco.models.schedule import neutral_from_adjusted

# Current alignment (since 2013). Abbreviations as in the teams seed.
DIVISIONS = {
    "AL East": ["BAL", "BOS", "NYY", "TB", "TOR"],
    "AL Central": ["CLE", "CWS", "DET", "KC", "MIN"],
    "AL West": ["ATH", "HOU", "LAA", "SEA", "TEX"],
    "NL East": ["ATL", "MIA", "NYM", "PHI", "WSH"],
    "NL Central": ["CHC", "CIN", "MIL", "PIT", "STL"],
    "NL West": ["AZ", "COL", "LAD", "SD", "SF"],
}
MODEL_SOURCE = {"steamer_optimized": "steamer", "steamer": "steamer", "depth_chart": "zips",
                "marcel_park_optimized": "marcel_park_fielding",
                "marcel_staff_optimized": "marcel_staff", "marcel_ml_pitchers": "marcel_ml",
                "marcel_ml_hitter_pa": "marcel_ml_pa", "marcel_ml_il_sim": "marcel_ml_il",
                "marcel_ml_il_sim_own": "marcel_ml_il_own", "ml_il_sim": "ml_il",
                "ml_il_sim_depth": "ml_il", "ml_il_sim_depth_steamer": "ml_il_steamer"}
# Marcel source -> (aging, what rates are shrunk toward, park-neutral, fielding from Steamer
# and ZiPS, pitcher innings, availability from Opening Day 40-man status, weight of minor-league
# PA, rookies from minor-league history, weight of minor-league batters faced[, pitchers' runs
# regressed by part: marcel.COMPONENT_REG_BF, preseason rosters]), as in the models
_NONE = ("none", 0.0, False, 0.0)
MARCEL_SETTINGS = {"marcel_park": (True, "fitted", True, False, "marcel", *_NONE),
                   "marcel_park_fielding": (True, "fitted", True, True, "marcel", *_NONE),
                   "marcel_staff": (True, "fitted", True, True, "baseline", "absolute", 0.5,
                                    True, 0.5, tuple(marcel.COMPONENT_REG_BF[p]
                                                     for p in marcel.COMPONENTS), "mlb")}
# the learned models' Marcel inputs add our own Statcast fielding (STAFF_SETTINGS)
MARCEL_SETTINGS["marcel_ml"] = (*MARCEL_SETTINGS["marcel_staff"], True)
MARCEL_SETTINGS["marcel_ml_pa"] = MARCEL_SETTINGS["marcel_ml"]
MARCEL_SETTINGS["marcel_ml_il"] = MARCEL_SETTINGS["marcel_ml"]
MARCEL_SETTINGS["marcel_ml_il_own"] = MARCEL_SETTINGS["marcel_ml"]
# sources whose learned models were fitted on history alone (PREDICTIONS_OWN)
OWN_LEARNED = {"marcel_ml_il_own"}
# learned models alone, no Marcel (bucco.models.ml.projections): `learned_rows`
LEARNED = {"ml_il", "ml_il_steamer"}
# learned sources whose rates are averaged with Steamer's (bucco.models.ml.steamer_blend)
STEAMER_BLENDED = {"ml_il_steamer"}
# sources with learned pitcher innings and rates (ml.pitchers)
ML_PITCHERS = {"marcel_ml", "marcel_ml_pa", "marcel_ml_il", "marcel_ml_il_own"}
# learned hitter PA (ml.hitters), each one's cap in the lineup
ML_HITTERS = {"marcel_ml_pa", "marcel_ml_il", "marcel_ml_il_own", "ml_il", "ml_il_steamer"}
STAFF_OPTIMIZED = {"marcel_staff", "marcel_ml", "marcel_ml_pa", "marcel_ml_il",
                   "marcel_ml_il_own", "ml_il", "ml_il_steamer"}
# closer and setup WAR weighted (STAFF_SETTINGS)
LEVERAGE_SOURCES = {"marcel_ml", "marcel_ml_pa", "marcel_ml_il", "marcel_ml_il_own", "ml_il", "ml_il_steamer"}
# lineups and staffs averaged over injured-list draws: taken from the model's own run
SIMULATED = {"marcel_ml_il", "marcel_ml_il_own", "ml_il", "ml_il_steamer"}
# lineup optimizer settings by source, as in the models (default: the absolute curve)
OPTIMIZER_OPTIONS = {"marcel_staff": lo.RELATIVE, "marcel_ml": lo.RELATIVE,
                     "marcel_ml_pa": lo.RELATIVE,
                     "marcel_ml_il": {**lo.RELATIVE, "dh_age": lo.DH_AGE_CREDIT},
                     "marcel_ml_il_own": {**lo.RELATIVE, "dh_age": lo.DH_AGE_CREDIT},
                     "ml_il": {**lo.RELATIVE, "dh_age": lo.DH_AGE_CREDIT},
                     "ml_il_steamer": {**lo.RELATIVE, "dh_age": lo.DH_AGE_CREDIT}}
# whose preseason rosters Marcel is put on, by source (default Steamer's); the unsigned list is
# always Steamer's players with no team, less anyone on those rosters
MARCEL_ROSTERS = {"marcel_staff": "mlb", "marcel_ml": "mlb", "marcel_ml_pa": "mlb",
                  "marcel_ml_il": "mlb", "marcel_ml_il_own": "mlb", "ml_il": "mlb",
                  "ml_il_steamer": "mlb"}
UNSIGNED_SOURCE = "steamer"
SPOTS = ["Rotation", "Bullpen", *lo.POSITIONS]      # rows of the position comparison
STRONG_RANK = 10          # a spot ranked this high or better is a strength
WEAK_RANK = 21            # this low or worse is a weakness
LEADERS = 20              # players per leaders table
FA_CANDIDATES = 40        # unsigned batters re-optimized (best by WAR per 600 PA)
FA_MIN_PA = 150           # projected PA for an unsigned batter to be screened
FA_SHOWN = 10
# Who counts as a free agent: the projection file lists every unsigned player in pro ball,
# minor leaguers included, most at a placeholder 1 PA or 1 IP, and the learned models would
# give those placeholders a full role (low-A hitters at 0.8 WAR). An unsigned player is a
# candidate only if the file projects him for a real role (FA_ROLE, in its own PA or IP) or
# he played in the majors last season (FA_LAST_SEASON, PA or IP). The second clause keeps
# big leaguers the file gives a token role (Castellanos, Taillon) and drops the retired
# (Kershaw, Morton: no innings last season).
FA_ROLE = {"batters": 50.0, "pitchers": 10.0}
FA_LAST_SEASON = {"batters": 100.0, "pitchers": 20.0}
SP_IP = 175.0             # innings a signed starter is credited with
RP_MIN_IP = 30.0          # relievers this busy count as the team's bullpen
RECENT_SEASONS = 5        # "recent" backtest window


def _query(sql: str, params: list | None = None, path=DUCKDB_PATH) -> pd.DataFrame:
    if not Path(path).exists():
        raise RuntimeError(f"{path} not found. Run `bucco extract all` and `bucco build` first.")
    with duckdb.connect(str(path), read_only=True) as con:
        return con.execute(sql, params or []).df()


def ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def rank_of(values: pd.Series, key, higher_is_better: bool = True) -> int:
    return int(values.rank(ascending=not higher_is_better, method="min")[key])


# ---- forecast and model scores -----------------------------------------------------------
def forecast_table(model: str, season: int, as_of: str | None, abbr: pd.Series,
                   path=DUCKDB_PATH) -> tuple[pd.DataFrame, str]:
    """Every team's forecast wins and 80% range from the saved forecast (latest as-of if None)."""
    rows = _query("select * from forecasts.season_forecasts where model = ? and season = ?",
                  [model, season], path)
    if rows.empty:
        raise RuntimeError(f"no saved {model} forecast for {season}. "
                           f"Run `bucco forecast --model {model}` first.")
    rows["as_of_date"] = rows["as_of_date"].astype(str)
    as_of = as_of or rows["as_of_date"].max()
    rows = rows[rows["as_of_date"] == as_of]
    if rows.empty:
        raise RuntimeError(f"no {model} forecast for {season} as of {as_of}")
    return wins_table(rows, abbr), as_of


def wins_table(rows: pd.DataFrame, abbr: pd.Series) -> pd.DataFrame:
    """Forecast rows (team_id, pred_win_pct, sd_win_pct) as wins, 80% range and rank by team."""
    out = pd.DataFrame({"team": rows["team_id"].map(abbr), "wins": rows["pred_win_pct"] * GAMES,
                        "sd": rows["sd_win_pct"] * GAMES}).set_index("team")
    out["low"], out["high"] = out["wins"] - Z_80 * out["sd"], out["wins"] + Z_80 * out["sd"]
    out["rank"] = out["wins"].rank(ascending=False, method="min").astype(int)
    return out


# ---- what-if roster moves ----------------------------------------------------------------
SCENARIO_MIN = {"batter": 100.0, "pitcher": 20.0}   # projected PA or innings to join as that type


class MoveError(ValueError):
    pass


def roster_moves(source: str, season: int, team_id: int, add=(), remove=(),
                 path=DUCKDB_PATH) -> pd.DataFrame:
    """Rows for `player_inputs.set_roster_moves` (season, player_type, mlbam_id, team_id) plus
    player_name and move ("add" or "remove"): each `add` player (name or MLBAM id; case and
    accents ignored) onto the team as a batter and/or pitcher (each type he is projected for with
    at least SCENARIO_MIN, or the one he has), each `remove` player off it (team_id missing).
    from_team: the team whose roster he was on (None for a free agent)."""
    from bucco.models.player_inputs import marcel_projections, marcel_rosters
    from bucco.models.scenario import _fold

    if source in LEARNED:       # anyone with a learned-model row; amount: last season's volume
        people = pd.concat([
            _query("select mlbam_id, player_name, coalesce(y1_pa, 0) as amount from "
                   "marts.ml_batter_features where season = ? and player_name is not null",
                   [season], path).assign(player_type="batter"),
            _query("select mlbam_id, player_name, coalesce(y1_ip, 0) as amount from "
                   "marts.ml_pitcher_features where season = ? and player_name is not null",
                   [season], path).assign(player_type="pitcher")])
    else:
        bat, pit = marcel_projections(*MARCEL_SETTINGS[source], path=path)
        people = pd.concat([bat.loc[bat["season"] == season, ["mlbam_id", "player_name", "pa"]]
                            .rename(columns={"pa": "amount"}).assign(player_type="batter"),
                            pit.loc[pit["season"] == season, ["mlbam_id", "player_name", "ip"]]
                            .rename(columns={"ip": "amount"}).assign(player_type="pitcher")])
    roster = marcel_rosters(MARCEL_ROSTERS.get(source, "steamer"), path)
    roster = roster[roster["season"] == season]

    def find(player) -> pd.DataFrame:
        if isinstance(player, (int, np.integer)) or str(player).isdigit():
            hit = people[people["mlbam_id"] == int(player)]
        else:
            folded = people["player_name"].map(_fold)
            hit = people[folded == _fold(player)]
            if hit.empty:
                hit = people[folded.str.contains(_fold(player), regex=False)]
        if hit["mlbam_id"].nunique() > 1:
            names = ", ".join(f"{r.player_name} ({r.mlbam_id})" for r in
                              hit.drop_duplicates("mlbam_id").head(8).itertuples())
            raise MoveError(f"{player!r} matches several players: {names}. Use the id.")
        if hit.empty:
            raise MoveError(f"no {season} projection matches {player!r}")
        return hit

    rows = []
    for player in add:
        hit = find(player)
        big = hit[hit["amount"] >= hit["player_type"].map(SCENARIO_MIN)]
        on = roster[roster["mlbam_id"].isin(set(hit["mlbam_id"]))]
        from_team = int(on["team_id"].iloc[0]) if len(on) else None
        for r in (big if len(big) else hit.nlargest(1, "amount")).itertuples():
            rows.append({"season": season, "player_type": r.player_type, "mlbam_id": r.mlbam_id,
                         "team_id": team_id, "player_name": r.player_name, "move": "add",
                         "from_team": from_team})
    for player in remove:
        hit = find(player)
        mine = roster[(roster["team_id"] == team_id)
                      & roster["mlbam_id"].isin(set(hit["mlbam_id"]))]
        if mine.empty:
            raise MoveError(f"{hit['player_name'].iloc[0]} is not on this team's {season} roster")
        for r in mine.itertuples():
            rows.append({"season": season, "player_type": r.player_type, "mlbam_id": r.mlbam_id,
                         "team_id": np.nan, "player_name": hit["player_name"].iloc[0],
                         "move": "remove", "from_team": team_id})
    return pd.DataFrame(rows)


def scenario_forecast(model: str, season: int, as_of: str, abbr: pd.Series,
                      path=DUCKDB_PATH) -> pd.DataFrame:
    """Every team's wins re-forecast in this process with the current roster moves (not saved),
    as of the saved forecast's date."""
    from bucco import forecast as fc
    from bucco.evaluate import backtest
    from bucco.models import REGISTRY

    team_seasons, features = backtest.load_inputs(path)
    rows = fc.make_forecast(REGISTRY[model], team_seasons, features, season=season,
                            as_of=date.fromisoformat(as_of))
    return wins_table(rows, abbr)


def backtest_scores(model: str, path=DUCKDB_PATH) -> dict:
    """RMSE in wins over all scored seasons and the most recent RECENT_SEASONS (2020 left out)."""
    res = _query("select season, pred_win_pct, actual_win_pct from evaluate.backtest_results "
                 "where model = ? and season <> 2020", [model], path)
    if res.empty:
        return {}
    err = (res["pred_win_pct"] - res["actual_win_pct"]) * GAMES
    seasons = sorted(res["season"].unique())
    recent = res["season"] >= seasons[-RECENT_SEASONS]
    return {"rmse": float(np.sqrt((err ** 2).mean())), "first": int(seasons[0]),
            "last": int(seasons[-1]), "rmse_recent": float(np.sqrt((err[recent] ** 2).mean())),
            "recent_first": int(seasons[-RECENT_SEASONS])}


# ---- team WAR, position by position ------------------------------------------------------
def pitcher_roles(pitchers: pd.DataFrame) -> pd.Series:
    """SP if at least half his projected games are starts, else RP (or the rows' own `role`)."""
    if "role" in pitchers:
        return pitchers["role"]
    share = pitchers["games_started"] / pitchers["games"].where(pitchers["games"] > 0)
    return pd.Series(np.where(share >= 0.5, "SP", "RP"), index=pitchers.index)


def spot_war(alloc: pd.DataFrame, pitchers: pd.DataFrame, abbr: pd.Series) -> pd.DataFrame:
    """WAR per team (rows, by abbreviation) and spot (columns: positions, SP, RP)."""
    bat = alloc.groupby(["team_id", "position"])["war"].sum().unstack(fill_value=0.0)
    bat = bat.reindex(columns=list(lo.POSITIONS), fill_value=0.0)
    pit = pitchers.assign(role=pitcher_roles(pitchers)).groupby(["team_id", "role"])["war"] \
        .sum().unstack(fill_value=0.0).reindex(columns=["SP", "RP"], fill_value=0.0)
    table = bat.join(pit, how="outer").fillna(0.0)
    table.index = table.index.map(abbr)
    return table


def who_plays(alloc: pd.DataFrame, team_id: int, position: str, n: int = 3) -> list[dict]:
    rows = alloc[(alloc["team_id"] == team_id) & (alloc["position"] == position)]
    rows = rows.sort_values("pa", ascending=False).head(n)
    return [{"name": r.player_name, "pa": float(r.pa), "replacement": r.mlbam_id < 0}
            for r in rows.itertuples()]


def spot_rows(table: pd.DataFrame, team: str, alloc: pd.DataFrame, team_id: int,
              pitchers: pd.DataFrame) -> list[dict]:
    rows = []
    roles = pitcher_roles(pitchers)
    mine = pitchers[pitchers["team_id"] == team_id].assign(role=roles)
    for spot in SPOTS:
        col = {"Rotation": "SP", "Bullpen": "RP"}.get(spot, spot)
        values = table[col]
        if spot in ("Rotation", "Bullpen"):
            top = mine[mine["role"] == col].sort_values("war", ascending=False).head(4)
            who = [{"name": r.player_name, "war": float(r.war)} for r in top.itertuples()]
        else:
            who = who_plays(alloc, team_id, spot)
        rows.append({"spot": spot, "war": float(values[team]), "avg": float(values.mean()),
                     "rank": rank_of(values, team), "best": float(values.max()),
                     "best_team": str(values.idxmax()), "who": who})
    return rows


def run_components(alloc: pd.DataFrame, inputs: pd.DataFrame, batters: pd.DataFrame,
                   abbr: pd.Series) -> pd.DataFrame:
    """Batting, baserunning and defense runs per team in the optimized lineups."""
    keys = ["team_id", "mlbam_id"]
    played = alloc[alloc["mlbam_id"] >= 0].merge(
        inputs[keys + ["o_rate", "proj_pa"] + [f"def_{q}" for q in lo.POSITIONS]], on=keys)
    played = played.join(played.groupby(keys)["pa"].sum().rename("total"), on=keys)
    proj = batters.set_index(keys)
    bsr = (proj["bsr_runs"] / proj["plate_appearances"]).rename("bsr_rate")
    played = played.join(bsr, on=keys)
    offense = played["pa"] * lo.offense_rate(played["o_rate"], played["proj_pa"], played["total"])
    played["baserunning"] = played["pa"] * played["bsr_rate"].fillna(0.0)
    played["batting"] = offense - played["baserunning"]
    played["defense"] = [r.pa * getattr(r, f"def_{r.position}") / 700.0 for r in played.itertuples()]
    out = played.groupby("team_id")[["batting", "baserunning", "defense"]].sum()
    out.index = out.index.map(abbr)
    return out


def leaders(alloc: pd.DataFrame, batters: pd.DataFrame, pitchers: pd.DataFrame,
            team_id: int, n: int = LEADERS) -> tuple[list[dict], list[dict]]:
    """The team's most valuable batters (optimized lineup) and pitchers (as projected), with
    every position a batter gets PA at (`where`: (position, PA), most first) and every role a
    pitcher gets innings in (`where`: (SP or RP, IP); staff-optimized sources only, otherwise
    his role with all his innings) and, with leverage, his tier (closer or setup)."""
    mine = alloc[(alloc["team_id"] == team_id) & (alloc["mlbam_id"] >= 0)]
    by_pos = mine.groupby(["mlbam_id", "position"], as_index=False)["pa"].sum()
    by_pos = by_pos[by_pos["pa"] >= 0.5].sort_values(["mlbam_id", "pa"], ascending=[True, False])
    where = {i: [(q, float(x)) for q, x in zip(g["position"], g["pa"], strict=True)]
             for i, g in by_pos.groupby("mlbam_id")}
    agg = mine.groupby("mlbam_id").agg(name=("player_name", "first"), pa=("pa", "sum"),
                                       war=("war", "sum"))
    wrc = batters[batters["team_id"] == team_id].set_index("mlbam_id")["wrc_plus"]
    agg["wrc_plus"] = wrc.reindex(agg.index)
    bats = [{"name": r.name, "position": where[r.Index][0][0], "where": where[r.Index],
             "pa": float(r.pa),
             "wrc_plus": None if pd.isna(r.wrc_plus) else float(r.wrc_plus), "war": float(r.war)}
            for r in agg.sort_values("war", ascending=False).head(n).itertuples()]
    p = pitchers[pitchers["team_id"] == team_id].assign(role=pitcher_roles(pitchers))

    def pools(r) -> list[tuple[str, float]]:
        if "sp_ip" not in p:
            return [(r["role"], float(r["innings_pitched"]))]
        out = [(k, float(r[c])) for k, c in (("SP", "sp_ip"), ("RP", "rp_ip")) if r[c] >= 0.5]
        return sorted(out, key=lambda t: -t[1])

    arms = [{"name": r["player_name"], "role": r["role"], "where": pools(r),
             "leverage": r.get("leverage") if isinstance(r.get("leverage"), str) else None,
             "ip": float(r["innings_pitched"]),
             "fip": None if pd.isna(r["fip"]) else float(r["fip"]), "war": float(r["war"])}
            for _, r in p.sort_values("war", ascending=False).head(n).iterrows()]
    return bats, arms


# ---- schedule ----------------------------------------------------------------------------
def schedule_effects(forecast: pd.DataFrame, season: int, abbr: pd.Series,
                     path=DUCKDB_PATH) -> pd.Series | None:
    """Wins each team gains (+) or loses (-) from its schedule, compared with playing an average
    opponent every game: the saved forecast minus the neutral forecast it was adjusted from.
    None when the season's schedule is not in the database."""
    games = _query("select team_id, opponent_id, games from marts.team_matchups "
                   "where season = ?", [season], path)
    if games.empty:
        return None
    ids = {a: i for i, a in abbr.items()}
    adjusted = forecast["wins"].rename(index=ids) / GAMES
    neutral = neutral_from_adjusted(adjusted, games)
    return ((adjusted - neutral) * GAMES).rename(index=dict(abbr.items()))


# ---- free agents -------------------------------------------------------------------------
def last_team(mlbam_ids, season: int, abbr: pd.Series, path=DUCKDB_PATH) -> dict:
    """Each player's team last season (most innings in the field), where known."""
    rows = _query("select mlbam_id, team_id, sum(innings) as inn from staging.stg_mlb__fielding "
                  "where season = ? group by 1, 2", [season - 1], path)
    rows = rows[rows["mlbam_id"].isin(list(mlbam_ids))]
    top = rows.sort_values("inn", ascending=False).drop_duplicates("mlbam_id")
    return dict(zip(top["mlbam_id"], top["team_id"].map(abbr), strict=True))


def free_agent_batters(team_inputs: pd.DataFrame, unsigned: pd.DataFrame,
                       positions: pd.DataFrame, rep_runs: float, runs_per_win: float,
                       team_id: int, n_candidates: int = FA_CANDIDATES,
                       options: dict | None = None) -> pd.DataFrame:
    """Gain in team batting WAR from signing each unsigned batter, by re-optimizing the lineup
    (`bucco.models.scenario.compare_lineups`).

    Candidates: unsigned batters with at least FA_MIN_PA projected PA, the best n_candidates by
    WAR per 600 PA. proj_war and proj_pa are the projection's own. `losers` are the players who
    lose the most PA. `off_position` flags a player the optimizer puts mostly at a position he
    did not play last season (worth a second look). `options`: lineup optimizer settings.
    """
    input_opts, options = lo.split_options(options)
    cols = ["name", "mlbam_id", "gain", "pa", "where", "natives", "off_position", "wrc_plus",
            "war600", "proj_war", "proj_pa", "losers"]
    if unsigned.empty:
        return pd.DataFrame(columns=cols)
    pool = unsigned[unsigned["plate_appearances"] >= FA_MIN_PA].copy()
    pool["war600"] = pool["war"] / pool["plate_appearances"] * 600
    pool = pool.sort_values("war600", ascending=False).head(n_candidates).assign(team_id=team_id)
    before = lo.optimize_team(team_inputs, rep_runs, runs_per_win, **options)
    rows = []
    for r in pool.itertuples(index=False):
        one = lo.player_inputs(pd.DataFrame([r._asdict()]), positions, **input_opts)
        if one.empty:
            continue
        change = compare_lineups(team_inputs, rep_runs, runs_per_win, add=one, before=before,
                                 options=options)
        where = change.where(r.player_name)
        natives = one["natives"].iloc[0]
        main = where[0][0] if where else None
        rows.append({"name": r.player_name, "mlbam_id": r.mlbam_id, "gain": change.gain,
                     "pa": sum(p for _, p in where), "where": where[:2],
                     "natives": list(natives),
                     "off_position": bool(main and main != "DH" and main not in natives),
                     "wrc_plus": r.wrc_plus, "war600": r.war600,
                     "proj_war": float(r.war), "proj_pa": float(r.plate_appearances),
                     "losers": change.losers(2)})
    return pd.DataFrame(rows, columns=cols).sort_values("gain", ascending=False)


def best_pair(fa: pd.DataFrame, unsigned: pd.DataFrame, team_inputs: pd.DataFrame,
              positions: pd.DataFrame, rep_runs: float, runs_per_win: float,
              team_id: int, options: dict | None = None) -> dict | None:
    """The two best free agents who would play different positions, signed together."""
    if len(fa) < 2:
        return None
    first = fa.iloc[0]
    second = next((r for _, r in fa.iloc[1:].iterrows()
                   if r["where"] and first["where"] and r["where"][0][0] != first["where"][0][0]),
                  None)
    if second is None:
        return None
    picks = unsigned[unsigned["mlbam_id"].isin([first["mlbam_id"], second["mlbam_id"]])] \
        .assign(team_id=team_id)
    input_opts, options = lo.split_options(options)
    both = lo.player_inputs(picks, positions, **input_opts)
    change = compare_lineups(team_inputs, rep_runs, runs_per_win, add=both, options=options)
    return {"names": [first["name"], second["name"]], "gain": change.gain,
            "separate": float(first["gain"] + second["gain"])}


def free_agent_pitchers(unsigned: pd.DataFrame, pitchers: pd.DataFrame, team_id: int,
                        n: int = 5) -> tuple[pd.DataFrame, dict]:
    """Starters: gain over the team's weakest starter, per SP_IP innings. Relievers: gain over
    its weakest busy reliever, at the free agent's own innings."""
    mine = pitchers[pitchers["team_id"] == team_id].assign(role=pitcher_roles(pitchers))
    mine = mine[mine["innings_pitched"] > 0].assign(rate=lambda d: d["war"] / d["innings_pitched"])
    sp = mine[mine["role"] == "SP"].sort_values("war", ascending=False).head(5)
    rp = mine[(mine["role"] == "RP") & (mine["innings_pitched"] >= RP_MIN_IP)]
    weakest_sp = sp.sort_values("rate").iloc[0] if len(sp) else None
    weakest_rp = rp.sort_values("rate").iloc[0] if len(rp) else None
    cols = ["name", "role", "ip", "fip", "war", "gain"]
    if unsigned.empty or weakest_sp is None:
        return pd.DataFrame(columns=cols), {}
    fa = unsigned[unsigned["innings_pitched"] > 0].assign(role=pitcher_roles(unsigned))
    fa["rate"] = fa["war"] / fa["innings_pitched"]
    fa["gain"] = np.where(
        fa["role"] == "SP", (fa["rate"] - weakest_sp["rate"]) * SP_IP,
        (fa["rate"] - (weakest_rp["rate"] if weakest_rp is not None else 0.0))
        * fa["innings_pitched"])
    fa = fa[(fa["role"] == "SP") | (fa["innings_pitched"] >= RP_MIN_IP)]
    top = pd.concat([fa[fa["role"] == "SP"].nlargest(n - 1, "gain"),
                     fa[fa["role"] == "RP"].nlargest(1, "gain")])
    top = top.rename(columns={"player_name": "name", "innings_pitched": "ip"})[cols] \
        .sort_values("gain", ascending=False)
    base = {"weakest_sp": weakest_sp["player_name"], "weakest_sp_war": float(weakest_sp["war"]),
            "weakest_sp_ip": float(weakest_sp["innings_pitched"]),
            "weakest_rp": None if weakest_rp is None else weakest_rp["player_name"]}
    return top, base


def real_free_agents(unsigned: pd.DataFrame, kind: str,
                     last_season: pd.DataFrame) -> pd.DataFrame:
    """The unsigned players (`unsigned_players` rows) who are real free agents: projected for
    at least FA_ROLE[kind] PA or IP, or with at least FA_LAST_SEASON[kind] in the majors last
    season (`last_season`: mlbam_id, playing_time)."""
    if unsigned.empty:
        return unsigned
    col = "plate_appearances" if kind == "batters" else "innings_pitched"
    busy = last_season.loc[last_season["playing_time"] >= FA_LAST_SEASON[kind], "mlbam_id"]
    keep = (unsigned[col].fillna(0) >= FA_ROLE[kind]) | unsigned["mlbam_id"].isin(set(busy))
    return unsigned[keep].reset_index(drop=True)


def free_agent_pool(source: str, season: int, kind: str, projections_dir: Path = INPUT_DIR,
                    path=DUCKDB_PATH) -> pd.DataFrame:
    """`source`'s unsigned players for the season (batters or pitchers), real free agents only
    (`real_free_agents`, on the majors' playing time of the season before)."""
    unsigned = unsigned_players(source, season, kind, projections_dir)
    if unsigned.empty:
        return unsigned
    played = _query("select mlbam_id, sum(playing_time) as playing_time "
                    "from marts.player_team_seasons where season = ? and part = ? group by 1",
                    [season - 1, "batting" if kind == "batters" else "pitching"], path)
    return real_free_agents(unsigned, kind, played)


# ---- player rows --------------------------------------------------------------------------
def marcel_rows(source: str, season: int, path=DUCKDB_PATH,
                projections_dir: Path = INPUT_DIR,
                staff_alloc: pd.DataFrame | None = None) -> tuple[pd.DataFrame, ...]:
    """Our Marcel projections in the player_projections column names: (batters, pitchers,
    unsigned batters, unsigned pitchers). Team pitchers carry the depth chart's (or, for
    STAFF_OPTIMIZED sources, the staff optimizer's) innings and WAR, as in the forecast;
    unsigned pitchers their own. For ML_HITTERS sources, hitters carry the learned PA, and
    those the model predicts (the rostered ones) a pa_cap at it. `staff_alloc`: the staffs'
    innings (see `staff_rows`) instead of optimizing them."""
    from bucco.models import depth_chart as dc
    from bucco.models.player_inputs import marcel_projections, marcel_rosters, on_rosters

    bat_all, pit_all = marcel_projections(*MARCEL_SETTINGS[source], path=path)
    bat_all = bat_all[bat_all["season"] == season]
    if source in ML_HITTERS:
        from bucco.models.ml import hitters as mlh
        preds = mlh.load_predictions(mlh.PREDICTIONS_OWN if source in OWN_LEARNED
                                     else mlh.PREDICTIONS)
        preds = preds[preds["season"] == season]
        bat_all = mlh.apply(bat_all, preds)
        bat_all["pa_cap"] = bat_all["pa"].where(bat_all["mlbam_id"].isin(set(preds["mlbam_id"])))
    bat_all = bat_all.rename(
        columns={"pa": "plate_appearances", "bsr": "bsr_runs"})
    pit_all = pit_all[pit_all["season"] == season]
    if source in ML_PITCHERS:
        from bucco.models.ml import pitchers as mlp
        pit_all = mlp.apply(pit_all, mlp.load_predictions(path=mlp.PREDICTIONS_OWN)
                            if source in OWN_LEARNED else mlp.load_predictions())
    roster = marcel_rosters(MARCEL_ROSTERS.get(source, "steamer"), path)
    roster = roster[roster["season"] == season]
    batters = on_rosters(bat_all, roster, "batter")
    team_pit = on_rosters(pit_all, roster, "pitcher")
    if source in STAFF_OPTIMIZED:
        pitchers = staff_rows(team_pit, so.LEVERAGE if source in LEVERAGE_SOURCES else None,
                              staff_alloc)
    else:
        charts = [dc.build_pitcher_depth_chart(g) for _, g in team_pit.groupby("team_id")]
        pitchers = pd.concat(charts, ignore_index=True) if charts else team_pit.iloc[0:0]
        pitchers = pitchers[pitchers["allocated"] > 0].drop(columns=["ip", "war"]).rename(
            columns={"allocated": "innings_pitched", "scaled_war": "war"})
    pit_all = pit_all.rename(columns={"ip": "innings_pitched"})

    def unsigned(rows: pd.DataFrame, kind: str) -> pd.DataFrame:
        ids = free_agent_pool(UNSIGNED_SOURCE, season, kind, projections_dir, path)
        if ids.empty:
            return ids
        free = set(ids["mlbam_id"]) - set(roster["mlbam_id"])
        return rows[rows["mlbam_id"].isin(free)].reset_index(drop=True)

    return batters, pitchers, unsigned(bat_all, "batters"), unsigned(pit_all, "pitchers")


def staff_rows(team_pit: pd.DataFrame,
               leverage: tuple[float, float] | None = None,
               alloc: pd.DataFrame | None = None) -> pd.DataFrame:
    """Team pitchers with the staff optimizer's innings and WAR (as in the forecast), one row
    per pitcher: role is the pool (SP rotation, RP relief) he throws most of his innings in,
    sp_ip and rp_ip his innings in each. With `leverage` (closer, setup weights), each team's
    closer and setup men (staff_optimizer.leverage_tiers) are marked in `leverage` and their
    relief WAR is weighted as in the forecast's team WAR. `alloc` (team_id, mlbam_id, pool, ip,
    war; for example the mean over injury draws): use it instead of optimizing the staffs."""
    from bucco.models.depth_chart_model import pitcher_rate
    from bucco.models.staff_optimizer import leverage_tiers, optimize_staffs

    if alloc is None:
        ip = team_pit["ip"].astype(float)
        alloc = optimize_staffs(team_pit.assign(rate=pitcher_rate(team_pit), base_ip=ip))
    alloc = alloc[alloc["mlbam_id"] >= 0]
    by_pool = alloc.pivot_table(index=["team_id", "mlbam_id"], columns="pool", values="ip",
                                aggfunc="sum").fillna(0.0)
    totals = alloc.groupby(["team_id", "mlbam_id"])[["ip", "war"]].sum()
    totals["sp_ip"] = by_pool.get("SP", 0.0)
    totals["rp_ip"] = by_pool.get("RP", 0.0)
    totals["role"] = np.where(totals["sp_ip"] >= totals["rp_ip"], "SP", "RP")
    totals["leverage"] = None
    if leverage:
        tiers = leverage_tiers(alloc).set_index(["team_id", "mlbam_id"])
        weight = np.where(tiers["tier"] == "closer", leverage[0], leverage[1])
        totals.loc[tiers.index, "war"] += tiers["war"] * (weight - 1.0)
        totals.loc[tiers.index, "leverage"] = tiers["tier"]
    totals = totals.reset_index().rename(columns={"ip": "innings_pitched"})
    keep = team_pit.drop(columns=["ip", "war", "role"]).drop_duplicates(["team_id", "mlbam_id"])
    return totals.merge(keep, on=["team_id", "mlbam_id"], how="left")


def learned_rows(season: int, team_id: int, path=DUCKDB_PATH,
                 projections_dir: Path = INPUT_DIR,
                 staff_alloc: pd.DataFrame | None = None,
                 steamer: bool = False) -> tuple[pd.DataFrame, ...]:
    """The learned models' projections (bucco.models.ml.projections, no Marcel) in the
    player_projections column names: (batters, pitchers, unsigned batters, unsigned pitchers).
    Rostered hitters carry their learned PA and a pa_cap at it, as in the forecast; team
    pitchers the staff optimizer's innings (or `staff_alloc`'s). Unsigned players get the
    learned playing time they would have on `team_id` (bucco.models.ml.signings: the PA or
    innings model with him on its roster) and their learned rates. `steamer`: every rate
    averaged with Steamer's, as in ml_il_sim_depth_steamer."""
    from bucco.models.ml import projections as mp
    from bucco.models.ml import signings, steamer_blend
    from bucco.models.player_inputs import marcel_rosters, on_rosters

    roster = marcel_rosters("mlb", path)
    bat_preds, pit_preds = mp.placed_predictions(roster, path)
    st, shifts = None, {}
    if steamer:     # free agents level-matched with the rostered players' shift
        st = steamer_blend.with_unsigned(steamer_blend.steamer_rates(path), season,
                                         projections_dir, path)
        shifts = {"batter": steamer_blend.level_shift(bat_preds, "ml_off600", st["batter"]),
                  "pitcher": steamer_blend.level_shift(pit_preds, "ml_runs9", st["pitcher"])}

    def blended(preds: pd.DataFrame, kind: str) -> pd.DataFrame:
        if st is None:
            return preds
        col = "ml_off600" if kind == "batter" else "ml_runs9"
        return steamer_blend.blend(preds, col, st[kind], shift=shifts[kind])

    bat_preds, pit_preds = blended(bat_preds, "batter"), blended(pit_preds, "pitcher")
    roster = roster[roster["season"] == season]
    bat_all = mp.batter_projections(bat_preds, path)
    bat_all = bat_all[bat_all["season"] == season]
    batters = on_rosters(bat_all, roster, "batter")
    batters = batters.assign(pa_cap=batters["pa"]).rename(
        columns={"pa": "plate_appearances", "bsr": "bsr_runs"})
    pit_all = mp.pitcher_projections(pit_preds, path)
    team_pit = on_rosters(pit_all[pit_all["season"] == season], roster, "pitcher")
    pitchers = staff_rows(team_pit, so.LEVERAGE, staff_alloc)

    def unsigned(kind: str) -> pd.DataFrame:
        ids = free_agent_pool(UNSIGNED_SOURCE, season, kind, projections_dir, path)
        if ids.empty:
            return ids
        free = pd.DataFrame({"mlbam_id": sorted(set(ids["mlbam_id"]) - set(roster["mlbam_id"])),
                             "team_id": team_id})
        if kind == "batters":
            pred = signings.hitter_pa(season, free, path=path).drop(columns="team_id")
            rows = mp.batter_projections(blended(pred.assign(season=season), "batter"), path)
            return rows.assign(pa_cap=rows["pa"]).rename(
                columns={"pa": "plate_appearances", "bsr": "bsr_runs"})
        pred = signings.pitcher_ip(season, free, path=path).drop(columns="team_id")
        rows = mp.pitcher_projections(blended(pred.assign(season=season), "pitcher"), path)
        return rows.rename(columns={"ip": "innings_pitched"})

    return batters, pitchers, unsigned("batters"), unsigned("pitchers")


def projection_rows(source: str, season: int, path=DUCKDB_PATH,
                    projections_dir: Path = INPUT_DIR,
                    staff_alloc: pd.DataFrame | None = None,
                    team_id: int | None = None) -> tuple[pd.DataFrame, ...]:
    """(batters, pitchers, unsigned batters, unsigned pitchers) for one source and season;
    `team_id`: the team the page is about (LEARNED sources value unsigned players on it)."""
    if source in LEARNED:
        return learned_rows(season, team_id, path, projections_dir, staff_alloc,
                            steamer=source in STEAMER_BLENDED)
    if source in MARCEL_SETTINGS:
        return marcel_rows(source, season, path, projections_dir, staff_alloc)
    proj = _query("select * from marts.player_projections where source = ? and season = ? "
                  "and team_id is not null and mlbam_id is not null", [source, season], path)
    return (proj[proj["player_type"] == "batter"], proj[proj["player_type"] == "pitcher"],
            free_agent_pool(source, season, "batters", projections_dir, path),
            free_agent_pool(source, season, "pitchers", projections_dir, path))


# ---- park fit ----------------------------------------------------------------------------
def home_park(team_id: int, season: int, path=DUCKDB_PATH) -> str | None:
    """The ballpark the team plays most of its home games in during the season (schedule)."""
    rows = _query("select venue_name from intermediate.int__team_home_parks "
                  "where team_id = ? and season = ?", [team_id, season], path)
    return None if rows.empty else str(rows["venue_name"].iloc[0])


def free_agent_park_fit(mlbam_ids, batters: pd.DataFrame, team_id: int, season: int,
                        path=DUCKDB_PATH) -> dict:
    """Runs per 600 PA each player's hitting profile would gain (+) or lose (-) in the team's
    park compared with the team's own batters (bucco.models.marcel park fit), by mlbam_id. For
    information only: not part of the gain or the forecast. None for a player with no profile
    (no MLB history in the three seasons before)."""
    from bucco.models import marcel
    from bucco.models.player_inputs import park_fit_inputs

    profiles, parks, league = park_fit_inputs(path)
    known = set(profiles.loc[profiles["season"] == season, "mlbam_id"])
    team = batters[(batters["team_id"] == team_id) & batters["mlbam_id"].isin(known)]
    team = pd.DataFrame({"season": season, "mlbam_id": team["mlbam_id"].to_numpy(),
                         "team_id": team_id, "pa": team["plate_appearances"].to_numpy()})
    if team.empty or team["pa"].sum() <= 0:
        return {}
    team_runs = marcel.park_runs_per_pa(team, profiles, parks, league)
    mean = float((team_runs * team["pa"]).sum() / team["pa"].sum())
    ids = [i for i in mlbam_ids if i in known]
    rows = pd.DataFrame({"season": season, "mlbam_id": ids, "team_id": team_id})
    runs = marcel.park_runs_per_pa(rows, profiles, parks, league)
    return {i: (r - mean) * 600.0 for i, r in zip(ids, runs, strict=True)}


# ---- the whole outlook -------------------------------------------------------------------
def simulated_allocations(model: str, season: int) -> dict[str, pd.DataFrame]:
    """The model's mean lineups and staffs over its injury draws (PlayerData.sim_allocations):
    {"batting": team_id, mlbam_id, player_name, position, pa, war; "pitching": team_id,
    mlbam_id, player_name, pool, ip, war}."""
    from bucco.models import REGISTRY

    data = REGISTRY[model]().data
    data.team_war(season)
    return data.sim_allocations[(season, None)]


def build_outlook_data(team: str = "PIT", season: int | None = None,
                       model: str = "steamer_optimized", as_of: str | None = None,
                       path=DUCKDB_PATH, projections_dir: Path = INPUT_DIR,
                       add=(), remove=()) -> dict:
    """Everything the outlook page shows. `add` / `remove`: players (names or MLBAM ids) to put
    on or take off the team's roster first (Marcel sources only); every team's forecast is then
    re-run with the move instead of read from the saved one, and the page says so."""
    if not (add or remove):
        return _build_outlook_data(team, season, model, as_of, path, projections_dir)
    from bucco.models.player_inputs import set_roster_moves

    source = MODEL_SOURCE.get(model)
    if source not in MARCEL_SETTINGS and source not in LEARNED:
        raise MoveError(f"roster moves need one of our own models, not {model!r}")
    teams = _query("select team_id, team_abbr from seeds.teams", path=path)
    if team not in set(teams["team_abbr"]):
        raise ValueError(f"unknown team {team!r}")
    team_id = int(teams.loc[teams["team_abbr"] == team, "team_id"].iloc[0])
    abbr = teams.set_index("team_id")["team_abbr"]
    if season is None:
        seasons = _query("select max(season) as s from forecasts.season_forecasts where model = ?",
                         [model], path)
        season = int(seasons["s"].iloc[0])
    base, as_of = forecast_table(model, season, as_of, abbr, path)
    moves = roster_moves(source, season, team_id, add, remove, path)
    before = last_team(moves["mlbam_id"], season, abbr, path)
    set_roster_moves(moves.drop(columns=["player_name", "move", "from_team"]))
    try:
        forecast = scenario_forecast(model, season, as_of, abbr, path)
        data = _build_outlook_data(team, season, model, as_of, path, projections_dir, forecast)
    finally:
        set_roster_moves(None)
    data["scenario"] = {
        "moves": [{"name": n, "move": g["move"].iloc[0],
                   "back": before.get(i) == team,
                   "from": None if pd.isna(g["from_team"].iloc[0])
                   else abbr.get(int(g["from_team"].iloc[0]))} for (i, n), g in
                  moves.groupby(["mlbam_id", "player_name"], sort=False)],
        "base_wins": float(base.loc[team, "wins"]), "base_rank": int(base.loc[team, "rank"]),
        "slug": "_".join(("with_" if m == "add" else "without_") + str(n).split()[-1].lower()
                         for (n, m) in moves[["player_name", "move"]].drop_duplicates()
                         .itertuples(index=False))}
    return data


def _build_outlook_data(team: str, season: int | None, model: str, as_of: str | None,
                        path=DUCKDB_PATH, projections_dir: Path = INPUT_DIR,
                        forecast: pd.DataFrame | None = None) -> dict:
    source = MODEL_SOURCE.get(model)
    if source is None:
        raise ValueError(f"outlook needs a player-projection model: {sorted(MODEL_SOURCE)}")
    teams = _query("select team_id, team_name, team_abbr from seeds.teams", path=path)
    abbr = teams.set_index("team_id")["team_abbr"]
    if team not in set(abbr):
        raise ValueError(f"unknown team {team!r}")
    team_id = int(teams.loc[teams["team_abbr"] == team, "team_id"].iloc[0])
    if season is None:
        seasons = _query("select max(season) as s from forecasts.season_forecasts where model = ?",
                         [model], path)
        season = int(seasons["s"].iloc[0])
    if forecast is None:
        forecast, as_of = forecast_table(model, season, as_of, abbr, path)

    sim = simulated_allocations(model, season) if source in SIMULATED else None
    batters, pitchers, fa_bat_pool, fa_pit_pool = projection_rows(
        source, season, path, projections_dir, None if sim is None else sim["pitching"],
        team_id)
    positions = _query("select mlbam_id, position, games from marts.player_position_games "
                       "where season = ?", [season], path)
    options = OPTIMIZER_OPTIONS.get(source, {})
    alloc, inputs = lo.optimize_league(batters, positions, **options)
    rpw, rep = alloc.attrs["runs_per_win"], alloc.attrs["rep_runs"]
    if sim is not None:         # the forecast's lineups: means over the injury draws
        alloc = sim["batting"]

    table = spot_war(alloc, pitchers, abbr)
    bat = table[list(lo.POSITIONS)].sum(axis=1)
    pit = table[["SP", "RP"]].sum(axis=1)
    total = bat + pit
    spots = spot_rows(table, team, alloc, team_id, pitchers)
    runs = run_components(alloc, inputs, batters, abbr)
    bats, arms = leaders(alloc, batters, pitchers, team_id)

    division = next(d for d, members in DIVISIONS.items() if team in members)
    div_rows = sorted(({"team": t, "name": teams.set_index("team_abbr").loc[t, "team_name"],
                        "wins": float(forecast.loc[t, "wins"]), "batting": float(bat[t]),
                        "pitching": float(pit[t])} for t in DIVISIONS[division]),
                      key=lambda r: -r["wins"])

    sched = schedule_effects(forecast, season, abbr, path)
    team_inputs = inputs[inputs["team_id"] == team_id]
    fa_bat = free_agent_batters(team_inputs, fa_bat_pool, positions, rep, rpw, team_id,
                                options=options)
    if len(fa_bat):
        teams_before = last_team(fa_bat["mlbam_id"], season, abbr, path)
        fa_bat["last_team"] = fa_bat["mlbam_id"].map(teams_before)
    if len(fa_bat):
        fit = free_agent_park_fit(fa_bat["mlbam_id"], batters, team_id, season, path)
        fa_bat["park_fit"] = [fit.get(i) for i in fa_bat["mlbam_id"]]
    pair = best_pair(fa_bat, fa_bat_pool, team_inputs, positions, rep, rpw, team_id,
                     options=options)
    fa_pit, pit_base = free_agent_pitchers(fa_pit_pool, pitchers, team_id)

    def summary(values: pd.Series) -> dict:
        return {"value": float(values[team]), "avg": float(values.mean()),
                "rank": rank_of(values, team)}

    return {
        "team": team, "team_id": team_id,
        "team_name": teams.set_index("team_abbr").loc[team, "team_name"],
        "season": season, "model": model, "source": source, "as_of": as_of,
        "park": home_park(team_id, season, path),
        "today": date.today().isoformat(),
        "forecast": {"wins": float(forecast.loc[team, "wins"]),
                     "low": float(forecast.loc[team, "low"]),
                     "high": float(forecast.loc[team, "high"]),
                     "rank": int(forecast.loc[team, "rank"])},
        "total": summary(total), "batting": summary(bat), "pitching": summary(pit),
        "spots": spots,
        "scatter": [{"team": t, "batting": float(bat[t]), "pitching": float(pit[t])}
                    for t in table.index],
        "runs": {c: summary(runs[c]) for c in runs.columns},
        "leaders": {"batters": bats, "pitchers": arms},
        "division": {"name": division, "rows": div_rows},
        "schedule": (None if sched is None else
                     {"wins": float(sched[team]), "easiest_rank": rank_of(sched, team)}),
        "free_agents": {"batters": fa_bat.head(FA_SHOWN).to_dict("records"), "pair": pair,
                        "pitchers": fa_pit.to_dict("records"), "pitching_base": pit_base},
        "scores": backtest_scores(model, path),
        "runs_per_win": float(rpw),
    }
