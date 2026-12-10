"""Player projections turned into team WAR, then into wins.

Two ways to get team WAR from a model's player projections (`PlayerData`):

* simulated (the frontier, ml_il_sim_depth: `injury_sims` draws): in each injured-list draw the
  lineup optimizer (lineup_optimizer.py: the same PA at every position for every team, fatigue,
  fitted position-switch costs) shares out plate appearances and the staff optimizer
  (staff_optimizer.py) innings; team WAR is the mean over the draws (injury_sim.py).
* Steamer (the steamer_optimized benchmark): batters' plate appearances are shared out by the
  lineup optimizer; pitchers are taken as given. Steamer's innings are already shared out within
  each team (about 1,500 IP per team); a file that is a raw list of every pitcher instead
  (Steamer 2013) is detected by its team totals and run through the depth chart
  (depth_chart.py).

The model then turns team WAR into a win percentage:

    mean_win_pct = intercept + slope * (team WAR - that season's league-average team WAR)

Then, when the season's schedule is known (`matchups`), each team's win percentage is adjusted
for strength of schedule: its expected record against the opponents it actually plays (log5;
see schedule.py). League wins still add up to the number of games.

With `in_runs` (the frontier since 2026-12-09) the line is on team runs instead: team WAR times
the runs per win the projections were built with (last season's league value), so

    mean_win_pct = intercept + slope * (team runs - that season's league-average team runs)

This is the WAR line without the per-season runs-per-win divisor: 9.240 against 9.252 wins RMSE
(2014-26, 10 of 12 seasons better, t -1.5; docs/R&D/war_to_wins.md). With too few earlier
seasons to fit, the model falls back to one win per WAR as before.

Centering on the league average removes the drift in a system's overall WAR level between
seasons, which would otherwise swamp the slope. The slope and intercept are an ordinary
least-squares line over earlier seasons only; with fewer than MIN_TRAIN_SEASONS earlier seasons
of projections the model uses a slope of one win per WAR.

The model never reads files or the database. It is handed a `PlayerData` object (built from the
database by `bucco.models.ml.projections` or `bucco.models.player_inputs`) and decides which rows
it may see: projections dated after the forecast's as-of date are ignored.
"""

from __future__ import annotations

import logging
from datetime import date

import numpy as np
import pandas as pd

from bucco.models import depth_chart as dc
from bucco.models import depth_credit
from bucco.models.base import GAMES, LUCK_SD, forecast_frame, residual_sd
from bucco.models.schedule import schedule_adjusted

log = logging.getLogger(__name__)

MIN_TRAIN_SEASONS = 2          # earlier seasons of projections needed to fit the line
THEORY_SLOPE = 1.0 / GAMES     # win percentage per WAR if the line cannot be fit: 1 win per WAR
SHORTENED_GAMES = 150          # a team-season with fewer games is left out of the fit (2020)
# Median team innings above this mean a file lists every pitcher with his own innings rather
# than sharing a team's out (real teams: about 1,450 IP); such a file goes through the depth chart.
RAW_LIST_IP = 2_500.0

BATTER_COLUMNS = ["season", "team_id", "mlbam_id", "player_name", "pa", "war", "def_runs", "bsr"]
PITCHER_COLUMNS = ["season", "team_id", "mlbam_id", "player_name", "ip", "war", "gs"]


def pitcher_rate(pitchers: pd.DataFrame) -> pd.Series:
    """Runs above average per inning: the projection's own rate (`runs_per_ip`) where it has
    one, which stays known for a pitcher projected for 0 innings; else runs / ip."""
    ip = pitchers["ip"].astype(float)
    derived = (pitchers["runs"] / ip.where(ip > 0)).fillna(0.0)
    if "runs_per_ip" in pitchers:
        return pitchers["runs_per_ip"].fillna(derived)
    return derived


class PlayerData:
    """Projected batters, pitchers and prior-season positions, with team WAR cached by season.

    batters: BATTER_COLUMNS (+ optional as_of_date); pitchers: PITCHER_COLUMNS (+ as_of_date);
    positions: season, mlbam_id, position, games, as in the player_position_games mart.
    source: the projection system's name, for messages. matchups: season, team_id, opponent_id,
    games, as in the team_matchups mart (optional; the schedule is fixed before the season, so
    the forecast season's may be used). optimizer_options: keyword arguments for the lineup
    optimizer (lineup_optimizer.split_options).
    injury_sims: team WAR as the mean over this many injury draws (bucco.models.injury_sim),
    from each player's own injured-list probabilities in `injury_probs` (season, mlbam_id, kind
    "batter" or "pitcher", p0 .. p5: bucco.models.ml.injuries; a player without any gets his
    kind's average that season), lineups and staffs re-optimized in each; 0: Steamer's path
    (batters through the lineup optimizer, pitchers as given). `sim_cap`: in the draws, no
    batter gets more than this many times his drawn PA anchor. Players' playing time and WAR are
    their means over the draws. leverage: (closer, setup) weights on the relief WAR of each
    team's best relievers in team WAR (staff_optimizer.leverage_war); players' own WAR, in
    player_allocations, stays leverage-free.
    rates: projected rates of players on no preseason roster, never given playing time (they do
    not enter the forecast; the evaluation scores them): "batting" and "pitching" -> season,
    mlbam_id, rate (WAR per PA or inning), runs_rate (offense runs per PA, or runs above average
    per inning).
    depth_credit: WAR per replacement-level pitching inning by season and team_id
    (bucco.models.depth_credit.credit: season, team_id, war_per_ip), credited to each team's
    placeholder innings in the draws; None: they stay at 0 WAR.
    batting_pa: with injury draws, "optimized" (team batting WAR from the lineup optimizer's
    mean over the draws) or "learned" (each listed batter at his own projected PA and WAR, as
    the projections give them; the draws still run the lineup optimizer, whose mean lineups stay
    in `sim_allocations` for the outlook). docs/R&D/frontier_ablations.md.
    perf_draws: performance draws in the injury simulation ({"k_bat", "k_pit"}: the share of a
    player's drawn season miss teams act on; injury_sim.PERF_SPREAD); None: off. keep_draws:
    keep every draw's playing time by player in `sim_draws` (season -> frame).
    """

    def __init__(self, batters: pd.DataFrame, pitchers: pd.DataFrame,
                 positions: pd.DataFrame, source: str = "learned",
                 matchups: pd.DataFrame | None = None,
                 optimizer_options: dict | None = None,
                 injury_sims: int = 0,
                 leverage: tuple[float, float] | None = None,
                 injury_probs: pd.DataFrame | None = None,
                 sim_cap: float | None = None,
                 rates: dict[str, pd.DataFrame] | None = None,
                 depth_credit: pd.DataFrame | None = None,
                 batting_pa: str = "optimized", perf_draws: dict | None = None,
                 keep_draws: bool = False) -> None:
        if injury_sims and injury_probs is None:
            raise ValueError("injury draws need each player's injured-list probabilities")
        self.source = source
        self.batters = batters.copy()
        self.pitchers = pitchers.copy()
        self.positions = positions
        self.optimizer_options = dict(optimizer_options or {})
        self.injury_sims = injury_sims
        self.leverage = leverage
        self.injury_probs = injury_probs
        self.sim_cap = sim_cap
        self.rates = rates or {}
        self.depth_credit = depth_credit
        if batting_pa not in ("optimized", "learned"):
            raise ValueError(f"batting_pa must be 'optimized' or 'learned', not {batting_pa!r}")
        self.batting_pa = batting_pa
        self.perf_draws = perf_draws        # injury_sim.simulate_season `perf`
        self.keep_draws = keep_draws        # keep every draw's playing time in `sim_draws`
        self.sim_draws: dict[int, pd.DataFrame] = {}
        self.sim_sd: dict[int, pd.Series] = {}     # team WAR sd over injury draws, by season
        # mean playing time by position (batting) and pool (pitching) over the injury draws
        self.sim_allocations: dict[tuple[int, date | None], dict[str, pd.DataFrame]] = {}
        self.matchups = (matchups if matchups is not None
                         else pd.DataFrame(columns=["season", "team_id", "opponent_id", "games"]))
        for frame in (self.batters, self.pitchers):
            if "as_of_date" not in frame:
                frame["as_of_date"] = pd.NaT
            frame["as_of_date"] = pd.to_datetime(frame["as_of_date"])
        self.seasons = sorted(set(self.batters["season"]) & set(self.pitchers["season"]))
        self._cache: dict[tuple[int, date | None], pd.Series] = {}
        self._parts: dict[tuple[int, date | None], pd.DataFrame] = {}
        self._players: dict[tuple[int, date | None], dict[str, pd.DataFrame]] = {}
        self._rpw: dict[tuple[int, date | None], float] = {}

    def team_war(self, season: int, as_of: date | None = None) -> pd.Series:
        """Depth-chart team WAR (batters + pitchers) per team_id for one season."""
        key = (season, as_of)
        if key not in self._cache:
            self._cache[key] = self._compute(season, as_of)
        return self._cache[key]

    def runs_per_win(self, season: int, as_of: date | None = None) -> float:
        """The runs per win the projections' WAR was built with (lineup_optimizer.war_scale on
        the season's batters, the same scale the optimizers use): team WAR times this is the
        team's projected runs above replacement."""
        from bucco.models.lineup_optimizer import war_scale

        key = (season, as_of)
        if key not in self._rpw:
            rows = self._visible(self.batters, season, as_of).dropna(subset=["team_id"])
            if rows.empty:
                raise ValueError(f"no {self.source} player projections for {season}")
            self._rpw[key] = war_scale(rows.rename(columns={"pa": "plate_appearances"}))[0]
        return self._rpw[key]

    def player_allocations(self, season: int, as_of: date | None = None) -> dict | None:
        """The playing time and WAR team_war gave each player: {"batting": team_id, mlbam_id,
        pa, war; "pitching": team_id, mlbam_id, ip, war}; means over the draws with injury
        draws."""
        self.team_war(season, as_of)
        return self._players.get((season, as_of))

    def team_war_parts(self, season: int, as_of: date | None = None) -> pd.DataFrame:
        """Team WAR split into batting and pitching per team_id (columns batting, pitching), as
        team_war computes it (NaN if not kept)."""
        self.team_war(season, as_of)
        parts = self._parts.get((season, as_of))
        if parts is None:
            idx = self._cache[(season, as_of)].index
            return pd.DataFrame({"batting": np.nan, "pitching": np.nan}, index=idx)
        return parts

    def _visible(self, frame: pd.DataFrame, season: int, as_of: date | None) -> pd.DataFrame:
        rows = frame[frame["season"] == season]
        if as_of is not None:
            late = rows["as_of_date"].notna() & (rows["as_of_date"] > pd.Timestamp(as_of))
            if late.any():
                log.warning("ignoring %d %d projection rows dated after %s", int(late.sum()),
                            season, as_of)
            rows = rows[~late]
        return rows

    def _compute(self, season: int, as_of: date | None) -> pd.Series:
        batters = self._visible(self.batters, season, as_of).dropna(subset=["team_id"]).copy()
        pitchers = self._visible(self.pitchers, season, as_of).dropna(subset=["team_id"])
        if batters.empty or pitchers.empty:
            raise ValueError(f"no {self.source} player projections for {season}")
        if self.injury_sims:
            return self._simulated(batters, pitchers, season, as_of)
        bat_players = self._optimized_batting(batters, season)
        if self._raw_list(pitchers, season):
            chart = pd.concat([dc.build_pitcher_depth_chart(g)
                               for _, g in pitchers.groupby("team_id")])
            pit_players = chart[["team_id", "mlbam_id", "allocated", "scaled_war"]].rename(
                columns={"allocated": "ip", "scaled_war": "war"})
        else:
            pit_players = pitchers[["team_id", "mlbam_id", "ip", "war"]]
        bat_players = (bat_players.groupby(["team_id", "mlbam_id"], as_index=False)[["pa", "war"]]
                       .sum())
        pit_players = (pit_players.groupby(["team_id", "mlbam_id"], as_index=False)[["ip", "war"]]
                       .sum())
        bat = bat_players.groupby("team_id")["war"].sum()
        pit = pit_players.groupby("team_id")["war"].sum()
        self._players[(season, as_of)] = {"batting": bat_players, "pitching": pit_players}
        self._parts[(season, as_of)] = pd.DataFrame({"batting": bat, "pitching": pit}).fillna(0.0)
        return bat.add(pit, fill_value=0.0)

    def _optimized_batting(self, batters: pd.DataFrame, season: int) -> pd.DataFrame:
        """Each batter's PA and WAR (by team and position) with plate appearances shared out by
        the lineup optimizer (needs off_runs, def_runs and fld_runs in the batter rows)."""
        from bucco.models.lineup_optimizer import optimize_league

        rows = batters.rename(columns={"pa": "plate_appearances"})
        if "fld_runs" not in rows:
            rows["fld_runs"] = np.nan
        allocations, _ = optimize_league(rows, self.positions[self.positions["season"] == season],
                                         **self.optimizer_options)
        return allocations

    def _simulated(self, batters: pd.DataFrame, pitchers: pd.DataFrame, season: int,
                   as_of: date | None = None) -> pd.Series:
        """Team WAR as the mean over injury draws, with lineups and staffs re-optimized in each
        (bucco.models.injury_sim). Keeps each team's sd in `sim_sd`, the batting and pitching
        split and each player's mean playing time and WAR."""
        from bucco.models import injury_sim
        from bucco.models import lineup_optimizer as lo
        from bucco.models.staff_optimizer import ROTATION_MIN_SHARE

        rows = batters.rename(columns={"pa": "plate_appearances"})
        if "fld_runs" not in rows:
            rows["fld_runs"] = np.nan
        rpw, rep = lo.war_scale(rows)
        input_opts, team_opts = lo.split_options(self.optimizer_options)
        bat = lo.player_inputs(rows, self.positions[self.positions["season"] == season],
                               **input_opts)
        bat = bat.merge(rows[["mlbam_id", "team_id", "age"]].drop_duplicates(["mlbam_id", "team_id"]),
                        on=["mlbam_id", "team_id"], how="left")
        ip = pitchers["ip"].astype(float)
        pit = pitchers.assign(rate=pitcher_rate(pitchers), base_ip=ip,
                              starter=pitchers["start_share"] >= ROTATION_MIN_SHARE)
        bat = self._with_il_probs(bat, season, "batter")
        pit = self._with_il_probs(pit, season, "pitcher")
        res, players = injury_sim.simulate_season(
            bat, pit, rep, rpw, options=team_opts, n_sims=self.injury_sims, seed=season,
            cap=self.sim_cap, leverage=self.leverage, players=True, perf=self.perf_draws,
            keep_draws=self.keep_draws)
        if self.keep_draws:
            self.sim_draws[season] = players["draws"].assign(season=season)
        res = res.set_index("team_id")
        self.sim_sd[season] = res["sd"]
        self.sim_allocations[(season, as_of)] = players
        pitching = players["pitching"].groupby(["team_id", "mlbam_id"], as_index=False)[
            ["ip", "war"]].sum()
        pit = res["pit"]
        if self.depth_credit is not None:
            pitching, pit = depth_credit.apply(pitching, pit, self.depth_credit, season)
        batting = players["batting"].groupby(["team_id", "mlbam_id"], as_index=False)[
            ["pa", "war"]].sum()
        bat = res["bat"]
        if self.batting_pa == "learned":
            batting = batters.groupby(["team_id", "mlbam_id"], as_index=False)[["pa", "war"]].sum()
            bat = batting.groupby("team_id")["war"].sum().reindex(bat.index).fillna(0.0)
        self._players[(season, as_of)] = {"batting": batting, "pitching": pitching}
        self._parts[(season, as_of)] = pd.DataFrame({"batting": bat, "pitching": pit})
        return bat + pit

    def _with_il_probs(self, rows: pd.DataFrame, season: int, kind: str) -> pd.DataFrame:
        """rows with injury_sim.IL_PROBS from `injury_probs` (his kind's mean if he has none).
        A season without any (2020, never predicted) gets the latest earlier season's mean."""
        from bucco.models.injury_sim import IL_PROBS

        src = [f"p{k}" for k in range(len(IL_PROBS))]
        p = self.injury_probs[self.injury_probs["kind"] == kind]
        this = p[p["season"] == season].drop_duplicates("mlbam_id")
        if this.empty:
            earlier = p[p["season"] < season]
            if earlier.empty:
                raise ValueError(f"no {kind} injured-list probabilities for {season}")
            last = int(earlier["season"].max())
            log.info("%s %d: no injured-list probabilities; using %d's mean", kind, season, last)
            mean = earlier.loc[earlier["season"] == last, src].mean()
            return rows.drop(columns=[c for c in IL_PROBS if c in rows]).assign(
                **dict(zip(IL_PROBS, mean, strict=True)))
        p = this[["mlbam_id", *src]].rename(columns=dict(zip(src, IL_PROBS, strict=True)))
        rows = rows.drop(columns=[c for c in IL_PROBS if c in rows]).merge(p, on="mlbam_id",
                                                                           how="left")
        mean = p[IL_PROBS].mean()
        return rows.fillna({c: mean[c] for c in IL_PROBS})

    def _raw_list(self, pitchers: pd.DataFrame, season: int) -> bool:
        """Whether a file lists every pitcher with his own innings instead of sharing out each
        team's (median team innings above RAW_LIST_IP)."""
        per_team = float(pitchers.groupby("team_id")["ip"].sum().median())
        if per_team > RAW_LIST_IP:
            log.info("%s %d: median team innings of %.0f look like a raw list of every pitcher, "
                     "so they go through the depth chart", self.source, season, per_team)
            return True
        return False


class DepthChartModel:
    """Projected team WAR to win percentage, centered on the league average."""

    name = "depth_chart"

    def __init__(self, data: PlayerData, name: str | None = None, schedule: bool = True,
                 in_runs: bool = False) -> None:
        if name is not None:
            self.name = name
        self.data = data
        self.schedule = schedule           # adjust for strength of schedule when it is known
        self.seasons = set(data.seasons)   # seasons this model can predict
        self.intercept = 0.5
        self.slope = THEORY_SLOPE
        self.sd = LUCK_SD
        self.n_train = 0
        self.in_runs = in_runs     # fit the line on team runs, not team WAR (module notes)
        self.fitted_runs = False   # whether the fitted line is per run (False: per WAR)

    def fit(self, history: pd.DataFrame) -> None:
        """`history` is team_seasons for earlier seasons; only full seasons with projections count."""
        full = history[history["games_played"] >= SHORTENED_GAMES] if "games_played" in history \
            else history
        rows = []
        for season in sorted(set(full["season"]) & self.seasons):
            part = full[full["season"] == season][["team_id", "win_pct"]].copy()
            part["war"] = part["team_id"].map(self._centered(int(season), None, False))
            part["w"] = (part["team_id"].map(self._centered(int(season), None, True))
                         if self.in_runs else part["war"])
            rows.append(part.dropna())
        train = (pd.concat(rows) if rows
                 else pd.DataFrame(columns=["team_id", "win_pct", "war", "w"]))
        self.n_train = len(rows)
        if len(rows) >= MIN_TRAIN_SEASONS:
            slope, intercept = np.polyfit(train["w"], train["win_pct"], 1)
            if slope > 0:
                self.slope, self.intercept = float(slope), float(intercept)
                self.sd = residual_sd(train["win_pct"] - (intercept + slope * train["w"]))
                self.fitted_runs = self.in_runs
                log.info("%s: %.3f wins per %s over %d seasons", self.name, slope * GAMES,
                         "run" if self.in_runs else "WAR", len(rows))
                return
        self.fitted_runs = False            # the fallback line is one win per WAR
        self.intercept = float(train["win_pct"].mean()) if len(train) else 0.5
        self.slope = THEORY_SLOPE
        self.sd = residual_sd(train["win_pct"] - (self.intercept + self.slope * train["war"])
                              if len(train) else pd.Series(dtype=float))

    def predict(self, season: int, as_of: date, features: pd.DataFrame) -> pd.DataFrame:
        if season not in self.seasons:
            raise ValueError(f"{self.name}: no {self.data.source} player projections for {season}")
        centered = self._centered(season, as_of, self.fitted_runs)
        neutral = self.intercept + self.slope * centered
        if self.schedule:
            games = self.data.matchups[self.data.matchups["season"] == season]
            if games.empty:
                log.info("%s: no %d schedule, so no strength-of-schedule adjustment",
                         self.name, season)
            else:
                neutral = schedule_adjusted(neutral, games)
        mean = features["team_id"].map(neutral)
        return forecast_frame(features, mean.fillna(self.intercept), self.sd)

    def _centered(self, season: int, as_of: date | None, in_runs: bool) -> pd.Series:
        """Team WAR (or runs, `in_runs`) minus the season's league average, by team_id."""
        war = self.data.team_war(season, as_of)
        centered = war - war.mean()
        return centered * self.data.runs_per_win(season, as_of) if in_runs else centered
