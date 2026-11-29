"""Command-line tool.

    bucco extract mlb-seasons
    bucco extract mlb-standings [--seasons 2024 2025] [--refresh]
    bucco extract mlb-positions [--seasons 2024 2025] [--refresh]
    bucco extract mlb-schedules [--seasons 2026 2027] [--refresh]
    bucco extract mlb-player-stats [--seasons 2024 2025] [--refresh]
    bucco extract mlb-park-splits [--seasons 2024 2025] [--refresh]
    bucco extract mlb-player-splits [--seasons 2024 2025] [--refresh]
    bucco extract savant [--seasons 2024 2025] [--refresh]
    bucco extract mlb-rosters [--seasons 2024 2025] [--refresh]
    bucco extract mlb-roster-gaps [--seasons 2024 2025] [--refresh]
    bucco extract mlb-minor-batting [--seasons 2024 2025] [--refresh]
    bucco extract mlb-minor-pitching [--seasons 2024 2025] [--refresh]
    bucco extract mlb-minor-affiliates [--seasons 2024 2025] [--refresh]
    bucco extract mlb-il-transactions [--seasons 2024 2025] [--refresh]
    bucco extract projections
    bucco extract player-projections
    bucco extract all
    bucco build [dbt arguments]      (default: dbt deps, then dbt build)
    bucco backtest [--models constant last_year] [--first-season 2001] [--include-shortened]
    bucco forecast --model last_year [--season 2027] [--as-of 2027-03-01] [--no-save]
    bucco report [--model last_year] [--season 2027] [--as-of 2027-03-15]
    bucco outlook [--team PIT] [--model steamer_optimized] [--season 2027]
    bucco scenario --team PIT [--add "Ian Happ" ...] [--remove "Bryan Reynolds" ...]
    bucco leaderboard [--pirates] [--first-season 2001] [--include-shortened]
    bucco team-war [--models marcel_staff_optimized steamer_optimized] [--first-season 2012]
    bucco evaluate [--models marcel_staff_optimized steamer_optimized] [--first-season 2012]
    bucco fit-ml [--targets pitchers hitters injuries fielding positions] [--roster mlb_org] [--no-save]
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
from datetime import date

import pandas as pd

from bucco import forecast
from bucco.config import DATA_DIR, TRANSFORM_DIR
from bucco.evaluate import backtest, leaderboard, projection_report, team_war
from bucco.extract import (
    mlb_api,
    mlb_minor_stats,
    mlb_park_splits,
    mlb_player_splits,
    mlb_player_stats,
    mlb_positions,
    mlb_roster_gaps,
    mlb_rosters,
    mlb_transactions,
    player_projections,
    projections,
    savant,
)
from bucco.models import REGISTRY
from bucco.report import data as report_data
from bucco.report import outlook_data, outlook_render, render


def _extract(args: argparse.Namespace) -> None:
    if args.target in ("mlb-seasons", "all"):
        mlb_api.extract_seasons()
    if args.target in ("mlb-standings", "all"):
        mlb_api.extract_standings(
            seasons=getattr(args, "seasons", None), refresh=getattr(args, "refresh", False))
    if args.target in ("mlb-schedules", "all"):
        mlb_api.extract_schedules(
            seasons=getattr(args, "seasons", None), refresh=getattr(args, "refresh", False))
    if args.target in ("mlb-positions", "all"):
        mlb_positions.extract_positions(
            seasons=getattr(args, "seasons", None), refresh=getattr(args, "refresh", False))
    if args.target in ("mlb-player-stats", "all"):
        mlb_player_stats.extract_player_stats(
            seasons=getattr(args, "seasons", None), refresh=getattr(args, "refresh", False))
    if args.target in ("mlb-park-splits", "all"):
        mlb_park_splits.extract_park_splits(
            seasons=getattr(args, "seasons", None), refresh=getattr(args, "refresh", False))
    if args.target in ("mlb-player-splits", "all"):
        mlb_player_splits.extract_player_splits(
            seasons=getattr(args, "seasons", None), refresh=getattr(args, "refresh", False))
    if args.target in ("mlb-rosters", "all"):
        mlb_rosters.extract_rosters(
            seasons=getattr(args, "seasons", None), refresh=getattr(args, "refresh", False))
    if args.target in ("mlb-roster-gaps", "all"):
        mlb_roster_gaps.extract_roster_gaps(
            seasons=getattr(args, "seasons", None), refresh=getattr(args, "refresh", False))
    if args.target in ("mlb-minor-batting", "all"):
        mlb_minor_stats.extract_minor_batting(
            seasons=getattr(args, "seasons", None), refresh=getattr(args, "refresh", False))
    if args.target in ("mlb-minor-pitching", "all"):
        mlb_minor_stats.extract_minor_pitching(
            seasons=getattr(args, "seasons", None), refresh=getattr(args, "refresh", False))
    if args.target in ("mlb-il-transactions", "all"):
        mlb_transactions.extract_il_transactions(
            seasons=getattr(args, "seasons", None), refresh=getattr(args, "refresh", False))
    if args.target in ("mlb-minor-affiliates", "all"):
        mlb_minor_stats.extract_minor_affiliates(
            seasons=getattr(args, "seasons", None), refresh=getattr(args, "refresh", False))
    if args.target in ("savant", "all"):
        savant.extract_players(
            seasons=getattr(args, "seasons", None), refresh=getattr(args, "refresh", False))
        savant.extract_fielding(
            seasons=getattr(args, "seasons", None), refresh=getattr(args, "refresh", False))
    if args.target in ("projections", "all"):
        projections.extract_projections()
    if args.target in ("player-projections", "all"):
        player_projections.extract_player_projections()


def _build(args: argparse.Namespace) -> None:
    """Run dbt from the transform folder, pointed at the same data folder as the extracts."""
    env = {**os.environ, "BUCCO_DATA_DIR": str(DATA_DIR), "DBT_PROFILES_DIR": str(TRANSFORM_DIR)}
    commands = [args.dbt_args] if args.dbt_args else [["deps"], ["build"]]
    for command in commands:
        subprocess.run(["dbt", *command], cwd=TRANSFORM_DIR, env=env, check=True)


def _backtest(args: argparse.Namespace) -> None:
    """Run each model through the walk-forward backtest, save results, show the leaderboard."""
    unknown = set(args.models or []) - set(REGISTRY)
    if unknown:
        raise ValueError(f"unknown models {sorted(unknown)}; choose from {sorted(REGISTRY)}")
    team_seasons, features = backtest.load_inputs()
    frames = []
    for name in args.models or REGISTRY:
        logging.getLogger(__name__).info("Backtesting %s", name)
        frames.append(backtest.run_backtest(REGISTRY[name], team_seasons, features,
                                            seasons=backtest.supported_seasons(REGISTRY[name],
                                                                               team_seasons)))
    results = pd.concat(frames, ignore_index=True)
    backtest.save_results(results)
    print(leaderboard.leaderboard(backtest.load_results(models=REGISTRY), args.first_season,
                                    args.include_shortened))


def _team_war(args: argparse.Namespace) -> None:
    """Score player-projection models on team WAR (the intermediate check), save and show it."""
    names = args.models or [n for n in REGISTRY if hasattr(REGISTRY[n](), "data")]
    unknown = set(names) - set(REGISTRY)
    if unknown:
        raise ValueError(f"unknown models {sorted(unknown)}; choose from {sorted(REGISTRY)}")
    team_seasons, features = backtest.load_inputs()
    actual = team_war.load_actual()
    rows = {}
    for name in names:
        model = REGISTRY[name]()
        if not hasattr(model, "data"):
            raise ValueError(f"{name} is not a player-projection model")
        seasons = [s for s in backtest.supported_seasons(REGISTRY[name], team_seasons) or []
                   if s >= args.first_season]
        logging.getLogger(__name__).info("Team WAR for %s", name)
        err = team_war.errors(team_war.projected(model, features, seasons), actual)
        team_war.save(err, name)
        rows[name] = team_war.score(err)
    table = pd.DataFrame(rows).T.sort_values("total_rmse")
    print(f"Team WAR RMSE (projected vs actual, centered by season), from {args.first_season}:")
    print(table.to_string(float_format=lambda x: f"{x:.2f}"))


def _evaluate(args: argparse.Namespace) -> None:
    """Player projections, forecast and rate-vs-playing-time tables for player-projection models."""
    names = args.models or ["marcel_staff_optimized"]
    unknown = set(names) - set(REGISTRY)
    if unknown:
        raise ValueError(f"unknown models {sorted(unknown)}; choose from {sorted(REGISTRY)}")
    team_seasons, features = backtest.load_inputs()
    actual = projection_report.load_actual()
    results = backtest.load_results()
    from bucco.models.player_inputs import marcel_rosters
    pop = projection_report.population(actual, marcel_rosters("mlb_org"))
    players, forecasts, splits = {}, {}, {}
    for name in names:
        model = REGISTRY[name]()
        if not hasattr(model, "data"):
            raise ValueError(f"{name} is not a player-projection model")
        seasons = [s for s in backtest.supported_seasons(REGISTRY[name], team_seasons) or []
                   if s >= args.first_season]
        logging.getLogger(__name__).info("Evaluating %s", name)
        proj = projection_report.collect(model, features, seasons)
        players[name] = projection_report.player_table(proj, actual, pop)
        forecasts[name] = projection_report.forecast_table(proj, actual, results, name, seasons)
        splits[name] = projection_report.decomposition(proj, actual, seasons)
    fmt = {"float_format": lambda x: f"{x:.2f}"}
    last = max(int(team_seasons["season"].max()), args.first_season)
    print(f"Seasons {args.first_season}-{last} without 2020. Actual WAR is our own park-neutral "
          "approximation (see bucco.evaluate.projection_report).\n")
    for label in ("Hitters", "Pitchers"):
        table = pd.DataFrame({n: t.loc[label] for n, t in players.items()}).T
        table = table.dropna(axis=1, how="all").astype({"players": int})
        print(f"1. Player projection error, {label.lower()} (RMSE. Playing time and production: "
              "everyone on an Opening Day 40-man or in its organization's minor-league depth, or who "
              "played, 0 if not projected; rates: "
              "projected players who played enough, weighted by playing time):")
        print(table.to_string(**fmt), "\n")
    print("2. Forecast error (team WAR RMSE, centered by season; record from the wins backtest):")
    print(pd.DataFrame(forecasts).T.to_string(**fmt), "\n")
    for name, table in splits.items():
        print(f"3. Team WAR error, rate against playing time: {name}")
        print(table.to_string(**fmt), "\n")


def _fit_ml(args: argparse.Namespace) -> None:
    """Fit the learned player models walk-forward, print their holdout scores and save their
    predictions."""
    from bucco.models.ml import fielding, hitters, injuries, pitchers, positions

    fmt = {"float_format": lambda x: f"{x:.3f}"}
    if "fielding" in args.targets:          # first: the other models' Marcel inputs can use it
        preds = fielding.fit_and_save(out=None if args.no_save else fielding.PREDICTIONS)
        print("Hitter fielding runs per 600 PA (holdout RMSE, PA-weighted, "
              f"{fielding.SCORE_PA:.0f}+ PA; baseline: the 3:2:1 weighted average):")
        print(preds.attrs["scores"]["fielding"].to_string(**fmt), "\n")
        if not args.no_save:
            print(f"Saved {len(preds)} fielding predictions, {preds['season'].min()}-"
                  f"{preds['season'].max()}, to {fielding.PREDICTIONS}")
    if "positions" in args.targets:
        preds = positions.fit_and_save(out=None if args.no_save else positions.PREDICTIONS)
        print("Hitter positions next season (holdout, hitters with 50+ games, weighted by "
              "games; baseline: last season's): share of games misplaced, main position right, "
              "share of games at positions counted as his, how many:")
        print(preds.attrs["scores"].to_string(**fmt), "\n")
        if not args.no_save:
            print(f"Saved {len(preds)} position predictions, {preds['season'].min()}-"
                  f"{preds['season'].max()}, to {positions.PREDICTIONS}")
    if "pitchers" in args.targets:
        preds = pitchers.fit_and_save(roster_source=args.roster, save=not args.no_save)
        for name, table in preds.attrs["scores"].items():
            print(f"Pitcher {name} (holdout RMSE; baseline: Marcel or our pipeline):")
            print(table.to_string(**fmt), "\n")
        if not args.no_save:
            print(f"Saved {len(preds)} pitcher predictions, {preds['season'].min()}-"
                  f"{preds['season'].max()}, to {pitchers.PREDICTIONS[args.roster]}")
    if "hitters" in args.targets:
        org = args.roster == "mlb_org"
        target = hitters.PREDICTIONS_ORG if org else hitters.PREDICTIONS
        preds = hitters.fit_and_save(out=None if args.no_save else target,
                                     roster_source=args.roster, offense=not org)
        for name, table in preds.attrs["scores"].items():
            print(f"Hitter {name} (holdout RMSE; baseline: Marcel or our pipeline):")
            print(table.to_string(**fmt), "\n")
        if not args.no_save:
            print(f"Saved {len(preds)} hitter predictions, {preds['season'].min()}-"
                  f"{preds['season'].max()}, to {target}")
    if "injuries" in args.targets:
        preds = injuries.fit_and_save(out=None if args.no_save else injuries.PREDICTIONS)
        for kind, table in preds.attrs["scores"].items():
            print(f"{kind.capitalize()} injured-list time (holdout; base: earlier seasons' bin "
                  "shares; last: last season's days):")
            print(table.to_string(**fmt), "\n")
            print(f"{kind.capitalize()} calibration (tenths of expected days):")
            print(preds.attrs["calibration"][kind].to_string(**fmt), "\n")
        if not args.no_save:
            print(f"Saved {len(preds)} injured-list predictions, {preds['season'].min()}-"
                  f"{preds['season'].max()}, to {injuries.PREDICTIONS}")


def _forecast(args: argparse.Namespace) -> None:
    """Fit one model on all completed seasons and forecast the upcoming one."""
    if args.model not in REGISTRY:
        raise ValueError(f"unknown model {args.model!r}; choose from {sorted(REGISTRY)}")
    team_seasons, features = backtest.load_inputs()
    result = forecast.make_forecast(REGISTRY[args.model], team_seasons, features,
                                    season=args.season, as_of=args.as_of)
    if not args.no_save:
        forecast.save_forecast(result)
    print(forecast.format_forecast(result))


def _report(args: argparse.Namespace) -> None:
    """Write an HTML report from saved forecasts and backtest results."""
    if args.model and args.model not in REGISTRY:
        raise ValueError(f"unknown model {args.model!r}; choose from {sorted(REGISTRY)}")
    data = report_data.build_report_data(args.model, args.season, args.as_of)
    print(f"Wrote {render.write_report(data)}")


def _outlook(args: argparse.Namespace) -> None:
    """Write a team outlook page from the saved forecast and the player projections."""
    data = outlook_data.build_outlook_data(args.team.upper(), args.season, args.model,
                                           args.as_of)
    print(f"Wrote {outlook_render.write_outlook(data)}")


def _scenario(args: argparse.Namespace) -> None:
    """Re-optimize a team's lineup with players added or removed and show what changes."""
    from bucco.models.scenario import ScenarioError, ScenarioLab

    if not args.add and not args.remove:
        sys.exit("give at least one --add or --remove")
    try:
        lab = ScenarioLab(args.season, args.source)
        print(lab.run(args.team, add=args.add or (), remove=args.remove or ()).report())
    except ScenarioError as e:
        sys.exit(str(e))


def _leaderboard(args: argparse.Namespace) -> None:
    results = backtest.load_results(models=REGISTRY)
    print(leaderboard.leaderboard(results, args.first_season, args.include_shortened))
    if args.pirates:
        print("\nPirates error by season (wins, predicted minus actual):")
        print(leaderboard.pirates_view(results))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="bucco", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    extract = commands.add_parser("extract", help="download or read raw data")
    targets = extract.add_subparsers(dest="target", required=True)
    targets.add_parser("mlb-seasons", help="season calendar")
    standings = targets.add_parser("mlb-standings", help="final standings, one file per season")
    standings.add_argument("--seasons", type=int, nargs="*", help="only these seasons")
    standings.add_argument("--refresh", action="store_true", help="fetch again even if saved")
    schedules = targets.add_parser("mlb-schedules",
                                   help="regular-season schedules, one file per season")
    schedules.add_argument("--seasons", type=int, nargs="*", help="only these seasons")
    schedules.add_argument("--refresh", action="store_true", help="fetch again even if saved")
    positions = targets.add_parser("mlb-positions",
                                   help="who played where, one file per season (30 requests each)")
    positions.add_argument("--seasons", type=int, nargs="*", help="only these seasons")
    positions.add_argument("--refresh", action="store_true", help="fetch again even if saved")
    stats = targets.add_parser("mlb-player-stats",
                               help="batting and pitching lines by player, team and season, "
                                    "plus birth dates (one request per season)")
    stats.add_argument("--seasons", type=int, nargs="*", help="only these seasons")
    stats.add_argument("--refresh", action="store_true", help="fetch again even if saved")
    splits = targets.add_parser("mlb-park-splits",
                                help="team batting and pitching at home and on the road, for "
                                     "park factors (two requests per season)")
    splits.add_argument("--seasons", type=int, nargs="*", help="only these seasons")
    splits.add_argument("--refresh", action="store_true", help="fetch again even if saved")
    sav = targets.add_parser("savant",
                             help="Statcast season leaderboards from Baseball Savant: contact "
                                  "quality, plate discipline, sprint and pitch speed (from "
                                  "2015) and fielding run value (from 2016)")
    sav.add_argument("--seasons", type=int, nargs="*", help="only these seasons")
    sav.add_argument("--refresh", action="store_true", help="fetch again even if saved")
    psplits = targets.add_parser("mlb-player-splits",
                                 help="players' home/road and batter-side splits, for park "
                                      "factors by side (three requests per season)")
    psplits.add_argument("--seasons", type=int, nargs="*", help="only these seasons")
    psplits.add_argument("--refresh", action="store_true", help="fetch again even if saved")
    rosters = targets.add_parser("mlb-rosters",
                                 help="40-man rosters with injured-list status on each team's "
                                      "Opening Day (30 requests per season)")
    rosters.add_argument("--seasons", type=int, nargs="*", help="only these seasons")
    rosters.add_argument("--refresh", action="store_true", help="fetch again even if saved")
    gaps = targets.add_parser("mlb-roster-gaps",
                              help="players the Opening Day 40-man snapshot leaves out, recovered "
                                   "from offseason transactions (one request per season)")
    gaps.add_argument("--seasons", type=int, nargs="*", help="only these seasons")
    gaps.add_argument("--refresh", action="store_true", help="fetch again even if saved")
    minor = targets.add_parser("mlb-minor-batting",
                               help="minor-league batting, Triple-A to Single-A, by player, "
                                    "level and season (four requests per season)")
    minor.add_argument("--seasons", type=int, nargs="*", help="only these seasons")
    minor.add_argument("--refresh", action="store_true", help="fetch again even if saved")
    mpit = targets.add_parser("mlb-minor-pitching",
                              help="minor-league pitching, Triple-A to Single-A, by player, "
                                   "level and season (four requests per season)")
    mpit.add_argument("--seasons", type=int, nargs="*", help="only these seasons")
    mpit.add_argument("--refresh", action="store_true", help="fetch again even if saved")
    iltx = targets.add_parser("mlb-il-transactions",
                              help="injured-list placements, transfers and activations by "
                                   "season (one request per season)")
    iltx.add_argument("--seasons", type=int, nargs="*", help="only these seasons")
    iltx.add_argument("--refresh", action="store_true", help="fetch again even if saved")
    maff = targets.add_parser("mlb-minor-affiliates",
                              help="minor-league teams and the organization each belonged to, "
                                   "by season (one request per season)")
    maff.add_argument("--seasons", type=int, nargs="*", help="only these seasons")
    maff.add_argument("--refresh", action="store_true", help="fetch again even if saved")
    targets.add_parser("projections", help="check and save hand-collected projections")
    targets.add_parser("player-projections",
                       help="check and save hand-downloaded player projections (ZiPS etc.)")
    targets.add_parser("all", help="all of the above")
    extract.set_defaults(func=_extract)

    build = commands.add_parser("build", help="run dbt (models, seeds and tests)")
    build.add_argument("dbt_args", nargs=argparse.REMAINDER, help="passed to dbt as given")
    build.set_defaults(func=_build)

    bt = commands.add_parser("backtest", help="score models on every past season")
    bt.add_argument("--models", nargs="*", help=f"default: all of {sorted(REGISTRY)}")
    bt.add_argument("--first-season", type=int, help="only score seasons from this year on")
    bt.add_argument("--include-shortened", action="store_true",
                    help="score the 60-game 2020 season too (left out by default)")
    bt.set_defaults(func=_backtest)

    fc = commands.add_parser("forecast", help="forecast the upcoming season with a model")
    fc.add_argument("--model", required=True, help=f"one of {sorted(REGISTRY)}")
    fc.add_argument("--season", type=int, help="default: the season after the latest complete one")
    fc.add_argument("--as-of", type=date.fromisoformat, metavar="YYYY-MM-DD",
                    help="forecast date to record (default: today)")
    fc.add_argument("--no-save", action="store_true", help="print only; do not store")
    fc.set_defaults(func=_forecast)

    rep = commands.add_parser("report", help="write an HTML forecast report")
    rep.add_argument("--model", help="default: the best model on the leaderboard")
    rep.add_argument("--season", type=int, help="default: the upcoming season")
    rep.add_argument("--as-of", metavar="YYYY-MM-DD",
                     help="use the saved forecast with this as-of date (default: latest)")
    rep.set_defaults(func=_report)

    out = commands.add_parser("outlook", help="write a team outlook page (positions, free agents)")
    out.add_argument("--team", default="PIT", help="team abbreviation (default: PIT)")
    out.add_argument("--model", default="steamer_optimized",
                     help="a player-projection model (default: steamer_optimized)")
    out.add_argument("--season", type=int, help="default: the latest season with a forecast")
    out.add_argument("--as-of", metavar="YYYY-MM-DD",
                     help="use the saved forecast with this as-of date (default: latest)")
    out.set_defaults(func=_outlook)

    scen = commands.add_parser("scenario",
                               help="re-optimize a team's lineup with players added or removed")
    scen.add_argument("--team", default="PIT", help="team abbreviation (default: PIT)")
    scen.add_argument("--add", action="append", metavar="PLAYER",
                      help="a free agent or another team's player, by name or MLBAM id "
                           "(repeat for several)")
    scen.add_argument("--remove", action="append", metavar="PLAYER",
                      help="one of the team's own players (repeat for several)")
    scen.add_argument("--source", default="steamer", help="projection source (default: steamer)")
    scen.add_argument("--season", type=int, help="default: the latest projected season")
    scen.set_defaults(func=_scenario)

    board = commands.add_parser("leaderboard", help="show saved backtest results")
    board.add_argument("--pirates", action="store_true", help="also show Pirates errors")
    board.add_argument("--first-season", type=int, help="only score seasons from this year on")
    board.add_argument("--include-shortened", action="store_true",
                    help="score the 60-game 2020 season too (left out by default)")
    board.set_defaults(func=_leaderboard)

    tw = commands.add_parser("team-war",
                             help="score player-projection models on projected vs actual team "
                                  "WAR (an intermediate check without game luck)")
    tw.add_argument("--models", nargs="*", help="default: every player-projection model")
    tw.add_argument("--first-season", type=int, default=2012,
                    help="first season scored (default 2012, the first all of them cover)")
    tw.set_defaults(func=_team_war)

    ev = commands.add_parser("evaluate",
                             help="player projection error (rate, playing time, production), "
                                  "forecast error (team WAR, record) and how much of it is rate "
                                  "or playing time")
    ev.add_argument("--models", nargs="*", help="default: marcel_staff_optimized")
    ev.add_argument("--first-season", type=int, default=2012,
                    help="first season scored (default 2012)")
    ev.set_defaults(func=_evaluate)

    fml = commands.add_parser("fit-ml",
                              help="fit the learned player models (pitcher innings and rates, "
                                   "hitter PA), print their holdout scores and save their "
                                   "predictions for marcel_ml_pitchers and marcel_ml_hitter_pa")
    fml.add_argument("--targets", nargs="*", choices=["pitchers", "hitters", "injuries", "fielding", "positions"],
                     default=["pitchers", "hitters"],
                     help="default: pitchers and hitters (injuries: injured-list time, for the "
                          "injury simulation; fielding: hitters' fielding runs, fitted first; positions: where hitters "
                          "play, for the lineup optimizer)")
    fml.add_argument("--no-save", action="store_true",
                     help="score only; keep the saved predictions")
    fml.add_argument("--roster", choices=["mlb", "mlb_org"], default="mlb",
                     help="rosters the innings model learns on: Opening Day 40-man (mlb, for "
                          "marcel_ml_pitchers) or plus minor-league depth (mlb_org, an "
                          "experiment: load_marcel_data(pitcher_roster='mlb_org'))")
    fml.set_defaults(func=_fit_ml)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        args.func(args)
    except (subprocess.CalledProcessError, ValueError, RuntimeError) as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
