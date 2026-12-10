# bucco_forecasting

A hobby project to forecast the Pittsburgh Pirates' regular-season record before Opening Day, starting with the 2027 season. It forecasts every MLB team, because that is how the model is tested.

The project started out predicting the outcome of individual Pirates games; that version is kept at the git tag `pre-cleanup` (folder `legacy/`).

## How the forecast is built

The production model, `ml_il_sim_depth`, runs from raw data to the report like this:

```mermaid
flowchart TD
    src["MLB Stats API, Baseball Savant,<br/>Baseball-Reference, FanGraphs<br/>projection downloads"]
    ext["bucco extract<br/>raw Parquet in data/cache"]
    stg["dbt staging<br/>one cleaned table per source"]
    int["dbt intermediate<br/>player and team seasons, IL stints, parks"]
    marts["dbt marts<br/>ML feature tables, park factors,<br/>org depth, team seasons, schedule"]

    rate["Rate models<br/>hitter offense, pitcher FIP-based runs"]
    pt["Playing-time models<br/>PA and innings; international<br/>signings from their contracts"]
    il["Injured-list model<br/>chance of IL days in each range"]
    fld["Defense<br/>positional adjustment, outside Def,<br/>half Statcast, half DRS fielding"]

    sim["Injured-list simulation<br/>lineup and staff optimizers<br/>re-run in each draw"]
    depth["Depth credit<br/>replacement innings valued<br/>by org depth"]
    wins["Team runs to wins<br/>line fitted on earlier seasons,<br/>strength of schedule"]

    bt["bucco backtest / evaluate<br/>every team, 2012 to 2026"]
    fc["bucco forecast<br/>upcoming season, saved by as-of date"]
    rep["bucco report / bucco outlook<br/>HTML pages in reports/"]

    src --> ext --> stg --> int --> marts
    marts --> rate & pt & il & fld
    rate & pt & il & fld --> sim
    sim --> depth --> wins
    wins --> bt & fc
    bt --> rep
    fc --> rep
```

- **Extract and build:** `bucco extract` downloads each source unchanged; `bucco build` runs dbt, which cleans each source (staging), joins players, teams and seasons (intermediate) and writes the tables the models read (marts).
- **Player models:** `bucco fit-ml` fits learned models walk-forward, so each season is predicted only from earlier ones: a rate and a playing-time model for hitters and for pitchers, and an injured-list model for both. International signings' first season comes from their contracts. Defense comes from each player's positions, outside projections and his fielding record: for non-catchers half Statcast fielding run value and half Defensive Runs Saved, for catchers Statcast alone (it includes framing).
- **Team forecast:** for each simulated injured-list draw, the lineup and staff optimizers share out plate appearances and innings to get team WAR. Innings no rostered pitcher covers are credited by the organization's depth, then team WAR, turned back into runs, becomes wins, adjusted for each team's schedule.
- **Outputs:** the same model is scored on past seasons (`bucco backtest`), forecasts the upcoming one (`bucco forecast`), and feeds the HTML report and the team outlook. Steamer through the same lineup optimizer, and the naive baselines, are scored alongside as benchmarks.

## What the forecast looks like

Each team gets expected wins and an 80% range. The 2027 Pirates, as of 2026-12-09: **80.1 wins, 80% chance of finishing between 68 and 92.** The forecast is saved by date, so it can be re-run as trades, signings and injuries happen; the version on Opening Day is the one that counts.

Two HTML pages are built from it (in [reports/](reports/)): a league-wide report and a Pirates outlook (positions against the league, lineup, division, free-agent targets).

Not built yet: odds of finishing in each spot in the division, playoff odds, and updates during the season.

## How models are tested

Every model predicts the record of every MLB team for past seasons, using only what was known before each season started, and a new model replaces the production one only if it does better on that test. All 30 teams are used because the Pirates alone give too few seasons to tell a good model from a lucky one. The production model is tested on 2012–2026 (the seasons with preseason player projections to compare against); the 60-game 2020 season is left out.

**Backtest, 2012–2026 without 2020 (420 team-seasons; wins, RMSE = typical size of a miss, larger misses weighted more)**

| Model | What it is | RMSE | Mean absolute miss |
| --- | --- | --- | --- |
| `ml_il_sim_depth` | Production: our own learned player projections (diagram above) | **9.30** | **7.42** |
| `steamer_optimized` | Benchmark: Steamer's public player projections through the same lineup optimizer | 9.58 | 7.71 |
| `last_year` | Every team repeats last season's record | 11.77 | 9.50 |
| `constant` | Every team wins 81 | 12.38 | 10.08 |

`bucco leaderboard` prints this table. Each player model is also judged on how well it projects individual players (`bucco evaluate`); see [docs/R&D/evaluation.md](docs/R&D/evaluation.md).

Models were added in order of complexity: damped-trend smoothing of each team's record, public player projections (ZiPS, Steamer) through our own depth chart and lineup optimizer, a Marcel projection, then the learned models. Everything except the production model and its benchmarks was removed on 2026-12-08 and is kept at the git tag `pre-cleanup`; the write-ups of every experiment are in [docs/R&D](docs/R&D/).

### What counts as a good forecast

Even a perfect model would miss by about 6 wins in a typical season, just from the luck of 162 games. Guessing 81 wins for every team misses by about 12 here. Published estimates put the best public projection systems at about 7 to 8 wins; Steamer's player projections through our own lineup optimizer miss by 9.6 on this test, which is not the same as FanGraphs' own team forecast. So the room for improvement is small, and the testing has to be careful enough to tell real gains from noise.

## Data

- **MLB Stats API:** standings and schedules (from 2000), every player's batting and pitching lines (from 2000) and minor-league lines (from 2006), positions played, home/road, platoon, half-season and starter/reliever splits, Opening Day 40-man rosters (from 2009) and injured-list transactions.
- **Baseball Savant (Statcast):** season leaderboards (contact quality, plate discipline, sprint speed), fielding run value (from 2016) and pitch-by-pitch data (from 2015), the base for our own pitch grades.
- **Baseball-Reference:** Defensive Runs Saved, from its published WAR inputs.
- **FanGraphs player projections:** Steamer and ZiPS, downloaded by hand for 2012–2027 (see [data/manual/projections](data/manual/projections/README.md)). Used as the benchmark and for outside defense ratings.
- **Kept by hand:** international signings and qualifying offers ([data/manual](data/manual/)), for players with no MLB record.

Data that can be downloaded again isn't stored in the repo; each extract module says how to fetch it. Data that changes or disappears, such as preseason projections and Opening Day rosters, is kept so past forecasts can be reproduced.

## Tools

- DuckDB for storage, with raw downloads saved as Parquet files
- dbt for cleaning and joining data
- Python (pandas, NumPy, scikit-learn, statsmodels, SHAP) for the models and simulation
- The `bucco` command-line tool runs each step; see [docs/cli.md](docs/cli.md)
- uv for the Python environment; pytest and ruff for checks

## Status

- [x] Plan written
- [x] Old per-game model archived (git tag `pre-cleanup`)
- [x] Project layout, historical team records, testing setup and simple models
- [x] Own player projections: learned hitter, pitcher and injured-list models, lineups and staffs re-optimized over simulated injured-list draws (`ml_il_sim_depth`, the production model; Steamer through the same lineup optimizer is the benchmark)
- [x] League report and Pirates outlook pages
- [ ] Division and playoff odds
- [ ] Publish a first 2027 forecast before Opening Day
- [ ] Updates during the season

The full plan, including goals, data rules, risks and decisions made so far, is in [docs/planning](docs/planning/img/Bucco%20Forecasting%20Season%20Win%20Model%20Plan.md).
