# bucco_forecasting

A hobby project to forecast the Pittsburgh Pirates' regular season record before Opening Day.

The project started out predicting the outcome of individual Pirates games; that version is kept at the git tag `pre-cleanup` (folder `legacy/`). The current goal is a full-season forecast, starting with the 2027 season.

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
    wins["Team WAR to wins<br/>line fitted on earlier seasons,<br/>strength of schedule"]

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
- **Team forecast:** for each simulated injured-list draw, the lineup and staff optimizers share out plate appearances and innings to get team WAR. Innings no rostered pitcher covers are credited by the organization's depth, then team WAR becomes wins, adjusted for each team's schedule.
- **Outputs:** the same model is scored on past seasons (`bucco backtest`), forecasts the upcoming one (`bucco forecast`), and feeds the HTML report and the team outlook. Steamer through the same lineup optimizer, and the naive baselines, are scored alongside as benchmarks.

## What the forecast will look like

Each forecast gives a range, not just a single number. For example: "78 wins, 80% chance of finishing between 69 and 87, 14% playoff odds." (Those numbers are made up to show the format.)

Each preseason forecast will include:

- Expected wins and a likely range
- Odds of finishing in each spot in the division
- Playoff odds

The forecast can be re-run during the offseason as trades, signings and injuries happen. The version on Opening Day is the one that counts. Updating the forecast during the season is planned for a later phase.

## How it works

The plan is to start with a very simple model and add more involved ones over time. Every model is tested the same way: predict the record of every MLB team for each past season from 2001 to 2026, using only information that was available before that season started. A new model only replaces the current one if it does better on that test.

All 30 teams are used for testing because the Pirates alone only give about 25 seasons, which isn't enough to tell good models from lucky ones.

The planned models, roughly in order:

| Step | Model | Idea |
| --- | --- | --- |
| 0 | Constant | Every team wins 81 |
| 1 | Last year | Every team repeats last season's record |
| 2 | Damped-trend smoothing | Smooth each team's win history into a level and a trend, with settings shared across all teams |
| 3 | Blend of public forecasts | Weight preseason projections from established forecasters, plus betting win totals if historical data can be found |
| 4 | FanGraphs team WAR | Turn projected team WAR into wins |
| 5a | Roster, public player projections | Add up projected WAR for each player on the roster using systems like ZiPS, Steamer and PECOTA |
| 5b | Roster, own player projections | Same as 5a, but with player projections built here (recent seasons, aging, regression to average) |
| 6 | Season simulation | Simulate the actual schedule thousands of times to get the win range, division finish and playoff odds |
| 7 | In-season updates | Adjust the preseason forecast as games are played |
| 8 | Ensemble | Combine the best models |
| 9 | What-if scenarios | Estimate how a trade, injury or player slump changes the forecast |

### What counts as a good forecast

Even a perfect model would miss by about 6 wins in a typical season, just from the luck of 162 games. Roughly:

- Guessing 81 wins for every team misses by about 11 wins.
- The best public projection systems miss by about 7 to 8 wins.

So the room for improvement is small, and the testing has to be careful enough to tell real gains from noise. These figures are estimates and will be checked against this project's own backtests.

## Data

- **MLB Stats API:** the season calendar and final standings for every team, 2000 to now. This is the source for the first steps (checked: 30 teams every season, team IDs stay the same through moves and renames)
- **Public projections:** FanGraphs, ZiPS, Steamer, PECOTA, betting win totals. Collected by hand for now, since no free historical archive has been confirmed. See [data/manual/projections](data/manual/projections/README.md)
- **Player history:** every player's batting and pitching line since 2000, plus birth dates, from the MLB Stats API. The base for our own player projections (step 5b). See [docs/R&D/player_history.md](docs/R&D/player_history.md)
- **Retrosheet and the Chadwick Bureau register:** game logs, schedules and a player ID crosswalk, for the later steps

Data that can be downloaded again isn't stored in the repo. Instead, each source has a written description of how to fetch it. The exception is data that changes or disappears, such as preseason projections, betting lines and Opening Day rosters. Copies of those are kept so past forecasts can be reproduced.

## Tools

- DuckDB for storage, with raw downloads saved as Parquet files
- dbt for cleaning and joining data
- Python (pandas, NumPy, scikit-learn, statsmodels) for models and simulation
- A small command-line tool to run each step, with scheduled runs added once in-season updates start
- uv for managing the Python environment

## Status

- [x] Plan written
- [x] Old per-game model archived (git tag `pre-cleanup`)
- [x] Set up the new project layout and load historical team records
- [x] Build the testing setup and the first simple models
- [x] Own player projections: learned hitter, pitcher and injured-list models, lineups and staffs re-optimized over simulated injured-list draws (`ml_il_sim_depth`, the production model; Steamer through the same lineup optimizer is the benchmark)
- [ ] Publish a first 2027 forecast before Opening Day

On 2026-12-08 everything outside the production model, its benchmarks and their checks was removed: the Marcel, ZiPS, depth-chart and blended models, experiment switches and scripts, and unused dbt models. It is all at the git tag `pre-cleanup`; the write-ups stay in [docs/R&D](docs/R&D/).

The full plan, including goals, data rules, risks and decisions made so far, is in [docs/planning](docs/planning/img/Bucco%20Forecasting%20Season%20Win%20Model%20Plan.md).

A guide to every command-line step is in [docs/cli.md](docs/cli.md).
