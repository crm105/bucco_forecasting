{#
  What each player actually did for each team in a season, as batter and as pitcher: playing time
  (PA or innings) and our approximate park-neutral WAR (`war_approx_neutral`), with the off_runs
  or pitching runs behind it. A player who played for several teams has his season split by his
  share of games in the field (batters, DH included) or innings pitched (pitchers) with each; one
  with no fielding rows goes to his last team. The actual side of the projection evaluation
  (bucco.evaluate.projection_report) and of team_war_seasons.

  From 2016 a batter's WAR includes his measured fielding over the season's runs per win, split
  like the rest: for non-catchers the mean of Statcast fielding run value (stg_savant__fielding)
  and Defensive Runs Saved (stg_bref__fielding, centered on the league's runs per PA that season),
  the two measures our projection blends. DRS here is Baseball-Reference's total plus its
  double-play and outfield-arm parts, which the total leaves out and Statcast's includes. For
  catchers Statcast's alone (it has framing, Baseball-Reference's DRS does not). A catcher played
  at least half his games in the field at catcher that season. A missing measure counts 0; with
  neither, fielding_runs is null. Before 2016 there is no measured fielding (fielding_runs is
  null) and WAR is offense plus positional adjustment only.
#}

with fielding as (

    select
        season,
        mlbam_id,
        team_id,
        case when position = 'P' then 'pitching' else 'batting' end           as part,
        sum(case when position = 'P' then innings else games end)             as weight
    from {{ ref('stg_mlb__fielding') }}
    group by 1, 2, 3, 4

),

catchers as (

    select
        season,
        mlbam_id,
        sum(case when position = 'C' then games else 0 end) >= 0.5 * sum(games) as is_catcher
    from {{ ref('stg_mlb__fielding') }}
    where position <> 'P'
    group by 1, 2

),

drs_league as (

    select b.season, sum(coalesce(d.drs_runs, 0) + coalesce(d.drs_infield_runs, 0)
                         + coalesce(d.drs_outfield_runs, 0)) / sum(b.pa) as drs_per_pa
    from {{ ref('player_batting_seasons') }} as b
    left join {{ ref('stg_bref__fielding') }} as d
        on d.season = b.season and d.mlbam_id = b.mlbam_id
    where not b.is_pitcher and b.pa > 0
    group by 1

),

measured as (

    select
        b.season,
        b.mlbam_id,
        case
            when b.season < (select min(season) from {{ ref('stg_savant__fielding') }}) then null
            when f.fielding_runs is null and d.drs_runs is null then null
            when coalesce(c.is_catcher, false) then coalesce(f.fielding_runs, 0)
            else (coalesce(f.fielding_runs, 0)
                  + coalesce(d.drs_runs, 0) + coalesce(d.drs_infield_runs, 0)
                  + coalesce(d.drs_outfield_runs, 0) - b.pa * coalesce(dl.drs_per_pa, 0)) / 2
        end                                                                    as fielding_runs
    from {{ ref('player_batting_seasons') }} as b
    left join {{ ref('stg_savant__fielding') }} as f
        on f.season = b.season and f.mlbam_id = b.mlbam_id
    left join {{ ref('stg_bref__fielding') }} as d
        on d.season = b.season and d.mlbam_id = b.mlbam_id
    left join catchers as c on c.season = b.season and c.mlbam_id = b.mlbam_id
    left join drs_league as dl on dl.season = b.season
    where not b.is_pitcher

),

players as (

    select b.season, b.mlbam_id, b.last_team_id, 'batting' as part, b.pa as playing_time,
           b.war_approx_neutral + coalesce(f.fielding_runs / lg.runs_per_win, 0)  as war,
           b.off_runs_neutral as runs, f.fielding_runs
    from {{ ref('player_batting_seasons') }} as b
    inner join {{ ref('league_seasons') }} as lg on lg.season = b.season
    left join measured as f
        on f.season = b.season and f.mlbam_id = b.mlbam_id
    where not b.is_pitcher
    union all
    select season, mlbam_id, last_team_id, 'pitching' as part, outs / 3.0 as playing_time,
           war_approx_neutral as war, pitching_runs_neutral as runs,
           cast(null as double) as fielding_runs
    from {{ ref('player_pitching_seasons') }}

),

shared as (

    select
        players.season,
        players.mlbam_id,
        players.part,
        coalesce(fielding.team_id, players.last_team_id)                       as team_id,
        coalesce(fielding.weight / nullif(sum(fielding.weight) over (
            partition by players.season, players.mlbam_id, players.part), 0), 1.0) as share,
        players.playing_time,
        players.war,
        players.runs,
        players.fielding_runs
    from players
    left join fielding
        on fielding.season = players.season
        and fielding.mlbam_id = players.mlbam_id
        and fielding.part = players.part
        and fielding.weight > 0

)

select
    season,
    mlbam_id,
    team_id,
    part,
    share,
    playing_time * share                                                       as playing_time,
    war * share                                                                as war,
    runs * share                                                               as runs,
    fielding_runs * share                                                      as fielding_runs
from shared
where team_id is not null
