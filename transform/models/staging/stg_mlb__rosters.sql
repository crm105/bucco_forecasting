{#
  Opening Day 40-man rosters from the MLB Stats API, typed. One row per season, team and player:
  the dated roster, plus players it leaves out although they were on it (`roster_gaps`).
#}

with listed as (

    select season, team_id, snapshot_date, mlbam_id, player_name, position, status_code,
        status_description
    from {{ source('mlb_api', 'rosters') }}
    union all
    select g.season, g.team_id, g.snapshot_date, g.mlbam_id, g.player_name, g.position,
        g.status_code, g.status_description
    from {{ source('mlb_api', 'roster_gaps') }} as g
    where not exists (select 1 from {{ source('mlb_api', 'rosters') }} as r
                      where r.season = g.season and r.mlbam_id = g.mlbam_id)

)


select
    cast(season as integer)          as season,
    cast(team_id as integer)         as team_id,
    cast(snapshot_date as date)      as snapshot_date,
    cast(mlbam_id as bigint)         as mlbam_id,
    trim(player_name)                as player_name,
    upper(trim(position))            as position,
    upper(trim(status_code))         as status_code,
    trim(status_description)         as status_description
from listed
