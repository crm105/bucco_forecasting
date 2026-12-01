{#
  Defensive Runs Saved from Baseball-Reference's WAR batting table, typed and summed over a
  player's team stints: one row per season and player, from 2003. Runs saved (positive) in the
  field, in total and by part, and the positional adjustment. Not centered: league totals drift
  from zero in some seasons (2013: -220 runs), so users center by season.
#}

select
    cast(season as integer)                     as season,
    cast(mlbam_id as bigint)                    as mlbam_id,
    max(bref_id)                                as bref_id,
    bool_and(is_pitcher)                        as is_pitcher,
    cast(sum(pa) as integer)                    as pa,
    cast(sum(games) as integer)                 as games,
    cast(sum(innings) as double)                as innings,
    cast(sum(fielding_runs) as double)          as drs_runs,
    cast(sum(infield_runs) as double)           as drs_infield_runs,
    cast(sum(outfield_runs) as double)          as drs_outfield_runs,
    cast(sum(catcher_runs) as double)           as drs_catcher_runs,
    cast(sum(good_plays_runs) as double)        as drs_good_plays_runs,
    cast(sum(position_runs) as double)          as position_runs
from {{ source('bref', 'war_batting') }}
where mlbam_id is not null
group by season, mlbam_id
