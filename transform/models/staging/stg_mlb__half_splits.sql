{#
  Players' lines before and after the All-Star break, typed. One row per season, player, group
  (batting, pitching) and half (first, second). Batting columns are null on pitching rows and
  the other way round.
#}

select
    cast(season as integer)          as season,
    cast(mlbam_id as bigint)         as mlbam_id,
    "group"                          as player_group,
    half,
    cast(last_team_id as integer)    as last_team_id,
    {% for c in ['pa', 'ab', 'h', 'doubles', 'triples', 'hr', 'bb', 'ibb', 'hbp', 'so', 'sb',
                 'sf', 'games', 'bf', 'outs', 'gs', 'ground_outs', 'air_outs'] %}
    cast({{ c }} as integer)         as {{ c }}{{ "," if not loop.last }}
    {% endfor %}
from {{ source('mlb_api', 'half_splits') }}
