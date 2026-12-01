{#
  Pitchers' MLB lines as a starter and as a reliever, typed. One row per season, pitcher and role
  (starter, reliever).
#}

select
    cast(season as integer)          as season,
    cast(mlbam_id as bigint)         as mlbam_id,
    role,
    {% for c in ['games', 'gs', 'outs', 'bf'] %}
    cast({{ c }} as integer)         as {{ c }}{{ "," if not loop.last }}
    {% endfor %}
from {{ source('mlb_api', 'role_splits') }}
