{#
  Statcast pitch arsenals from Baseball Savant, typed. One row per season and pitcher (every
  pitcher with a PA against), from 2015: for each pitch type its usage (percent of his pitches),
  speed (mph), spin (rpm), horizontal break (inches, catcher's view: negative toward a
  right-hander's arm side) and induced vertical break (inches); arm angle (degrees) from 2020.
  A pitch type he did not throw is null.
#}

{% set types = ['ff', 'si', 'fc', 'sl', 'st', 'sv', 'cu', 'ch', 'fs', 'kn'] %}

select
    cast(season as integer)       as season,
    cast(mlbam_id as bigint)      as mlbam_id,
    cast(pa as integer)           as pa,
    cast(arm_angle as double)     as arm_angle,
    {% for t in types %}
    {% for m in ['usage', 'speed', 'spin', 'hbreak', 'ivb'] %}
    cast({{ t }}_{{ m }} as double) as {{ t }}_{{ m }}{{ "," if not loop.last }}
    {% endfor %}{{ "," if not loop.last }}
    {% endfor %}
from {{ source('savant', 'arsenal') }}
