-- Every lagged input in the learned models' feature tables must be the player's line from the
-- season it names (y1_ is season - 1 ... y4_ is season - 4; Statcast sc1_ .. sc3_ likewise),
-- never the target season or later: each row's playing time is checked against the history.

{% for kind, vol in [('batter', 'pa'), ('pitcher', 'bf')] %}
{% for k in [1, 2, 3, 4] %}
select '{{ kind }} y{{ k }}' as input, f.season, f.mlbam_id
from {{ ref('ml_' ~ kind ~ '_features') }} as f
left join {{ ref('int__ml_' ~ kind ~ '_seasons') }} as h
    on h.mlbam_id = f.mlbam_id and h.season = f.season - {{ k }}
where f.y{{ k }}_{{ vol }} is distinct from coalesce(h.{{ vol }}, 0)
union all
{% endfor %}
{% endfor %}
{% for k in [1, 2, 3] %}
select 'statcast sc{{ k }}' as input, f.season, f.mlbam_id
from {{ ref('ml_statcast_features') }} as f
left join {{ ref('stg_savant__players') }} as s
    on s.player_type = f.player_type and s.mlbam_id = f.mlbam_id and s.season = f.season - {{ k }}
where f.sc{{ k }}_sc_pa is distinct from s.pa
{{ "union all" if not loop.last }}
{% endfor %}
