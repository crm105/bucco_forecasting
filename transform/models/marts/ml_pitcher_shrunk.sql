{#
  Shrunk history inputs for the learned pitcher models, one row per row of ml_pitcher_features:

  * s{R}{w}_* and rel{R}{w} (macro shrunk_rates): each FIP run part per 700 batters faced and the
    ground-out share (all differences from the league average) of the three seasons before,
    weighted equally (e) or 5/4/3 (r, scaled to sum to 3) by batters faced, pulled toward the
    league average as if R more batters faced of league-average pitching were added (R = 200,
    600, 1200), and how much of the result is his own (rel). s{R}{w}_fip700 is the sum of the
    four run parts. The same for the parts with minor-league lines translated to MLB
    equivalents (*_mle, int__ml_pitcher_seasons), summed as s{R}{w}_fip700_mle.
  * Playing-time baselines: pt_a_* = 0.5 x last season + 0.1 x the season before, pt_b_* the
    5/4/3-weighted average of the three seasons before, of innings, MLB innings, starts and MLB
    starts.

  Fixed functions of each player's own history: no projection is an input.
#}

{% set parts = ['k700', 'bb700', 'hr700', 'other700'] %}
{% set parts_mle = ['k700_mle', 'bb700_mle', 'hr700_mle', 'other700_mle'] %}

with shrunk as (

    select
        *,
        {{ shrunk_rates(parts + parts_mle + ['go'], 'bf') }}
        {% for v in ['ip', 'mlb_ip', 'gs', 'mlb_gs'] %}
        0.5 * coalesce(y1_{{ v }}, 0) + 0.1 * coalesce(y2_{{ v }}, 0) as pt_a_{{ v }},
        (5 * coalesce(y1_{{ v }}, 0) + 4 * coalesce(y2_{{ v }}, 0) + 3 * coalesce(y3_{{ v }}, 0))
            / 12.0 as pt_b_{{ v }}{{ "," if not loop.last }}
        {% endfor %}
    from {{ ref('ml_pitcher_features') }}

)

select
    season,
    mlbam_id,
    {% for w in shrink_weights() %}
    {% for r in shrink_volumes() %}
    rel{{ r }}{{ w }},
    {% for c in parts + parts_mle + ['go'] %}
    s{{ r }}{{ w }}_{{ c }},
    {% endfor %}
    {% for c in parts %}s{{ r }}{{ w }}_{{ c }}{{ " + " if not loop.last }}{% endfor %} as s{{ r }}{{ w }}_fip700,
    {% for c in parts_mle %}s{{ r }}{{ w }}_{{ c }}{{ " + " if not loop.last }}{% endfor %} as s{{ r }}{{ w }}_fip700_mle,
    {% endfor %}
    {% endfor %}
    {% for v in ['ip', 'mlb_ip', 'gs', 'mlb_gs'] %}
    pt_a_{{ v }},
    pt_b_{{ v }}{{ "," if not loop.last }}
    {% endfor %}
from shrunk
