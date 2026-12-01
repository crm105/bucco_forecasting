{#
  Shrunk history inputs for the learned hitter models, one row per row of ml_batter_features:

  * s{R}{w}_* and rel{R}{w} (macro shrunk_rates): each rate of the three seasons before,
    weighted equally (e) or 5/4/3 (r, scaled to sum to 3) by PA, pulled toward the league
    average (0: the rates are differences from it) as if R more PA of league-average hitting
    were added (R = 200, 600, 1200), and how much of the result is his own (rel).
  * Playing-time baselines: pt_a_pa = 0.5 x last season's PA + 0.1 x the season before, pt_b_pa
    the 5/4/3-weighted average of the three seasons before; the same of MLB-only PA (pt_*_mlb_pa).

  Fixed functions of each player's own history: no projection is an input.
#}

{% set rates = ['off600', 'off600_mle', 'k', 'bbr', 'hrr', 'sbr', 'iso', 'babip'] %}

select
    season,
    mlbam_id,
    {{ shrunk_rates(rates, 'pa') }}
    {% for v in ['pa', 'mlb_pa'] %}
    0.5 * coalesce(y1_{{ v }}, 0) + 0.1 * coalesce(y2_{{ v }}, 0) as pt_a_{{ v }},
    (5 * coalesce(y1_{{ v }}, 0) + 4 * coalesce(y2_{{ v }}, 0) + 3 * coalesce(y3_{{ v }}, 0)) / 12.0
        as pt_b_{{ v }}{{ "," if not loop.last }}
    {% endfor %}
from {{ ref('ml_batter_features') }}
