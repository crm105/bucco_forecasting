{# Shrunk rates for the learned models: for each rate in `rates` (a difference from the league
   average, so the league is 0), each season weighting (shrink_weights) and each amount of
   league-average volume R (shrink_volumes),

       s{R}{w}_{rate} = sum_k w_k * rate_k * vol_k / (sum_k w_k * vol_k + R)

   over the three seasons before (y1_ to y3_ columns of the relation; seasons with no rate left
   out), and the reliability rel{R}{w} = sum_k w_k * vol_k / (sum_k w_k * vol_k + R) of the
   seasons with a playing-time volume. w "e": equal weights; "r": 5/4/3, most recent first, scaled to sum to 3 like
   the equal ones, so R is the same amount of volume in both. #}

{% macro shrink_weights() %}{{ return({'e': [1, 1, 1], 'r': [1.25, 1.0, 0.75]}) }}{% endmacro %}
{% macro shrink_volumes() %}{{ return([200, 600, 1200]) }}{% endmacro %}

{% macro shrunk_rates(rates, vol) %}
    {% for w, ws in shrink_weights().items() %}
    {% for r in shrink_volumes() %}
    ({% for k in [1, 2, 3] %}{{ ws[k - 1] }} * coalesce(y{{ k }}_{{ vol }}, 0){{ " + " if not loop.last }}{% endfor %})
        / ({% for k in [1, 2, 3] %}{{ ws[k - 1] }} * coalesce(y{{ k }}_{{ vol }}, 0){{ " + " if not loop.last }}{% endfor %} + {{ r }})
        as rel{{ r }}{{ w }},
    {% for c in rates %}
    ({% for k in [1, 2, 3] %}coalesce({{ ws[k - 1] }} * y{{ k }}_{{ c }} * y{{ k }}_{{ vol }}, 0){{ " + " if not loop.last }}{% endfor %})
        / ({% for k in [1, 2, 3] %}case when y{{ k }}_{{ c }} is not null then {{ ws[k - 1] }} * coalesce(y{{ k }}_{{ vol }}, 0) else 0 end{{ " + " if not loop.last }}{% endfor %} + {{ r }})
        as s{{ r }}{{ w }}_{{ c }},
    {% endfor %}
    {% endfor %}
    {% endfor %}
{% endmacro %}
