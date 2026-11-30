{# Batting rates of the line in relation `x` (per PA, ISO per at-bat, BABIP), as columns k, bbr, hrr,
   sbr, iso, babip. #}
{% macro batting_rates(x) %}
        {{ x }}.so / nullif({{ x }}.pa, 0) as k,
        {{ x }}.bb / nullif({{ x }}.pa, 0) as bbr,
        {{ x }}.hr / nullif({{ x }}.pa, 0) as hrr,
        {{ x }}.sb / nullif({{ x }}.pa, 0) as sbr,
        ({{ x }}.doubles + 2 * {{ x }}.triples + 3 * {{ x }}.hr) / nullif({{ x }}.ab, 0) as iso,
        ({{ x }}.h - {{ x }}.hr)
            / nullif({{ x }}.ab - {{ x }}.so - {{ x }}.hr + {{ x }}.sf, 0) as babip
{% endmacro %}
