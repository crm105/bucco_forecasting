{#
  Pitch-group arsenal inputs for the pitcher models (representation 1 of
  docs/R&D/pitcher_embedding.md), one row per target season and pitcher with an arsenal line
  (int__pitch_arsenal, from 2015) in one of the three seasons before.

  Each season line: for fastballs (fb), breaking balls (brk) and offspeed (off) the group's share
  of his pitches (*_use) and its usage-weighted speed, spin, arm-side and induced vertical break
  against that season's pitches of the group (gz_*); for breaking and offspeed also the speed,
  arm-side and vertical gaps from his primary fastball (d_*, in league standard deviations);
  arm angle against the season (from 2020) and the number of pitch types thrown 5%+.

  * ar1_* .. ar2_*: last season and the season before, with that season's PA against (ar{k}_pa).
  * aravg_*: the PA-weighted average over the three seasons (seasons missing it left out).
  * ard_*: last season minus the season before; null unless both exist.
  * ars300_*: the three seasons weighted 5/4/3 by PA and pulled toward that season's league
    average (PA-weighted) as if 300 more PA of it were added.
#}

{% set groups = ['fb', 'brk', 'off'] %}
{% set group_name = {'fb': 'fastball', 'brk': 'breaking', 'off': 'offspeed'} %}
{% set measures = [] %}
{% for g in groups %}
{% do measures.extend([g ~ '_use', g ~ '_speed', g ~ '_spin', g ~ '_hb', g ~ '_ivb']) %}
{% endfor %}
{% do measures.extend(['brk_dspeed', 'brk_dhb', 'brk_divb', 'off_dspeed', 'off_dhb', 'off_divb',
                       'arm_angle', 'n_types']) %}
{% set ws = [1.25, 1.0, 0.75] %}
{% set ballast = 300 %}

with lines as (

    select
        season,
        mlbam_id,
        max(pa) as pa,
        {% for g in groups %}
        {% set grp = "pitch_group = '" ~ group_name[g] ~ "'" %}
        coalesce(sum(case when {{ grp }} then usage end), 0) as {{ g }}_use,
        {% for m in ['speed', 'spin', 'hb', 'ivb'] %}
        sum(case when {{ grp }} then usage * gz_{{ m }} end)
            / nullif(sum(case when {{ grp }} and gz_{{ m }} is not null then usage end), 0)
            as {{ g }}_{{ m }},
        {% endfor %}
        {% if g != 'fb' %}
        {% for m in ['speed', 'hb', 'ivb'] %}
        sum(case when {{ grp }} then usage * d_{{ m }} end)
            / nullif(sum(case when {{ grp }} and d_{{ m }} is not null then usage end), 0)
            as {{ g }}_d{{ m }},
        {% endfor %}
        {% endif %}
        {% endfor %}
        max(z_arm_angle) as arm_angle,
        count(case when usage >= 0.05 then 1 end) as n_types
    from {{ ref('int__pitch_arsenal') }}
    group by season, mlbam_id

),

league as (

    select
        season,
        {% for c in measures %}
        sum({{ c }} * pa) / nullif(sum(case when {{ c }} is not null then pa end), 0)
            as lg_{{ c }}{{ "," if not loop.last }}
        {% endfor %}
    from lines
    group by season

),

spine as (

    select distinct season + lag.k as season, mlbam_id
    from lines
    cross join (values (1), (2), (3)) as lag(k)

)

select
    spine.season,
    spine.mlbam_id,
    {% for k in [1, 2] %}
    y{{ k }}.pa as ar{{ k }}_pa,
    {% for c in measures %}
    y{{ k }}.{{ c }} as ar{{ k }}_{{ c }},
    {% endfor %}
    {% endfor %}
    {% for c in measures %}
    ({% for k in [1, 2, 3] %}coalesce(y{{ k }}.{{ c }} * y{{ k }}.pa, 0){{ " + " if not loop.last }}{% endfor %})
        / nullif({% for k in [1, 2, 3] %}case when y{{ k }}.{{ c }} is not null then coalesce(y{{ k }}.pa, 0) else 0 end{{ " + " if not loop.last }}{% endfor %}, 0)
        as aravg_{{ c }},
    y1.{{ c }} - y2.{{ c }} as ard_{{ c }},
    case when {% for k in [1, 2, 3] %}y{{ k }}.{{ c }} is not null{{ " or " if not loop.last }}{% endfor %} then
        ({% for k in [1, 2, 3] %}coalesce({{ ws[k - 1] }} * (y{{ k }}.{{ c }} - l{{ k }}.lg_{{ c }}) * y{{ k }}.pa, 0){{ " + " if not loop.last }}{% endfor %})
        / ({% for k in [1, 2, 3] %}case when y{{ k }}.{{ c }} is not null then {{ ws[k - 1] }} * coalesce(y{{ k }}.pa, 0) else 0 end{{ " + " if not loop.last }}{% endfor %} + {{ ballast }})
        + coalesce(l1.lg_{{ c }}, l2.lg_{{ c }}, l3.lg_{{ c }}) end as ars{{ ballast }}_{{ c }}{{ "," if not loop.last }}
    {% endfor %}
from spine
{% for k in [1, 2, 3] %}
left join lines as y{{ k }}
    on y{{ k }}.mlbam_id = spine.mlbam_id
    and y{{ k }}.season = spine.season - {{ k }}
left join league as l{{ k }}
    on l{{ k }}.season = spine.season - {{ k }}
{% endfor %}
