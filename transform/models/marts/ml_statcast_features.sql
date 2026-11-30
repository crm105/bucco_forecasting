{#
  Statcast inputs for the learned models: one row per player type (batter, or pitcher: what
  hitters did against him), target season and player with a Statcast leaderboard line
  (stg_savant__players, from 2015) in one of the three seasons before.

  * sc1_* .. sc3_*: each measure one to three seasons before, with that season's PA (sc{k}_sc_pa).
  * scavg_*: the PA-weighted average over the three seasons (seasons missing the measure left out).
  * scd_*: the change from two seasons before to last season (sc1 - sc2); null unless both exist.

  Batters add sprint speed and bat tracking (swing speed, fast-swing and squared-up rates, attack
  angle; from 2023, so from target season 2024); pitchers add fastball speed (the faster of
  four-seam and sinker), slider speed, four-seam and sinker spin and induced vertical break, and
  slider spin and horizontal break (absolute: its sign is the pitcher's hand). Target seasons
  before 2016 have no rows: the models see those inputs as missing.
#}

{% set common = ['xwoba', 'exit_velocity_avg', 'launch_angle_avg', 'barrel_batted_rate',
                 'hard_hit_percent', 'sweet_spot_percent', 'whiff_percent', 'oz_swing_percent',
                 'z_swing_percent', 'iz_contact_percent', 'k_percent', 'bb_percent'] %}
{% set batter = ['sprint_speed', 'avg_swing_speed', 'fast_swing_rate', 'squared_up_swing',
                 'attack_angle'] %}
{% set pitcher = ['fb_speed', 'sl_speed', 'ff_spin', 'ff_ivb', 'si_spin', 'si_ivb', 'sl_spin',
                  'sl_hbreak'] %}
{% set measures = common + batter + pitcher %}

with sc as (

    select
        player_type,
        season,
        mlbam_id,
        pa as sc_pa,
        {% for c in common %}
        {{ c }},
        {% endfor %}
        {% for c in batter %}
        case when player_type = 'batter' then {{ c }} end as {{ c }},
        {% endfor %}
        case when player_type = 'pitcher' then greatest(ff_speed, si_speed) end as fb_speed,
        case when player_type = 'pitcher' then sl_speed end as sl_speed,
        case when player_type = 'pitcher' then ff_avg_spin end as ff_spin,
        case when player_type = 'pitcher' then ff_avg_break_z_induced end as ff_ivb,
        case when player_type = 'pitcher' then si_avg_spin end as si_spin,
        case when player_type = 'pitcher' then si_avg_break_z_induced end as si_ivb,
        case when player_type = 'pitcher' then sl_avg_spin end as sl_spin,
        case when player_type = 'pitcher' then abs(sl_avg_break_x) end as sl_hbreak
    from {{ ref('stg_savant__players') }}

),

spine as (

    select distinct player_type, season + lag.k as season, mlbam_id
    from sc
    cross join (values (1), (2), (3)) as lag(k)

)

select
    spine.player_type,
    spine.season,
    spine.mlbam_id,
    {% for k in [1, 2, 3] %}
    {% for c in measures + ['sc_pa'] %}
    y{{ k }}.{{ c }} as sc{{ k }}_{{ c }},
    {% endfor %}
    {% endfor %}
    {% for c in measures %}
    ({% for k in [1, 2, 3] %}coalesce(y{{ k }}.{{ c }} * y{{ k }}.sc_pa, 0){{ " + " if not loop.last }}{% endfor %})
        / nullif({% for k in [1, 2, 3] %}case when y{{ k }}.{{ c }} is not null then coalesce(y{{ k }}.sc_pa, 0) else 0 end{{ " + " if not loop.last }}{% endfor %}, 0)
        as scavg_{{ c }},
    y1.{{ c }} - y2.{{ c }} as scd_{{ c }}{{ "," if not loop.last }}
    {% endfor %}
from spine
{% for k in [1, 2, 3] %}
left join sc as y{{ k }}
    on y{{ k }}.player_type = spine.player_type
    and y{{ k }}.mlbam_id = spine.mlbam_id
    and y{{ k }}.season = spine.season - {{ k }}
{% endfor %}
