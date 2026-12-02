{#
  Pitch arsenals, one row per season, pitcher and pitch type he threw (stg_savant__arsenal,
  usage above zero and a speed), with:

  * pitch_group: fastball (four-seam, sinker, cutter), breaking (slider, sweeper, slurve,
    curveball, knuckleball) or offspeed (changeup, splitter);
  * hb: horizontal break toward his arm side (Savant's sign flipped for right-handers; null for
    a pitcher listed as throwing with both hands);
  * weight: PA against x usage, a stand-in for pitches thrown;
  * z_*: speed, spin, hb and ivb against that season's league (mean and standard deviation over
    all pitches, weighted), so league drift, the 2020 tracking change and the 2021 spin drop
    come out while the gaps between pitch types stay;
  * gz_*: the same against that season's pitches of the same group;
  * d_*: z_speed, z_hb and z_ivb minus his primary fastball's (the four-seam or sinker he throws
    more, else his cutter); zero for that fastball, null without one;
  * z_arm_angle: arm angle against that season's pitchers (from 2020).
#}

{% set types = {'ff': 'fastball', 'si': 'fastball', 'fc': 'fastball', 'sl': 'breaking',
                'st': 'breaking', 'sv': 'breaking', 'cu': 'breaking', 'kn': 'breaking',
                'ch': 'offspeed', 'fs': 'offspeed'} %}
{% set measures = ['speed', 'spin', 'hb', 'ivb'] %}

with hands as (

    select mlbam_id, throws from {{ ref('stg_mlb__people') }}

),

pitches as (

    {% for t, g in types.items() %}
    select
        a.season,
        a.mlbam_id,
        a.pa,
        a.arm_angle,
        '{{ t }}' as pitch_type,
        '{{ g }}' as pitch_group,
        a.{{ t }}_usage / 100.0 as usage,
        a.pa * a.{{ t }}_usage / 100.0 as weight,
        a.{{ t }}_speed as speed,
        a.{{ t }}_spin as spin,
        case h.throws when 'R' then -a.{{ t }}_hbreak when 'L' then a.{{ t }}_hbreak end as hb,
        a.{{ t }}_ivb as ivb
    from {{ ref('stg_savant__arsenal') }} as a
    left join hands as h using (mlbam_id)
    where a.{{ t }}_usage > 0 and a.{{ t }}_speed is not null
    {{ "union all" if not loop.last }}
    {% endfor %}

),

moments as (

    select
        *,
        {% for m in measures %}
        sum(weight * {{ m }}) over (partition by season)
            / sum(case when {{ m }} is not null then weight end) over (partition by season)
            as mu_{{ m }},
        sum(weight * {{ m }}) over (partition by season, pitch_group)
            / sum(case when {{ m }} is not null then weight end)
                over (partition by season, pitch_group) as gmu_{{ m }}{{ "," if not loop.last }}
        {% endfor %}
    from pitches

),

spread as (

    select
        *,
        {% for m in measures %}
        sqrt(sum(weight * power({{ m }} - mu_{{ m }}, 2)) over (partition by season)
             / sum(case when {{ m }} is not null then weight end) over (partition by season))
            as sd_{{ m }},
        sqrt(sum(weight * power({{ m }} - gmu_{{ m }}, 2)) over (partition by season, pitch_group)
             / sum(case when {{ m }} is not null then weight end)
                 over (partition by season, pitch_group)) as gsd_{{ m }}{{ "," if not loop.last }}
        {% endfor %}
    from moments

),

scored as (

    select
        season, mlbam_id, pa, arm_angle, pitch_type, pitch_group, usage, weight,
        speed, spin, hb, ivb,
        {% for m in measures %}
        ({{ m }} - mu_{{ m }}) / nullif(sd_{{ m }}, 0) as z_{{ m }},
        ({{ m }} - gmu_{{ m }}) / nullif(gsd_{{ m }}, 0) as gz_{{ m }},
        {% endfor %}
        row_number() over (
            partition by season, mlbam_id
            order by case when pitch_type in ('ff', 'si') then 0 when pitch_type = 'fc' then 1
                          else 2 end, usage desc, pitch_type
        ) = 1 and pitch_group = 'fastball' as is_primary_fb
    from spread

),

primary_fb as (

    select season, mlbam_id, z_speed as fb_z_speed, z_hb as fb_z_hb, z_ivb as fb_z_ivb
    from scored
    where is_primary_fb

),

arm as (

    select
        season,
        mlbam_id,
        (arm_angle - avg(arm_angle) over (partition by season))
            / nullif(stddev_pop(arm_angle) over (partition by season), 0) as z_arm_angle
    from {{ ref('stg_savant__arsenal') }}
    where arm_angle is not null and pa >= 50

)

select
    s.*,
    s.z_speed - f.fb_z_speed as d_speed,
    s.z_hb - f.fb_z_hb as d_hb,
    s.z_ivb - f.fb_z_ivb as d_ivb,
    arm.z_arm_angle
from scored as s
left join primary_fb as f using (season, mlbam_id)
left join arm using (season, mlbam_id)
