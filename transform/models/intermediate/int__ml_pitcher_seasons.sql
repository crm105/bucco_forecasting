{#
  The learned pitcher models' history: one row per pitcher per season, his MLB and minor-league
  pitching (Triple-A to Single-A) combined as one line.

  MLB counts and run parts are scaled to a 162-game season. The four FIP run parts (strikeout,
  walk, home-run and other runs, each against its league; MLB ones park-neutral) are per 700
  batters faced (k700, bb700, hr700, other700). milb_share and milb_level (1 Triple-A to 4
  Single-A, weighted by batters faced) are null before 2006. go: MLB ground-out share of ground
  and air outs, against that season's MLB average (weighted by batters faced). Injured-list
  columns: 0 for a season with none from 2009, null before.

  start_eq: starts counted by their length, so an opener's one-inning start is not a start. An
  MLB season's starts are capped at its innings as a starter (stg_mlb__role_splits) over
  start_ip (3: openers average about an inning, so each counts a third; starts that average 3
  innings or more, bulk and injury-shortened ones included, count in full); minor-league starts
  count in full (no starter/reliever split there). Scaled like
  the other MLB counts. start_eq_share: start_eq over games.

  k700_mle, bb700_mle, hr700_mle, other700_mle: the run parts with each minor-league level
  translated to a major-league equivalent (its drop to MLB, int__milb_pitching_drops, fitted on
  that season and earlier); equal to the plain parts for a season with no minor-league batters
  faced, null where a level's drop is unknown.
#}

{% set start_ip = 3.0 %}

{% set parts = ['k_runs', 'bb_runs', 'hr_runs', 'other_runs'] %}
{% set summed = ['bf', 'outs', 'gs', 'games'] + parts %}

with league as (

    select season, 162.0 / greatest(team_games, 1) as scale from {{ ref('league_seasons') }}

),

mlb as (

    select
        p.season,
        p.mlbam_id,
        {% for c in ['bf', 'outs', 'gs', 'games'] %}
        p.{{ c }} * league.scale as {{ c }},
        {% endfor %}
        {% for c in parts %}
        p.{{ c }}_neutral * league.scale as {{ c }},
        {% endfor %}
        p.ground_outs,
        p.air_outs,
        case when sp.outs is null then p.gs
             else least(p.gs, sp.outs / 3.0 / {{ start_ip }}) end * league.scale as start_eq
    from {{ ref('player_pitching_seasons') }} as p
    join league using (season)
    left join {{ ref('stg_mlb__role_splits') }} as sp
        on sp.season = p.season and sp.mlbam_id = p.mlbam_id and sp.role = 'starter'

),

minor as (

    select
        m.season,
        m.mlbam_id,
        {% for c in summed %}
        sum(m.{{ c }}) as {{ c }},
        {% endfor %}
        {% for c in parts %}
        case when count(d.drop_k) = count(*)
             then sum(m.{{ c }} + d.drop_{{ c | replace('_runs', '') }} * m.bf) end
            as {{ c }}_mle,
        {% endfor %}
        sum(case m.level when 'AAA' then 1 when 'AA' then 2 when 'A+' then 3 when 'A' then 4 end
            * m.bf) / nullif(sum(m.bf), 0) as milb_level
    from {{ ref('minor_pitching_seasons') }} as m
    left join {{ ref('int__milb_pitching_drops') }} as d using (season, level)
    group by m.season, m.mlbam_id

),

combined as (

    select
        coalesce(mlb.season, minor.season) as season,
        coalesce(mlb.mlbam_id, minor.mlbam_id) as mlbam_id,
        {% for c in summed %}
        coalesce(mlb.{{ c }}, 0) + coalesce(minor.{{ c }}, 0) as {{ c }},
        {% endfor %}
        {% for c in parts %}
        case when minor.bf > 0 and minor.{{ c }}_mle is null then null
             else coalesce(mlb.{{ c }}, 0) + coalesce(minor.{{ c }}_mle, 0) end as {{ c }}_mle,
        {% endfor %}
        coalesce(minor.bf, 0) as milb_bf,
        coalesce(mlb.outs, 0) / 3.0 as mlb_ip,
        coalesce(mlb.gs, 0) as mlb_gs,
        coalesce(mlb.start_eq, 0) + coalesce(minor.gs, 0) as start_eq,
        minor.milb_level,
        mlb.ground_outs / nullif(mlb.ground_outs + mlb.air_outs, 0) as go_raw
    from mlb
    full outer join minor
        on minor.season = mlb.season and minor.mlbam_id = mlb.mlbam_id

),

league_go as (

    select
        season,
        sum(go * bf) / nullif(sum(bf), 0) as lg_go
    from (
        select season, bf, ground_outs / nullif(ground_outs + air_outs, 0) as go from mlb
    )
    where go is not null
    group by season

),

il as (

    select season, mlbam_id, il_days, il_stints, on_60_day from {{ ref('player_il_seasons') }}

)

select
    c.season,
    c.mlbam_id,
    c.bf,
    c.outs / 3.0 as ip,
    c.gs,
    c.games,
    c.mlb_ip,
    c.mlb_gs,
    c.gs / nullif(c.games, 0) as gs_share,
    c.start_eq,
    c.start_eq / nullif(c.games, 0) as start_eq_share,
    case when c.season >= 2006 then c.milb_bf / nullif(c.bf, 0) end as milb_share,
    case when c.season >= 2006 then c.milb_level end as milb_level,
    {% for c in parts %}
    c.{{ c }} / nullif(c.bf, 0) * 700 as {{ c | replace('_runs', '700') }},
    c.{{ c }}_mle / nullif(c.bf, 0) * 700 as {{ c | replace('_runs', '700') }}_mle,
    {% endfor %}
    c.go_raw - league_go.lg_go as go,
    {% for col in ['il_days', 'il_stints', 'on_60_day'] %}
    case when c.season >= 2009 then coalesce(il.{{ col }}, 0) end as {{ col }}{{ "," if not loop.last }}
    {% endfor %}
from combined as c
left join league_go using (season)
left join il using (season, mlbam_id)
