{#
  The learned hitter models' history: one row per hitter per season, his MLB and minor-league
  batting (Triple-A to Single-A) combined as one line. Pitchers' MLB batting is left out.

  MLB counts are scaled to a 162-game season (2020's 60 games count like 162). Minor-league
  offense runs are measured against each minor league (minor_batting_seasons), MLB offense runs
  are park-neutral; the two are added as they are, and milb_share and milb_level say how much of
  the line came from the minors and at what level (1 Triple-A to 4 Single-A, PA-weighted). Both
  are null before the first minor-league season (2006), when minor-league lines are unknown.

  Rates (k, bbr, hrr, sbr: per PA; iso: per at-bat; babip) are differences from that season's
  MLB average (each player's rate weighted by his PA). Injured-list days, stints and 60-day
  stints are 0 for a season with none from 2009 and null before (unknown).

  off600_mle: the same line with each minor-league level translated to a major-league equivalent
  (its drop to MLB, int__milb_batting_drops, fitted on that season and earlier); equal to off600
  for a season with no minor-league PA, null where a level's drop is unknown.

  MLB only: mlb_pa (scaled like pa), pos600 (FanGraphs positional adjustment per 600 PA, by
  where he played) and bsr600 (stolen-base runs per 600 PA); null without an MLB line.
#}

{% set counts = ['pa', 'ab', 'h', 'doubles', 'triples', 'hr', 'bb', 'so', 'sb', 'sf'] %}
{% set first_milb = 2006 %}
{% set first_il = 2009 %}

with league as (

    select season, 162.0 / greatest(team_games, 1) as scale from {{ ref('league_seasons') }}

),

mlb as (

    select
        b.season,
        b.mlbam_id,
        b.games * league.scale as games,
        b.off_runs_neutral * league.scale as runs,
        b.positional_runs / nullif(b.pa, 0) * 600 as pos600,
        b.baserunning_runs / nullif(b.pa, 0) * 600 as bsr600,
        {% for c in counts %}
        b.{{ c }} * league.scale as {{ c }}{{ "," if not loop.last }}
        {% endfor %}
    from {{ ref('player_batting_seasons') }} as b
    join league using (season)
    where not b.is_pitcher

),

minor_levels as (

    select
        s.season,
        s.mlbam_id,
        {% for c in counts %}
        s.{{ c }},
        {% endfor %}
        m.off_runs as runs,
        m.off_runs + d.drop * s.pa as runs_mle,
        case s.level when 'AAA' then 1 when 'AA' then 2 when 'A+' then 3 when 'A' then 4 end
            * s.pa as lvl
    from {{ ref('stg_mlb__minor_batting') }} as s
    join {{ ref('minor_batting_seasons') }} as m using (season, mlbam_id, level)
    left join {{ ref('int__milb_batting_drops') }} as d using (season, level)

),

minor as (

    select
        season,
        mlbam_id,
        {% for c in counts %}
        sum({{ c }}) as {{ c }},
        {% endfor %}
        sum(runs) as runs,
        case when count(runs_mle) = count(*) then sum(runs_mle) end as runs_mle,
        sum(lvl) / nullif(sum(pa), 0) as milb_level
    from minor_levels
    group by season, mlbam_id

),

combined as (

    select
        coalesce(mlb.season, minor.season) as season,
        coalesce(mlb.mlbam_id, minor.mlbam_id) as mlbam_id,
        coalesce(mlb.games, 0) as games,
        {% for c in counts %}
        coalesce(mlb.{{ c }}, 0) + coalesce(minor.{{ c }}, 0) as {{ c }},
        {% endfor %}
        coalesce(mlb.runs, 0) + coalesce(minor.runs, 0) as runs,
        case when minor.pa > 0 and minor.runs_mle is null then null
             else coalesce(mlb.runs, 0) + coalesce(minor.runs_mle, 0) end as runs_mle,
        coalesce(minor.pa, 0) as milb_pa,
        coalesce(mlb.pa, 0) as mlb_pa,
        mlb.pos600,
        mlb.bsr600,
        minor.milb_level
    from mlb
    full outer join minor
        on minor.season = mlb.season and minor.mlbam_id = mlb.mlbam_id

),

mlb_rates as (

    select mlb.season, mlb.pa as w, {{ batting_rates('mlb') }} from mlb

),

league_rates as (

    select
        season
        {% for r in ['k', 'bbr', 'hrr', 'sbr', 'iso', 'babip'] %}
        , sum({{ r }} * w) filter (where {{ r }} is not null)
            / sum(w) filter (where {{ r }} is not null) as lg_{{ r }}
        {% endfor %}
    from mlb_rates
    group by season

),

rated as (

    select combined.*, {{ batting_rates('combined') }} from combined

),

il as (

    select season, mlbam_id, il_days, il_stints, on_60_day from {{ ref('player_il_seasons') }}

)

select
    rated.season,
    rated.mlbam_id,
    rated.pa,
    rated.games,
    rated.mlb_pa,
    rated.pos600,
    rated.bsr600,
    case when rated.season >= {{ first_milb }}
         then rated.milb_pa / nullif(rated.pa, 0) end as milb_share,
    case when rated.season >= {{ first_milb }} then rated.milb_level end as milb_level,
    rated.runs / nullif(rated.pa, 0) * 600 as off600,
    rated.runs_mle / nullif(rated.pa, 0) * 600 as off600_mle,
    {% for r in ['k', 'bbr', 'hrr', 'sbr', 'iso', 'babip'] %}
    rated.{{ r }} - league_rates.lg_{{ r }} as {{ r }},
    {% endfor %}
    {% for c in ['il_days', 'il_stints', 'on_60_day'] %}
    case when rated.season >= {{ first_il }} then coalesce(il.{{ c }}, 0) end as {{ c }}{{ "," if not loop.last }}
    {% endfor %}
from rated
left join league_rates using (season)
left join il using (season, mlbam_id)
