{#
  Inputs and targets for the learned pitcher models: one row per pitcher per target season, for
  everyone who pitched (MLB or minor leagues) in one of the four seasons before it or is on an
  Opening Day 40-man roster that season as a pitcher (or two-way player). Only history
  (int__ml_pitcher_seasons), age and Opening Day status; no projection.

  * y1_* .. y4_*: his line one to four seasons before. Batters faced, innings, starts, games
    and their MLB parts are 0 for a season with no line; every other column is then null.
  * tot{n}_bf, tot{n}_ip, tot{n}_gs, tot{n}_games, tot{n}_il_days: totals over the last n
    seasons (n = 2, 3, 4).
  * avg{n}_*: the four run parts per 700 batters faced and the ground-out share, each season
    weighted by batters faced; avg{n}_gs_share = starts / games. Plain averages, no regression.
  * start_share_w3: start equivalents (an opener's short start counts by its innings,
    int__ml_pitcher_seasons) over games, the three seasons weighted 5/4/3 by games, last first:
    how much of a pitcher's work is starting, used for his role (not a model input).
  * y1h2_*: last season's MLB line after the All-Star break (int__ml_half_seasons): y1h2_vol
    (batters faced; 0 if none) and y1h2_share (its share of his season), rates against that half's
    league, and the change from the first half. Null for 2020, which had no break.
  * on_od_40, od_team_id: on an Opening Day 40-man roster as a pitcher this season (from 2009).
  * target_ip, target_runs: MLB innings and park-neutral FIP-based runs above average in the
    target season (0 innings for a completed season with none; null for the upcoming season).
#}

{% set lags = ['bf', 'ip', 'gs', 'games', 'mlb_ip', 'mlb_gs', 'start_eq', 'gs_share', 'milb_share',
               'milb_level', 'k700', 'bb700', 'hr700', 'other700', 'k700_mle', 'bb700_mle',
               'hr700_mle', 'other700_mle', 'go', 'il_days', 'il_stints', 'on_60_day'] %}
{% set volumes = ['bf', 'ip', 'gs', 'games', 'mlb_ip', 'mlb_gs', 'start_eq'] %}
{% set rates = ['k700', 'bb700', 'hr700', 'other700', 'k700_mle', 'bb700_mle', 'hr700_mle',
                'other700_mle', 'go'] %}

with hist as (

    select * from {{ ref('int__ml_pitcher_seasons') }}

),

last_completed as (

    select max(season) as season from {{ ref('league_seasons') }}

),

od as (

    select season, mlbam_id, min(team_id) as team_id
    from {{ ref('player_preseason_status') }}
    where position in ('P', 'TWP')
    group by season, mlbam_id

),

spine as (

    select distinct hist.season + lag.k as season, hist.mlbam_id
    from hist
    cross join (values (1), (2), (3), (4)) as lag(k)
    where hist.bf > 0
      and hist.season + lag.k <= (select season + 1 from last_completed)
    union
    select season, mlbam_id from od
    where season <= (select season + 1 from last_completed)

),

actual as (

    select season, mlbam_id, outs / 3.0 as ip, pitching_runs_neutral
    from {{ ref('player_pitching_seasons') }}

),

people as (

    select * from {{ ref('stg_mlb__people') }}

),

lagged as (

    select
        spine.season,
        spine.mlbam_id,
        {% for k in [1, 2, 3, 4] %}
        {% for c in lags %}
        {% if c in volumes %}coalesce(y{{ k }}.{{ c }}, 0){% else %}y{{ k }}.{{ c }}{% endif %}
            as y{{ k }}_{{ c }},
        {% endfor %}
        {% endfor %}
        case when spine.season - 1 <> 2020 then coalesce(h2.h2_pa, 0) end as y1h2_vol,
        case when spine.season - 1 <> 2020 then coalesce(h2.h2_share, 0) end as y1h2_share,
        h2.h2_gs_share as y1h2_gs_share,
        h2.h2_k as y1h2_k,
        h2.h2_bb as y1h2_bb,
        h2.h2_hr as y1h2_hr,
        h2.h2_go as y1h2_go,
        h2.h2_d_k as y1h2_d_k,
        od.mlbam_id is not null as on_od_40,
        od.team_id as od_team_id
    from spine
    {% for k in [1, 2, 3, 4] %}
    left join hist as y{{ k }}
        on y{{ k }}.mlbam_id = spine.mlbam_id and y{{ k }}.season = spine.season - {{ k }}
    {% endfor %}
    left join od
        on od.season = spine.season and od.mlbam_id = spine.mlbam_id
    left join {{ ref('int__ml_half_seasons') }} as h2
        on h2.season = spine.season - 1 and h2.mlbam_id = spine.mlbam_id
        and h2.player_group = 'pitching'

)

select
    lagged.season,
    lagged.mlbam_id,
    people.player_name,
    lagged.season > (select season from last_completed) as is_upcoming_season,
    lagged.season - year(people.birth_date)
        - case when month(people.birth_date) > 6 then 1 else 0 end as age,
    people.throws,
    lagged.* exclude (season, mlbam_id),
    {% for n in [2, 3, 4] %}
    {% for c in volumes %}
    {% for k in range(1, n + 1) %}y{{ k }}_{{ c }}{{ " + " if not loop.last }}{% endfor %}
        as tot{{ n }}_{{ c }},
    {% endfor %}
    {% for k in range(1, n + 1) %}coalesce(y{{ k }}_il_days, 0){{ " + " if not loop.last }}{% endfor %}
        + case when {% for k in range(1, n + 1) %}y{{ k }}_il_days is null{{ " and " if not loop.last }}{% endfor %}
          then null else 0 end as tot{{ n }}_il_days,
    ({% for k in range(1, n + 1) %}y{{ k }}_gs{{ " + " if not loop.last }}{% endfor %})
        / nullif({% for k in range(1, n + 1) %}y{{ k }}_games{{ " + " if not loop.last }}{% endfor %}, 0)
        as avg{{ n }}_gs_share,
    {% for r in rates %}
    ({% for k in range(1, n + 1) %}coalesce(y{{ k }}_{{ r }} * y{{ k }}_bf, 0){{ " + " if not loop.last }}{% endfor %})
        / nullif({% for k in range(1, n + 1) %}case when y{{ k }}_{{ r }} is not null then y{{ k }}_bf else 0 end{{ " + " if not loop.last }}{% endfor %}, 0)
        as avg{{ n }}_{{ r }},
    {% endfor %}
    {% endfor %}
    (5 * y1_start_eq + 4 * y2_start_eq + 3 * y3_start_eq)
        / nullif(5 * y1_games + 4 * y2_games + 3 * y3_games, 0) as start_share_w3,
    case when lagged.season <= (select season from last_completed)
         then coalesce(actual.ip, 0) end as target_ip,
    actual.pitching_runs_neutral as target_runs
from lagged
left join people on people.mlbam_id = lagged.mlbam_id
left join actual on actual.season = lagged.season and actual.mlbam_id = lagged.mlbam_id
where lagged.season > {{ var('history_start_season') }}
