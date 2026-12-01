{#
  Inputs and targets for the learned hitter models: one row per hitter per target season, for
  everyone who batted (MLB or minor leagues) in one of the four seasons before it or is on an
  Opening Day 40-man roster that season as a position player. No projection goes in: only
  history (int__ml_batter_seasons), age and Opening Day status.

  * y1_* .. y4_*: his line one to four seasons before (int__ml_batter_seasons). PA, games and
    MLB PA are 0 for a season with no line; every other column is then null.
  * tot{n}_pa, tot{n}_games, tot{n}_il_days: totals over the last n seasons (n = 2, 3, 4).
  * avg{n}_*: off600 and the rate differences over the last n seasons, each season weighted by
    its PA (seasons with no rate left out). Plain averages: no fixed season weights, no
    regression toward the mean, no aging. Those are for the models to learn.
  * y1h2_*: last season's MLB line after the All-Star break (int__ml_half_seasons): y1h2_vol
    (PA; 0 if none) and y1h2_share (its share of his season), rates against that half's
    league, and the change from the first half. Null for 2020, which had no break.
  * on_od_40, od_team_id: on an Opening Day 40-man roster this season (not as a pitcher), and
    which team's (from 2009).
  * target_pa, target_off_runs: MLB PA and park-neutral offense runs in the target season (0 PA
    for a completed season with none; null for the upcoming season).

  Nothing from the target season is an input (assert_ml_features_use_prior_seasons_only).
#}

{% set lags = ['pa', 'games', 'mlb_pa', 'pos600', 'bsr600', 'milb_share', 'milb_level', 'off600_mle',
               'off600', 'k', 'bbr', 'hrr', 'sbr', 'iso', 'babip', 'il_days', 'il_stints',
               'on_60_day'] %}
{% set volumes = ['pa', 'games', 'mlb_pa'] %}
{% set rates = ['off600', 'off600_mle', 'k', 'bbr', 'hrr', 'sbr', 'iso', 'babip'] %}

with hist as (

    select * from {{ ref('int__ml_batter_seasons') }}

),

last_completed as (

    select max(season) as season from {{ ref('league_seasons') }}

),

od as (

    select season, mlbam_id, min(team_id) as team_id
    from {{ ref('player_preseason_status') }}
    where position != 'P'
    group by season, mlbam_id

),

spine as (

    select distinct hist.season + lag.k as season, hist.mlbam_id
    from hist
    cross join (values (1), (2), (3), (4)) as lag(k)
    where hist.pa > 0
      and hist.season + lag.k <= (select season + 1 from last_completed)
    union
    select season, mlbam_id from od
    where season <= (select season + 1 from last_completed)

),

actual as (

    select season, mlbam_id, pa, off_runs_neutral
    from {{ ref('player_batting_seasons') }}
    where not is_pitcher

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
        h2.h2_off600 as y1h2_off600,
        h2.h2_k as y1h2_k,
        h2.h2_bbr as y1h2_bbr,
        h2.h2_hrr as y1h2_hrr,
        h2.h2_sbr as y1h2_sbr,
        h2.h2_iso as y1h2_iso,
        h2.h2_babip as y1h2_babip,
        h2.h2_d_off600 as y1h2_d_off600,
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
        and h2.player_group = 'batting'

)

select
    lagged.season,
    lagged.mlbam_id,
    people.player_name,
    lagged.season > (select season from last_completed) as is_upcoming_season,
    lagged.season - year(people.birth_date)
        - case when month(people.birth_date) > 6 then 1 else 0 end as age,
    people.bats,
    lagged.* exclude (season, mlbam_id),
    {% for n in [2, 3, 4] %}
    {% for c in ['pa', 'games'] %}
    {% for k in range(1, n + 1) %}y{{ k }}_{{ c }}{{ " + " if not loop.last }}{% endfor %}
        as tot{{ n }}_{{ c }},
    {% endfor %}
    {% for k in range(1, n + 1) %}coalesce(y{{ k }}_il_days, 0){{ " + " if not loop.last }}{% endfor %}
        + case when {% for k in range(1, n + 1) %}y{{ k }}_il_days is null{{ " and " if not loop.last }}{% endfor %}
          then null else 0 end as tot{{ n }}_il_days,
    {% for r in rates %}
    ({% for k in range(1, n + 1) %}coalesce(y{{ k }}_{{ r }} * y{{ k }}_pa, 0){{ " + " if not loop.last }}{% endfor %})
        / nullif({% for k in range(1, n + 1) %}case when y{{ k }}_{{ r }} is not null then y{{ k }}_pa else 0 end{{ " + " if not loop.last }}{% endfor %}, 0)
        as avg{{ n }}_{{ r }},
    {% endfor %}
    {% endfor %}
    case when lagged.season <= (select season from last_completed)
         then coalesce(actual.pa, 0) end as target_pa,
    actual.off_runs_neutral as target_off_runs
from lagged
left join people on people.mlbam_id = lagged.mlbam_id
left join actual on actual.season = lagged.season and actual.mlbam_id = lagged.mlbam_id
where lagged.season > {{ var('history_start_season') }}
