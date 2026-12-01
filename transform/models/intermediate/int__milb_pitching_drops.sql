{#
  How much worse a minor-league pitching line plays in the majors, by FIP run part: for each
  season and minor-league level, drop_k, drop_bb, drop_hr and drop_other in runs per batter
  faced from that level to MLB (negative: worse), for translating a minor-league line into a
  major-league equivalent (int__ml_pitcher_seasons.k700_mle and the others).

  As int__milb_batting_drops: steps are fitted from pitchers at two adjacent levels in the same
  season (100+ batters faced at the lower one, 50+ at the higher): Single-A to High-A, High-A to
  Double-A, Double-A to Triple-A, Triple-A to MLB (park-neutral parts). Each step is the mean
  difference in runs per batter faced, weighted by the harmonic mean of the two batters faced; a
  level's drop is the sum of the steps above it. Minor-league parts are measured against their
  own league (minor_pitching_seasons), MLB parts against MLB. Each season's drops use only pairs
  from that season and earlier; a step needs 100 pairs (else its levels' drops are null).
#}

{% set chain = ['A', 'A+', 'AA', 'AAA', 'MLB'] %}
{% set parts = ['k', 'bb', 'hr', 'other'] %}

with lines as (

    select season, mlbam_id, level, sum(bf) as bf,
        {% for p in parts %}
        sum({{ p }}_runs) as {{ p }}{{ "," if not loop.last }}
        {% endfor %}
    from {{ ref('minor_pitching_seasons') }}
    where bf > 0
    group by season, mlbam_id, level
    union all
    select season, mlbam_id, 'MLB' as level, bf,
        {% for p in parts %}
        {{ p }}_runs_neutral as {{ p }}{{ "," if not loop.last }}
        {% endfor %}
    from {{ ref('player_pitching_seasons') }}
    where bf > 0

),

steps as (

    select * from (values
        {% for lo in chain[:-1] %}
        ('{{ lo }}', '{{ chain[loop.index] }}', {{ loop.index }}){{ "," if not loop.last }}
        {% endfor %}
    ) as t(lo, hi, rank)

),

pairs as (

    select
        lo.season,
        steps.lo as step,
        steps.rank,
        2.0 / (1.0 / lo.bf + 1.0 / hi.bf) as w,
        {% for p in parts %}
        hi.{{ p }} / hi.bf - lo.{{ p }} / lo.bf as d_{{ p }}{{ "," if not loop.last }}
        {% endfor %}
    from lines as lo
    join steps on steps.lo = lo.level
    join lines as hi
        on hi.season = lo.season and hi.mlbam_id = lo.mlbam_id and hi.level = steps.hi
    where lo.bf >= 100 and hi.bf >= 50

),

by_season as (

    select season, step, rank, sum(w) as sw, count(*) as n,
        {% for p in parts %}
        sum(w * d_{{ p }}) as swd_{{ p }}{{ "," if not loop.last }}
        {% endfor %}
    from pairs
    group by season, step, rank

),

seasons as (

    select distinct season from lines

),

cumulative as (

    select s.season, b.step, b.rank,
        {% for p in parts %}
        case when sum(b.n) >= 100 then sum(b.swd_{{ p }}) / sum(b.sw) end
            as step_{{ p }}{{ "," if not loop.last }}
        {% endfor %}
    from seasons as s
    join by_season as b on b.season <= s.season
    group by s.season, b.step, b.rank

)

select
    l.season,
    l.lo as level,
    {% for p in parts %}
    case when count(c.step_{{ p }}) = count(*) then sum(c.step_{{ p }}) end as drop_{{ p }},
    {% endfor %}
    case when count(c.step_k) = count(*) then
        ({% for p in parts %}sum(c.step_{{ p }}){{ " + " if not loop.last }}{% endfor %}) * 700
    end as drop700
from (select seasons.season, steps.lo, steps.rank from seasons cross join steps) as l
join cumulative as c on c.season = l.season and c.rank >= l.rank
group by l.season, l.lo
