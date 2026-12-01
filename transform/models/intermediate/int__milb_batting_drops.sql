{#
  How much worse a minor-league line plays in the majors: for each season and minor-league
  level, `drop` in offense runs per PA from that level to MLB (negative), for translating a
  minor-league line into a major-league equivalent (int__ml_batter_seasons.off600_mle).

  Steps are fitted from players who batted at two adjacent levels in the same season (100+ PA at
  the lower one, 50+ at the higher): Single-A to High-A, High-A to Double-A, Double-A to
  Triple-A, Triple-A to MLB (park-neutral Off). Each step is the mean difference in runs per PA,
  weighted by the harmonic mean of the two PA; a level's drop is the sum of the steps above it.
  Minor-league runs are measured against their own league, MLB runs against MLB, as in
  bucco.models.milb. Each season's drops use only pairs from that season and earlier, so a
  history season never borrows from later ones; a step needs 100 pairs (else its levels' drops
  are null). The full drop (no scaling): the learned models see both the raw and translated
  lines and weigh them.
#}

{% set chain = ['A', 'A+', 'AA', 'AAA', 'MLB'] %}

with lines as (

    select season, mlbam_id, level, pa, off_runs as runs
    from {{ ref('minor_batting_seasons') }}
    where pa > 0
    union all
    select season, mlbam_id, 'MLB' as level, pa, off_runs_neutral as runs
    from {{ ref('player_batting_seasons') }}
    where not is_pitcher and pa > 0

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
        2.0 / (1.0 / lo.pa + 1.0 / hi.pa) as w,
        hi.runs / hi.pa - lo.runs / lo.pa as d
    from lines as lo
    join steps on steps.lo = lo.level
    join lines as hi
        on hi.season = lo.season and hi.mlbam_id = lo.mlbam_id and hi.level = steps.hi
    where lo.pa >= 100 and hi.pa >= 50

),

by_season as (

    select season, step, rank, sum(w) as sw, sum(w * d) as swd, count(*) as n
    from pairs
    group by season, step, rank

),

seasons as (

    select distinct season from lines

),

cumulative as (

    select s.season, b.step, b.rank,
        case when sum(b.n) >= 100 then sum(b.swd) / sum(b.sw) end as step_drop
    from seasons as s
    join by_season as b on b.season <= s.season
    group by s.season, b.step, b.rank

)

select
    l.season,
    l.lo as level,
    case when count(c.step_drop) = count(*) then sum(c.step_drop) end as drop,
    sum(c.step_drop) * 600 as drop600
from (select seasons.season, steps.lo, steps.rank from seasons cross join steps) as l
join cumulative as c on c.season = l.season and c.rank >= l.rank
group by l.season, l.lo
