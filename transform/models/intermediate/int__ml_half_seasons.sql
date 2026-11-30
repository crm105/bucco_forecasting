{#
  Second-half (after the All-Star break) inputs for the learned models: one row per season,
  player and group (batting, pitching) with an MLB second-half line. MLB only (minor-league
  halves are not extracted); none for 2020, which had no break.

  Batting: h2_pa, h2_share (second-half share of his PA), h2_off600 (wOBA batting runs per 600 PA
  above that half's league, as played: no park adjustment), rate differences from that half's
  league (k, bbr, hrr, sbr, iso, babip; PA-weighted), and h2_d_off600, the change in offense from
  the first half to the second (null without 50 PA in each).
  Pitching: h2_bf, h2_share, h2_gs_share, per batter faced strikeout, walk (unintentional walks
  plus hit batsmen) and home-run rate differences from that half's league, ground-out share
  difference, and h2_d_k, the change in strikeout rate from the first half (null without 50
  batters faced in each).
#}

{% set min_half = 50 %}

with h as (

    select * from {{ ref('stg_mlb__half_splits') }}

),

league as (

    select * from {{ ref('league_seasons') }}

),

bat as (

    select
        h.season,
        h.mlbam_id,
        h.half,
        h.pa,
        (league.w_ubb * (h.bb - h.ibb) + league.w_hbp * h.hbp
            + league.w_single * (h.h - h.doubles - h.triples - h.hr) + league.w_double * h.doubles
            + league.w_triple * h.triples + league.w_hr * h.hr)
            / nullif(h.ab + h.bb - h.ibb + h.sf + h.hbp, 0) as woba,
        league.woba as lg_woba,
        league.woba_scale,
        {{ batting_rates('h') }}
    from h
    join league using (season)
    where h.player_group = 'batting'

),

bat_league as (

    select
        season,
        half,
        sum(woba * pa) filter (where woba is not null)
            / sum(pa) filter (where woba is not null) as lg_woba_half
        {% for r in ['k', 'bbr', 'hrr', 'sbr', 'iso', 'babip'] %}
        , sum({{ r }} * pa) filter (where {{ r }} is not null)
            / sum(pa) filter (where {{ r }} is not null) as lg_{{ r }}
        {% endfor %}
    from bat
    group by season, half

),

bat_rel as (

    select
        bat.season,
        bat.mlbam_id,
        bat.half,
        bat.pa,
        (bat.woba - bat_league.lg_woba_half) / bat.woba_scale * 600 as off600
        {% for r in ['k', 'bbr', 'hrr', 'sbr', 'iso', 'babip'] %}
        , bat.{{ r }} - bat_league.lg_{{ r }} as {{ r }}
        {% endfor %}
    from bat
    join bat_league using (season, half)

),

pit as (

    select
        season,
        mlbam_id,
        half,
        bf,
        gs / nullif(games, 0) as gs_share,
        so / nullif(bf, 0) as k,
        (bb - ibb + hbp) / nullif(bf, 0) as bb,
        hr / nullif(bf, 0) as hr,
        ground_outs / nullif(ground_outs + air_outs, 0) as go
    from h
    where player_group = 'pitching'

),

pit_league as (

    select
        season,
        half
        {% for r in ['k', 'bb', 'hr', 'go'] %}
        , sum({{ r }} * bf) filter (where {{ r }} is not null)
            / sum(bf) filter (where {{ r }} is not null) as lg_{{ r }}
        {% endfor %}
    from pit
    group by season, half

),

pit_rel as (

    select
        pit.season,
        pit.mlbam_id,
        pit.half,
        pit.bf,
        pit.gs_share
        {% for r in ['k', 'bb', 'hr', 'go'] %}
        , pit.{{ r }} - pit_league.lg_{{ r }} as {{ r }}
        {% endfor %}
    from pit
    join pit_league using (season, half)

)

select
    s.season,
    s.mlbam_id,
    'batting' as player_group,
    s.pa as h2_pa,
    s.pa / nullif(s.pa + coalesce(f.pa, 0), 0) as h2_share,
    s.off600 as h2_off600,
    {% for r in ['k', 'bbr', 'hrr', 'sbr', 'iso', 'babip'] %}
    s.{{ r }} as h2_{{ r }},
    {% endfor %}
    case when s.pa >= {{ min_half }} and f.pa >= {{ min_half }}
         then s.off600 - f.off600 end as h2_d_off600,
    null::double as h2_gs_share,
    null::double as h2_bb,
    null::double as h2_hr,
    null::double as h2_go,
    null::double as h2_d_k
from bat_rel as s
left join bat_rel as f
    on f.season = s.season and f.mlbam_id = s.mlbam_id and f.half = 'first'
where s.half = 'second'

union all

select
    s.season,
    s.mlbam_id,
    'pitching' as player_group,
    s.bf as h2_pa,
    s.bf / nullif(s.bf + coalesce(f.bf, 0), 0) as h2_share,
    null as h2_off600,
    s.k as h2_k,
    null as h2_bbr,
    null as h2_hrr,
    null as h2_sbr,
    null as h2_iso,
    null as h2_babip,
    null as h2_d_off600,
    s.gs_share as h2_gs_share,
    s.bb as h2_bb,
    s.hr as h2_hr,
    s.go as h2_go,
    case when s.bf >= {{ min_half }} and f.bf >= {{ min_half }}
         then s.k - f.k end as h2_d_k
from pit_rel as s
left join pit_rel as f
    on f.season = s.season and f.mlbam_id = s.mlbam_id and f.half = 'first'
where s.half = 'second'
