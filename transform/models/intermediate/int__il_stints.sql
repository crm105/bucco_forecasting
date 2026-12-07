{#
  One row per injured-list placement from 2009: when it ran and what the injury was.

  A stint runs from its placement (the retroactive date when there is one) to the player's next
  activation, or open (2100-01-01) if none; clip_start / clip_end hold it to that season's
  regular season (first to last scheduled game). Placements of a season that end at the same
  activation are one episode (season, `episode_end`): 2021 lists some placements twice and
  records moves to the 60-day list as new placements.

  The injury is the text after the placement sentence ("... injured list retroactive to May 27,
  2015. Torn medial meniscus in his right knee"), else that of a transfer within the episode;
  about 90% of placements have one (2020-22 fewer: COVID-list placements carry none).
  body_group is the first match of an ordered keyword map (head, hip flexor before the forearm
  flexor, elbow, shoulder, hand, other arm, core, leg soft tissue, leg joints, other: illness,
  none given, anything unmatched). severe: surgery, a tear, Tommy John or UCL reconstruction, or
  a fracture or stress reaction. traumatic_text: a contusion, bruise, laceration, concussion or
  a fracture that is not a stress fracture (a hit-by-pitch link from the pitches is added in
  bucco.models.ml.injury_history).
#}

with tx as (

    select * from {{ ref('stg_mlb__il_transactions') }}

),

bounds as (

    select season, min(game_date)::date as first_day, max(game_date)::date as last_day
    from {{ ref('stg_mlb__schedules') }}
    group by season

),

texted as (

    select
        *,
        nullif(trim(regexp_extract(
            description,
            '(?:injured|disabled) list(?: retroactive to [A-Za-z.]+ \d{1,2}, \d{4})?\.\s*(.+)$',
            1)), '') as injury
    from tx

),

placed as (

    select
        season,
        transaction_id,
        mlbam_id,
        effective_date                                                     as placed_on,
        coalesce(least(retro_date, effective_date), effective_date)         as start_day,
        list_days,
        injury
    from texted
    where event = 'placed'

),

stints as (

    select
        placed.*,
        coalesce((select min(a.effective_date) from tx as a
                  where a.mlbam_id = placed.mlbam_id and a.event = 'activated'
                    and a.effective_date > placed.start_day), date '2100-01-01') as end_day
    from placed

),

described as (

    select
        stints.* exclude (injury),
        coalesce(
            stints.injury,
            first(stints.injury) over episode,
            (select min(t.injury) from texted as t
             where t.mlbam_id = stints.mlbam_id and t.event = 'transferred'
               and t.effective_date >= stints.start_day and t.effective_date < stints.end_day)
        ) as injury
    from stints
    window episode as (partition by stints.mlbam_id, stints.season, stints.end_day
                       order by stints.injury
                       nulls last rows between unbounded preceding and unbounded following)

),

classified as (

    select
        *,
        lower(coalesce(injury, '')) as t
    from described

)

select
    c.season,
    c.transaction_id,
    c.mlbam_id,
    c.placed_on,
    c.start_day,
    c.end_day,
    c.end_day                                                              as episode_end,
    c.list_days,
    bounds.first_day,
    bounds.last_day,
    greatest(c.start_day, bounds.first_day)                                as clip_start,
    least(c.end_day - 1, bounds.last_day)                                  as clip_end,
    c.injury,
    case
        when regexp_matches(c.t, 'concussion|\bhead\b|\bface\b|facial|skull|orbital|\bjaw\b|\beye\b|nasal|\bnose\b')
            then 'head'
        when regexp_matches(c.t, 'hip flexor') then 'leg_soft'
        when regexp_matches(c.t, 'elbow|\bucl\b|ulnar|tommy john|flexor|forearm|pronator')
            then 'elbow'
        when regexp_matches(c.t, 'shoulder|\bshould\b|rotator|labrum|\bac joint|capsule|scapula')
            then 'shoulder'
        when regexp_matches(c.t, '\bhand\b|wrist|finger|thumb|hamate|blister|fingernail|knuckle'
                                || '|palm|\bdigit') then 'hand'
        when regexp_matches(c.t, 'bicep|tricep|\blat\b|latissimus|teres|\barm\b|\bulna\b|humerus|radius')
            then 'arm'
        when regexp_matches(c.t, 'oblique|intercostal|abdominal|\brib|\bback\b|lumbar|thoracic'
                                || '|\bneck\b|spine|spinal|\bdisc\b|pectoral|\bside\b|trapezius'
                                || '|hernia|\bcore\b|chest|sacroiliac|\bsi joint|cervical|rhomboid|\bpec\b|\bpars\b'
                                || '|discectomy|\bdisk\b')
            then 'core'
        when regexp_matches(c.t, 'hamstring|hanstring|groin|quad|adductor|abductor|calf|\bhip\b|achilles'
                                || '|glute|thigh') then 'leg_soft'
        when regexp_matches(c.t, 'knee|\bacl\b|\bmcl\b|menisc|patell|ankle|\bfoot\b|\bfeet\b'
                                || '|heel|plantar|\btoe|shin|tibia|fibula|\bleg\b|femur|femoral')
            then 'leg_joint'
        else 'other'
    end                                                                    as body_group,
    regexp_matches(c.t, 'surgery|\btorn\b|\btear\b|rupture|tommy john|reconstruct|fracture'
                        || '|stress reaction')                             as severe,
    regexp_matches(c.t, 'contusion|bruise|laceration|concussion')
        or (regexp_matches(c.t, 'fracture') and not regexp_matches(c.t, 'stress'))
                                                                           as traumatic_text
from classified as c
inner join bounds on bounds.season = c.season
