{#
  The keyword map in int__il_stints names a body group for nearly every placement whose text
  names an injury: fails if more than 8% of those are left as `other` (2026: about 3%, mostly
  illnesses).
#}

select count(*) filter (where body_group = 'other') * 1.0 / count(*) as other_share
from {{ ref('int__il_stints') }}
where injury is not null
having count(*) filter (where body_group = 'other') * 1.0 / count(*) > 0.08
