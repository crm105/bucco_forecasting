# International signings (`international_signings.csv`)

Contracts of experienced foreign professionals when they joined an MLB organization: players
from NPB (Japan), KBO (Korea) and CPBL (Taiwan), including Americans returning from those
leagues, and adult Cuban signings outside the international bonus pool. Teenage amateur
signings are left out. One row per contract, covering MLB seasons from 2010. This file is the
market's view of players our minor-league and MLB history cannot see.

Append each offseason's new signings. Each row needs a `source_url`. Leave a field blank when
no source reports it, and record conflicting reports in `notes`. Never estimate a value.

| Column | Meaning |
| --- | --- |
| mlbam_id | MLB Advanced Media id (`staging.stg_mlb__people`; check birth date against namesakes) |
| player_name | as reported |
| from_league | NPB, KBO, CPBL, CUBA or OTHER |
| signing_type | posting, free_agent or international_pro (adult Cuban) |
| signed_date | YYYY-MM-DD, or YYYY-MM or YYYY if that is all that is known |
| first_contract_season | first MLB season the contract covers |
| first_mlb_season | first season from first_contract_season on with MLB playing time; blank if none yet |
| mlb_team | signing club, in the database's abbreviations (AZ, ATH, KC, SD, SF, TB, WSH, ...) |
| deal_level | major or minor |
| years | guaranteed years; for a minor-league deal with a bonus, 1 |
| guarantee_usd | total guaranteed dollars including the signing bonus, excluding any posting fee; for a minor-league deal, the bonus |
| aav_usd | guarantee_usd / years, rounded |
| posting_fee_usd | release fee paid to the foreign club, blank if none or unknown |
| opt_outs_or_options | opt-outs, options or incentives as reported |
| source_url, second_source_url | pages stating the terms |
| notes | conflicts between sources and which figure was used |

The first build, on 2026-12-06, came from MLB Trade Rumors, MLB.com, ESPN, AP, Spotrac, Baseball
America and Wikipedia's posting-system table. These rows were the least certain at that build:
- Carbonell (2014)
- Raisel Iglesias (2014: $27M or $30M)
- Heredia (2016)
- Yoon (2014)
- posting fees for Ha-Seong Kim, Imai, Murakami and Sasaki
- the 2027 rows, from very recent reporting

## Contract-value baseline (`qualifying_offer.csv`)

To compare contracts across years, divide AAV by the qualifying offer of the offseason the
contract was signed in (`season` = the first season the offer covers). The qualifying offer is
the average of the 125 highest MLB salaries, which makes it the price of a good free agent.
It began in the 2012-13 offseason. The 2010-2012 rows extend the 2013-2019 trend (5.2% a year)
and are marked `extrapolated`. Add each October's new value with its source.
