"""Checks for the Baseball-Reference WAR table extract (Defensive Runs Saved)."""

import pandas as pd
import pytest

from bucco.extract.bref import COLUMNS, FIRST_SEASON, parse_war, validate_war

HEADER = ("name_common,age,mlb_ID,player_ID,year_ID,team_ID,stint_ID,lg_ID,PA,G,Inn,runs_bat,"
          "runs_field,runs_infield,runs_outfield,runs_catcher,runs_good_plays,runs_position,"
          "pitcher\n")
CSV = HEADER + (
    "Old Timer,30,111111,oldti01,2002,PIT,1,NL,600,150,1300.0,5,4,4,0,0,0,2.1,N\n"
    "Ke'Bryan Hayes,27,663647,hayeske01,2024,PIT,1,NL,382,96,830.3,-3,5,4,0,0,1,1.8,N\n"
    "Traded Guy,29,222222,tradegu01,2024,PIT,1,NL,200,50,400.0,1,-2,-2,0,0,NULL,-3.0,N\n"
    "Traded Guy,29,222222,tradegu01,2024,NYM,2,NL,150,40,300.0,0,1,1,0,0,0,-2.0,N\n"
    "Paul Skenes,22,694973,skenepa01,2024,PIT,1,NL,0,23,133.0,0,1,0,0,0,0,0.0,Y\n")


def test_parse_keeps_drs_seasons_and_reads_null_as_missing():
    out = parse_war(CSV, "now")
    assert list(out.columns) == COLUMNS
    assert out["season"].min() >= FIRST_SEASON               # Total Zone years dropped
    hayes = out[out["bref_id"] == "hayeske01"].iloc[0]
    assert hayes["mlbam_id"] == 663647 and hayes["fielding_runs"] == 5.0
    assert hayes["innings"] == pytest.approx(830.3) and not hayes["is_pitcher"]
    traded = out[out["bref_id"] == "tradegu01"]
    assert list(traded["stint"]) == [1, 2]
    assert pd.isna(traded.iloc[0]["good_plays_runs"])        # NULL
    assert out[out["bref_id"] == "skenepa01"]["is_pitcher"].all()


def _season(season=2024, n=400, pa=200):
    return pd.DataFrame({"season": season, "mlbam_id": pd.array(range(n), dtype="Int64"),
                         "bref_id": [f"p{i}" for i in range(n)], "stint": 1, "pa": pa,
                         "fielding_runs": 0.0})


def test_validate_passes_a_full_season_and_flags_problems():
    validate_war(_season(), [2024])
    with pytest.raises(ValueError, match="only"):
        validate_war(_season(pa=10), [2024])                 # short on PA
    with pytest.raises(ValueError, match="only 0 PA"):
        validate_war(_season(), [2025])                      # season missing
    bad = _season()
    bad.loc[:10, "mlbam_id"] = pd.NA
    with pytest.raises(ValueError, match="no MLBAM id"):
        validate_war(bad, [2024])
    bad = _season()
    bad.loc[:10, "fielding_runs"] = None
    with pytest.raises(ValueError, match="no fielding runs"):
        validate_war(bad, [2024])
    with pytest.raises(ValueError, match="twice"):
        validate_war(pd.concat([_season(), _season().head(1)]), [2024])
