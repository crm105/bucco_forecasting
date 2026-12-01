"""Checks for the starter/reliever splits extract."""

import pandas as pd
import pytest

from bucco.extract.mlb_role_splits import COLUMNS, parse_role_splits, validate_role_splits


def _split(pid, code, games, gs, outs, bf):
    return {"player": {"id": pid}, "split": {"code": code},
            "stat": {"gamesPlayed": games, "gamesStarted": gs, "outs": outs, "battersFaced": bf}}


def test_an_openers_starts_and_relief_come_apart():
    payload = {"stats": [{"splits": [_split(1, "sp", 5, 5, 15, 21), _split(1, "rp", 65, 0, 191, 260),
                                     _split(2, "xx", 1, 0, 3, 4)]}]}
    rows = pd.DataFrame(parse_role_splits(payload, 2026, "now"), columns=COLUMNS)
    assert rows[["role", "games", "gs", "outs"]].values.tolist() == [
        ["starter", 5, 5, 15], ["reliever", 65, 0, 191]]


def _season(starts_per_1000_bf=26.0, reliever_gs=0):
    bf = 100_000
    starts = int(starts_per_1000_bf * bf / 1000)
    return pd.DataFrame({"season": 2026, "mlbam_id": [1, 2], "role": ["starter", "reliever"],
                         "games": [starts, 9000], "gs": [starts, reliever_gs],
                         "outs": [60_000, 50_000], "bf": [60_000, 40_000], "fetched_at": "now"})


def test_a_season_with_two_starts_per_game_passes():
    validate_role_splits(_season(), 2026)


@pytest.mark.parametrize("bad", [{"starts_per_1000_bf": 13.0}, {"reliever_gs": 3}])
def test_missing_starts_or_starts_in_relief_fail(bad):
    with pytest.raises(ValueError):
        validate_role_splits(_season(**bad), 2026)
