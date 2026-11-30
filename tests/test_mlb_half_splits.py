import pandas as pd
import pytest

from bucco.extract.mlb_half_splits import parse_half_splits, validate_half_splits


def _payload(rows):
    return {"stats": [{"splits": [{"split": {"code": code}, "player": {"id": pid},
                                   "team": {"id": 134}, "stat": stat}
                                  for code, pid, stat in rows]}]}


def test_halves_are_named_and_each_group_keeps_its_own_counts():
    rows = parse_half_splits(_payload([
        ("preas", 1, {"plateAppearances": 300, "atBats": 270, "stolenBases": 4}),
        ("posas", 1, {"plateAppearances": 250, "atBats": 220}),
        ("h", 1, {"plateAppearances": 999}),                       # not a half: dropped
    ]), 2024, "batting", "now")
    assert [(r["half"], r["pa"], r["sb"]) for r in rows] == [("first", 300, 4), ("second", 250, 0)]
    assert "bf" not in rows[0] and "outs" not in rows[0]


def _season(first_pa, second_pa, bf_gap=0):
    rows = []
    for half, pa in (("first", first_pa), ("second", second_pa)):
        rows.append({"mlbam_id": 1, "group": "batting", "half": half, "pa": pa, "bf": None})
        rows.append({"mlbam_id": 2, "group": "pitching", "half": half, "pa": None,
                     "bf": pa + bf_gap})
    return pd.DataFrame(rows)


def test_a_full_season_passes_and_2020_is_allowed_to_be_empty():
    validate_half_splits(_season(100_000, 85_000), 2024)
    validate_half_splits(pd.DataFrame(columns=["mlbam_id", "group", "half", "pa", "bf"]), 2020)


@pytest.mark.parametrize("df, message", [
    (_season(150_000, 35_000), "first half has"),
    (_season(100_000, 85_000, bf_gap=5_000), "batters faced"),
    (_season(30_000, 25_000), "only"),
])
def test_lopsided_or_thin_seasons_are_refused(df, message):
    with pytest.raises(ValueError, match=message):
        validate_half_splits(df, 2024)
