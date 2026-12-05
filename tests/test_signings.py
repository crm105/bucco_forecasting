import duckdb
import numpy as np
import pandas as pd
import pytest

from bucco.models.ml import pitchers as mlp
from bucco.models.ml import signings


class _RankModel:
    """Stands in for a fitted model: 'predicts' the placed pitcher's rank on his team."""

    def predict(self, x):
        return x["ctx_rank_team"].to_numpy() * 10.0


@pytest.fixture
def setup(tmp_path, monkeypatch):
    path = tmp_path / "t.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute("create schema marts")
        con.execute("create table marts.player_preseason_status as select 2027 as season, "
                    "3 as mlbam_id, 'il_60' as il_group")
    feats = pd.DataFrame({"season": 2027, "mlbam_id": [1, 2, 3, 10, 11],
                          "avg3_gs_share": 0.9, "y1_mlb_ip": 150.0, "y2_mlb_ip": 150.0})
    monkeypatch.setattr(signings.fx, "load", lambda kind, path: feats)
    runs9 = pd.DataFrame({"season": 2027, "mlbam_id": [1, 2, 3, 10, 11],
                          "ml_runs9": [1.0, 0.0, -1.0, 0.5, 2.0]})
    monkeypatch.setattr(mlp, "load_rate_all", lambda: runs9)
    roster = pd.DataFrame({"season": 2027, "player_type": "pitcher", "mlbam_id": [1, 2, 3],
                           "team_id": 7})
    return path, roster


def test_each_candidate_is_ranked_among_the_teams_pitchers_and_not_the_other_candidates(setup):
    path, roster = setup
    out = signings.pitcher_ip(2027, pd.DataFrame({"mlbam_id": [10, 11], "team_id": [7, 7]}),
                              roster, path, model={"season": 2027, "model": _RankModel(),
                                                   "new_bat_slope": 0.0})
    ranks = dict(zip(out["mlbam_id"], out["ml_ip"] / 10.0, strict=True))
    # 10 (0.5) ranks 2nd behind 1 (1.0); 11 (2.0) ranks 1st; neither sees the other
    assert ranks == {10: 2.0, 11: 1.0}
    assert (out["team_id"] == 7).all()


def test_a_saved_model_for_another_season_is_refused(setup):
    path, roster = setup
    with pytest.raises(ValueError, match="2026"):
        signings.pitcher_ip(2027, pd.DataFrame({"mlbam_id": [10], "team_id": [7]}), roster,
                            path, model={"season": 2026, "model": _RankModel()})


def test_a_placed_player_keeps_his_opening_day_injured_list_status(setup, monkeypatch):
    path, roster = setup
    seen = {}

    class Spy(_RankModel):
        def predict(self, x):
            seen["il"] = x["od_il_60"].tolist()
            return np.zeros(len(x))

    signings.pitcher_ip(2027, pd.DataFrame({"mlbam_id": [3, 10], "team_id": [7, 7]}), roster,
                        path, model={"season": 2027, "model": Spy()})
    assert seen["il"] == [1.0, 0.0]


def test_a_model_that_takes_recent_form_gets_each_pitchers_own(setup, monkeypatch):
    from bucco.models.ml import recent_form

    path, roster = setup
    rf = pd.DataFrame({"season": [2027, 2027, 2026], "mlbam_id": [10, 11, 10],
                       "rf_stuff_hl250": [0.4, -0.2, 9.0], "rf_n": [800, 600, 900]})
    monkeypatch.setattr(recent_form, "features", lambda: rf)
    seen = {}

    class Spy(_RankModel):
        cols = ("ctx_rank_team", *recent_form.FEATURES)

        def predict(self, x):
            seen.update(dict(zip(x["mlbam_id"], x["rf_stuff_hl250"], strict=True)))
            return np.zeros(len(x))

    signings.pitcher_ip(2027, pd.DataFrame({"mlbam_id": [10, 11, 1], "team_id": [7, 7, 7]}),
                        roster, path, model={"season": 2027, "model": Spy()})
    assert seen[10] == 0.4 and seen[11] == -0.2 and np.isnan(seen[1])
