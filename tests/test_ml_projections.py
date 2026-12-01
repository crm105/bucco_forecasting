import numpy as np
import pandas as pd
import pytest

from bucco.models.ml import projections as mp


def _league():
    return pd.DataFrame({"season": [2015], "runs_per_win": [10.0],
                         "batting_replacement_runs_per_pa": [0.03],
                         "pitching_replacement_runs_per_ip": [0.1],
                         "sp_replacement_runs_per_ip": [0.12], "rp_replacement_runs_per_ip": [0.08],
                         "runs_per_pa": [0.12], "era": [4.0]})


def test_hitter_war_adds_learned_offense_position_and_replacement_at_last_seasons_constants():
    preds = pd.DataFrame({"season": [2016, 2016, 2011], "mlbam_id": [1, 2, 3],
                          "ml_pa": [600.0, np.nan, 500.0], "ml_off600": [12.0, 5.0, 0.0]})
    ids = pd.DataFrame({"season": [2016], "mlbam_id": [1], "player_name": ["A"], "age": [27],
                        "y1_bsr600": [6.0], "y1_mlb_pa": [500.0], "y2_bsr600": [np.nan],
                        "y2_mlb_pa": [0.0], "y3_bsr600": [0.0], "y3_mlb_pa": [100.0]})
    pos = pd.DataFrame({"season": [2016], "mlbam_id": [1], "pos_rate": [-0.01],
                        "has_position": [True]})
    out = mp.batter_frame(preds, ids, pos, _league())
    # only the hitter with a learned PA from FIRST_SEASON on
    assert out["mlbam_id"].tolist() == [1]
    r = out.iloc[0]
    assert r["off_runs"] == pytest.approx(12.0)
    assert r["def_runs"] == pytest.approx(-6.0)
    assert r["bsr"] == pytest.approx(5.0)          # (6 x 500 + 0 x 100) / 600 per 600 PA
    assert r["war"] == pytest.approx((12.0 - 6.0 + 18.0) / 10.0)


def test_pitcher_role_starts_and_war_follow_his_three_season_history():
    preds = pd.DataFrame({"season": [2016, 2016], "mlbam_id": [1, 2],
                          "ml_ip": [180.0, 60.0], "ml_runs9": [1.8, -0.9]})
    ids = pd.DataFrame({"season": [2016, 2016], "mlbam_id": [1, 2], "player_name": ["S", "R"],
                        "age": [28, 30], "start_share_w3": [0.9, 0.1], "tot3_start_eq": [90.0, 2.0],
                        "tot3_ip": [540.0, 200.0], "tot3_bf": [2250.0, np.nan]})
    out = mp.pitcher_frame(preds, ids, _league()).set_index("mlbam_id")
    assert out.loc[1, "role"] == "SP" and out.loc[2, "role"] == "RP"
    assert out.loc[1, "gs"] == pytest.approx(30.0)
    assert out.loc[2, "bf"] == pytest.approx(4.3 * 60.0)      # no batters faced: the default
    assert out.loc[1, "runs"] == pytest.approx(36.0)
    rep = 0.08 + 0.04 * 0.9
    assert out.loc[1, "war"] == pytest.approx((36.0 + rep * 180.0) / 10.0)
    assert out.loc[2, "fip"] == pytest.approx(4.0 + 0.9)


def test_a_players_rate_does_not_depend_on_the_playing_time_it_is_computed_at():
    league = _league()
    ids = pd.DataFrame({"season": [2016], "mlbam_id": [1], "player_name": ["A"], "age": [27],
                        "y1_bsr600": [6.0], "y1_mlb_pa": [500.0], "y2_bsr600": [np.nan],
                        "y2_mlb_pa": [0.0], "y3_bsr600": [0.0], "y3_mlb_pa": [100.0]})
    pos = pd.DataFrame({"season": [2016], "mlbam_id": [1], "pos_rate": [-0.01],
                        "has_position": [True]})
    rates = []
    for pa in (100.0, mp.NOMINAL["batting"]):
        b = mp.batter_frame(pd.DataFrame({"season": [2016], "mlbam_id": [1], "ml_pa": [pa],
                                          "ml_off600": [12.0]}), ids, pos, league)
        rates.append(float(b["war"].iloc[0] / b["pa"].iloc[0]))
    assert rates[0] == pytest.approx(rates[1])
