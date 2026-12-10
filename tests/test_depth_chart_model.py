import logging
from datetime import date

import numpy as np
import pandas as pd
import pytest

from bucco.evaluate import backtest
from bucco.models.base import GAMES, LUCK_SD
from bucco.models.depth_chart_model import (
    THEORY_SLOPE,
    DepthChartModel,
    PlayerData,
)

POSITIONS = ["C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH"]


def _players(season, team_id, strength, base_id):
    """A full roster for one team. `strength` scales every player's WAR."""
    bat, pit, games = [], [], []
    for i, pos in enumerate(POSITIONS):
        pid = base_id + i
        bat.append({"season": season, "team_id": team_id, "mlbam_id": pid,
                    "player_name": f"b{pid}", "pa": 650.0, "war": 2.0 * strength,
                    "def_runs": 0.0, "fld_runs": np.nan, "bsr": 0.0,
                    "off_runs": 2.0 * strength * 10 - 20 * 650.0 / 600})
        if pos != "DH":   # last season's games give each batter his natural position
            for s in (season - 1, season):
                games.append({"season": s, "mlbam_id": pid, "position": pos, "games": 150})
    for i in range(12):
        pid = base_id + 100 + i
        pit.append({"season": season, "team_id": team_id, "mlbam_id": pid,
                    "player_name": f"p{pid}", "ip": 180.0 if i < 5 else 60.0,
                    "war": (2.0 if i < 5 else 0.4) * strength, "gs": 30.0 if i < 5 else 0.0})
    return bat, pit, games


def _data(seasons=(2021, 2022, 2023), strengths=((1.5, 1), (0.5, 1000))):
    bat, pit, games = [], [], []
    for season in seasons:
        for team_id, (strength, base) in enumerate(strengths, start=1):
            b, p, g = _players(season, team_id, strength, base * 10 + season * 10_000)
            bat += b
            pit += p
            games += g
    return PlayerData(pd.DataFrame(bat), pd.DataFrame(pit), pd.DataFrame(games))


def _history(seasons=(2021, 2022), better=0.56, worse=0.44):
    return pd.DataFrame([{"season": s, "team_id": t, "win_pct": w, "games_played": 162}
                         for s in seasons for t, w in ((1, better), (2, worse))])


def _features(season):
    return pd.DataFrame({"season": season, "team_id": [1, 2]})


def test_the_stronger_roster_is_forecast_to_win_more():
    model = DepthChartModel(_data())
    model.fit(_history())
    out = model.predict(2023, date(2023, 3, 30), _features(2023)).set_index("team_id")
    assert out.loc[1, "mean_win_pct"] > 0.5 > out.loc[2, "mean_win_pct"]
    assert model.slope > 0 and model.n_train == 2


def test_forecast_is_centered_on_the_league_average():
    model = DepthChartModel(_data())
    model.fit(_history())
    out = model.predict(2023, date(2023, 3, 30), _features(2023))
    assert out["mean_win_pct"].mean() == pytest.approx(model.intercept)


def test_with_too_little_history_it_uses_one_win_per_war():
    model = DepthChartModel(_data())
    model.fit(_history(seasons=(2022,)))
    assert model.slope == pytest.approx(THEORY_SLOPE)
    assert model.sd == pytest.approx(LUCK_SD)
    empty = pd.DataFrame(columns=["season", "team_id", "win_pct", "games_played"])
    model.fit(empty)
    assert model.intercept == 0.5 and model.slope == pytest.approx(THEORY_SLOPE)


def test_a_shortened_season_is_left_out_of_the_fit():
    history = _history(seasons=(2021, 2022))
    history.loc[history["season"] == 2021, "games_played"] = 60
    model = DepthChartModel(_data())
    model.fit(history)
    assert model.n_train == 1 and model.slope == pytest.approx(THEORY_SLOPE)


def test_predicting_a_season_without_projections_is_an_error():
    model = DepthChartModel(_data(seasons=(2021, 2022)))
    model.fit(_history())
    with pytest.raises(ValueError, match="no learned player projections for 2023"):
        model.predict(2023, date(2023, 3, 30), _features(2023))


def test_projections_dated_after_the_forecast_date_are_ignored(caplog):
    data = _data()
    data.batters["as_of_date"] = pd.Timestamp("2023-06-01")
    data.pitchers["as_of_date"] = pd.Timestamp("2023-06-01")
    data = PlayerData(data.batters, data.pitchers, data.positions)
    model = DepthChartModel(data)
    model.fit(_history())
    with caplog.at_level(logging.WARNING), \
            pytest.raises(ValueError, match="no learned player projections"):
        model.predict(2023, date(2023, 3, 30), _features(2023))
    assert "dated after" in caplog.text


def test_predictions_cover_every_team_in_the_features():
    model = DepthChartModel(_data())
    model.fit(_history())
    feats = pd.DataFrame({"season": 2023, "team_id": [1, 2, 3]})   # team 3 has no roster
    out = model.predict(2023, date(2023, 3, 30), feats)
    assert list(out["team_id"]) == [1, 2, 3]
    assert out["mean_win_pct"].iloc[2] == pytest.approx(model.intercept)
    assert np.isfinite(out["sd_win_pct"]).all()


def test_supported_seasons_follow_the_projection_data():
    team_seasons = pd.DataFrame({"season": list(range(2019, 2025)) * 2, "team_id": [1] * 6 + [2] * 6})
    seasons = backtest.supported_seasons(lambda: DepthChartModel(_data()), team_seasons)
    assert seasons == [2021, 2022, 2023]
    assert backtest.supported_seasons(lambda: type("M", (), {})(), team_seasons) is None


def test_one_win_per_war_constant():
    assert THEORY_SLOPE * GAMES == pytest.approx(1.0)


def test_a_raw_pitcher_list_goes_through_the_depth_chart(caplog):
    data = _data()
    raw = data.pitchers.copy()
    raw["ip"] *= 3.0       # about 4,600 IP per team: every pitcher's own innings
    listed = PlayerData(data.batters, raw, data.positions, source="Steamer")
    with caplog.at_level(logging.INFO):
        war = listed.team_war(2023)
    assert "raw list" in caplog.text
    assert np.isfinite(war).all() and war.loc[1] > war.loc[2]


def test_injury_draws_need_injured_list_probabilities():
    data = _data()
    with pytest.raises(ValueError, match="injured-list probabilities"):
        PlayerData(data.batters, data.pitchers, data.positions, injury_sims=5)


def test_model_name_and_source_appear_in_the_error():
    data = _data(seasons=(2021, 2022))
    given = PlayerData(data.batters, data.pitchers, data.positions, source="Steamer")
    model = DepthChartModel(given, name="steamer")
    model.fit(_history())
    with pytest.raises(ValueError, match="steamer: no Steamer player projections for 2023"):
        model.predict(2023, date(2023, 3, 30), _features(2023))


def test_the_runs_line_is_the_war_line_scaled_by_runs_per_win():
    data = _data()
    war_model = DepthChartModel(data)
    runs_model = DepthChartModel(data, in_runs=True)
    for model in (war_model, runs_model):
        model.fit(_history())
    assert runs_model.fitted_runs and not war_model.fitted_runs
    rpw = data.runs_per_win(2023)
    assert rpw == pytest.approx(data.runs_per_win(2022))
    # one runs-per-win across seasons: the same line, its slope per run instead of per WAR
    assert runs_model.slope * rpw == pytest.approx(war_model.slope)
    a = war_model.predict(2023, date(2023, 3, 30), _features(2023))
    b = runs_model.predict(2023, date(2023, 3, 30), _features(2023))
    assert np.allclose(a["mean_win_pct"], b["mean_win_pct"])


def test_the_runs_line_falls_back_to_one_win_per_war():
    model = DepthChartModel(_data(), in_runs=True)
    model.fit(_history(seasons=(2021,)))
    assert not model.fitted_runs and model.slope == pytest.approx(THEORY_SLOPE)


def test_batting_pa_must_be_optimized_or_learned():
    data = _data()
    with pytest.raises(ValueError, match="batting_pa"):
        PlayerData(data.batters, data.pitchers, data.positions, batting_pa="given")


def test_learned_batting_counts_each_batter_at_his_own_pa(monkeypatch):
    from bucco.models import injury_sim

    data = _data()
    probs = pd.DataFrame([{"season": 2023, "mlbam_id": i, "kind": k,
                           **{f"p{j}": 1.0 if j == 0 else 0.0 for j in range(6)}}
                          for k, f in (("batter", data.batters), ("pitcher", data.pitchers))
                          for i in f.loc[f["season"] == 2023, "mlbam_id"]])
    pitchers = data.pitchers.assign(start_share=1.0, age=28, runs=0.0)
    data.batters["age"] = 28

    def fake(bat, pit, rep, rpw, **kw):
        teams = pd.DataFrame({"team_id": [1, 2], "bat": [99.0, 99.0], "pit": [5.0, 3.0],
                              "sd": [1.0, 1.0]})
        batting = pd.DataFrame({"team_id": [1, 2], "mlbam_id": [-1, -1],
                                "player_name": "rep", "position": "DH", "pa": [1.0, 1.0],
                                "war": [99.0, 99.0]})
        pitching = pd.DataFrame({"team_id": [1, 2], "mlbam_id": [-1, -1],
                                 "player_name": "rep", "pool": "RP", "ip": [1.0, 1.0],
                                 "war": [5.0, 3.0]})
        return teams, {"batting": batting, "pitching": pitching}

    monkeypatch.setattr(injury_sim, "simulate_season", fake)
    learned = PlayerData(data.batters, pitchers, data.positions, injury_sims=2,
                         injury_probs=probs, batting_pa="learned")
    parts = learned.team_war_parts(2023)
    own = data.batters[data.batters["season"] == 2023].groupby("team_id")["war"].sum()
    assert parts["batting"].to_dict() == pytest.approx(own.to_dict())
    assert parts["pitching"].to_dict() == {1: 5.0, 2: 3.0}
    alloc = learned.player_allocations(2023)["batting"]
    assert alloc["pa"].sum() == pytest.approx(data.batters.loc[
        data.batters["season"] == 2023, "pa"].sum())
    # the optimizer's lineups stay for the outlook
    assert learned.sim_allocations[(2023, None)]["batting"]["war"].sum() == pytest.approx(198.0)
