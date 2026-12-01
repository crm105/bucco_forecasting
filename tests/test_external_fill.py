import duckdb
import numpy as np
import pandas as pd
import pytest

from bucco.models import player_inputs as pi


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "t.duckdb"
    proj = pd.DataFrame({
        "source": ["steamer", "zips", "steamer", "steamer"],
        "season": [2024] * 4,
        "player_type": ["batter", "batter", "pitcher", "batter"],
        "mlbam_id": [1, 1, 2, 3],
        "player_name": ["Import Bat", "Import Bat", "Import Arm", "Ours"],
        "plate_appearances": [600.0, 400.0, np.nan, 500.0],
        "off_runs": [12.0, 4.0, np.nan, 0.0], "def_runs": [-6.0, -4.0, np.nan, 0.0],
        "bsr_runs": [0.0, 0.0, np.nan, 0.0], "wrc_plus": [110.0, 100.0, np.nan, 100.0],
        "innings_pitched": [np.nan, np.nan, 180.0, np.nan],
        "games_started": [np.nan, np.nan, 30.0, np.nan], "games": [np.nan, np.nan, 30.0, np.nan],
        "fip": [np.nan, np.nan, 3.5, np.nan]})
    league = pd.DataFrame({"season": [2023], "runs_per_win": [10.0],
                           "batting_replacement_runs_per_pa": [0.03],
                           "pitching_replacement_runs_per_ip": [0.1],
                           "sp_replacement_runs_per_ip": [0.12],
                           "rp_replacement_runs_per_ip": [0.08], "runs_per_pa": [0.12],
                           "era": [4.4]})
    ages = pd.DataFrame({"season": [2024, 2024], "mlbam_id": [1, 2], "age": [28, 25]})
    with duckdb.connect(str(path)) as con:
        con.execute("create schema marts")
        for name, df in (("player_projections", proj), ("league_seasons", league),
                         ("ml_batter_features", ages.iloc[:1]),
                         ("ml_pitcher_features", ages.iloc[1:])):
            con.register("x", df)
            con.execute(f"create table marts.{name} as select * from x")
            con.unregister("x")
    return path


def test_rostered_players_we_cannot_project_take_the_external_mean_in_our_units(db):
    batters = pd.DataFrame({"season": [2024], "mlbam_id": [3], "team_id": [10], "pa": [500.0],
                            "off_runs": [0.0], "def_runs": [0.0], "war": [1.5]})
    pitchers = pd.DataFrame({"season": [2024], "mlbam_id": [9], "team_id": [10], "role": ["RP"],
                             "ip": [60.0], "gs": [0.0], "runs": [3.0], "start_share": [0.0],
                             "start_penalty": [0.03], "war": [0.5]})
    roster = pd.DataFrame({"season": [2024] * 4, "player_type": ["batter", "batter", "pitcher",
                                                                  "pitcher"],
                           "mlbam_id": [1, 3, 2, 9], "team_id": [10, 10, 11, 10]})
    b, p = pi.external_fill(batters, pitchers, roster, roster, path=db)
    assert sorted(b["mlbam_id"]) == [1, 3]                   # ours kept, the import added
    imp = b[b["mlbam_id"] == 1].iloc[0]
    assert imp["team_id"] == 10 and imp["pa"] == pytest.approx(500.0)
    assert imp["off_runs"] == pytest.approx((0.02 + 0.01) / 2 * 500)     # mean of per-PA rates
    assert imp["war"] == pytest.approx((7.5 - 5.0 + 15.0) / 10.0)
    arm = p[p["mlbam_id"] == 2].iloc[0]
    assert arm["team_id"] == 11 and arm["role"] == "SP"
    assert arm["runs"] == pytest.approx((4.4 - 3.5) / 9 * 180)          # FIP against last ERA
    assert arm["start_penalty"] == pytest.approx(0.03)
    assert arm["war"] == pytest.approx((18.0 + 0.12 * 180) / 10.0)
