import numpy as np
import pandas as pd
import pytest

from bucco.models.ml import hitter_skills as hs
from bucco.models.ml import hitters


def _games(seed=0, players=60, seasons=(2016, 2017, 2018, 2019), games_per=20, per_game=20):
    """Synthetic per-game sums: every skill a 0/1 event with a stable per-player talent."""
    rng = np.random.default_rng(seed)
    talent = rng.normal(0.3, 0.08, players).clip(0.05, 0.95)
    rows = []
    for s in seasons:
        for p in range(players):
            for d in range(games_per):
                x = rng.random(per_game) < talent[p]
                row = {"season": s, "mlbam_id": p, "game_date": pd.Timestamp(s, 4, 1)
                       + pd.Timedelta(days=d)}
                for k in hs.SKILLS:
                    row |= {f"n_{k}": per_game, f"s_{k}": x.sum(), f"q_{k}": x.sum()}
                rows.append(row)
    return hs.tidy_games(pd.DataFrame(rows)), talent


def test_parameters_recover_stable_talent():
    g, _ = _games()
    seasons = g.groupby(["season", "mlbam_id"]).sum(numeric_only=True).reset_index()
    p = hs.parameters(seasons, "chase", 2020)
    assert p["rho"] > 0.8                      # talent does not change
    assert p["shrink"] == pytest.approx(0.21 / 0.0064, rel=0.5)   # r / s2


def test_estimates_track_talent_and_use_only_earlier_seasons():
    g, talent = _games()
    est, params = hs.estimates(g, [2019, 2020])
    assert list(est.columns) == ["season", "mlbam_id", *hs.FEATURES]
    e19 = est[est["season"] == 2019].set_index("mlbam_id")
    assert np.corrcoef(e19["hl_chase"], talent - talent.mean())[0, 1] > 0.9
    # 2019's inputs come from 2016-18 only: three seasons of events, decayed
    assert (e19["hln_chase"] < 3 * 20 * 20).all()
    assert set(params["target"]) == {2019, 2020}


def test_longer_half_life_keeps_more_effective_sample():
    g, _ = _games()
    short, _ = hs.estimates(g, [2019], scale=1.0)
    long, _ = hs.estimates(g, [2019], scale=3.0)
    assert (long["hln_whiff"].to_numpy() > short["hln_whiff"].to_numpy()).all()


def test_replaced_picks_only_covered_statcast_inputs():
    cols = ["sc1_xwoba", "scavg_exit_velocity_avg", "scd_k_percent", "sc1_sprint_speed",
            "y1_pa", "scs600_attack_angle"]
    assert hs.replaced(cols) == ["sc1_xwoba", "scavg_exit_velocity_avg", "scd_k_percent",
                                 "scs600_attack_angle"]


def test_offense_model_swaps_covered_statcast_for_skills():
    off, pa = hitters.features("offense"), hitters.features("PA")
    assert set(hs.FEATURES) <= set(off)
    assert not hs.replaced(off)
    assert hs.replaced(pa)                      # the PA model keeps them
    assert not set(hs.FEATURES) & set(pa)


def test_features_reads_cache_unless_pitches_are_newer(tmp_path, monkeypatch):
    pitches = tmp_path / "pitches"
    pitches.mkdir()
    (pitches / "season=2016.parquet").write_bytes(b"")
    out = tmp_path / "skills.parquet"
    cached = pd.DataFrame({"season": [2017], "mlbam_id": [1]})
    cached.to_parquet(out)
    monkeypatch.setattr(hs, "games", lambda p: pytest.fail("should read the cache"))
    pd.testing.assert_frame_equal(hs.features(pitches, out), cached)
