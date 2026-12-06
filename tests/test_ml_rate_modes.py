import pandas as pd
import pytest

from bucco.models.ml import pitchers


@pytest.fixture
def walk(monkeypatch):
    """_walk stand-in: predicts each row's mean training target for its role (by start share),
    so parts and roles can be told apart."""
    calls = []

    def fake(train, predict, feats, targets, centered, models, arch, early_stopping="auto"):
        assert early_stopping is False          # rate fits train on everyone, without it
        calls.append(len(train))
        return predict[["season", "mlbam_id"]].assign(pred=train["y"].mean())

    monkeypatch.setattr(pitchers, "_walk", fake)
    parts = pd.DataFrame({"season": 2027, "mlbam_id": [1, 2],
                          "y_k": [1.0, 3.0], "y_bb": [0.5, 0.5], "y_hr": [0.0, -1.0],
                          "y_other": [0.1, 0.1]})
    monkeypatch.setattr(pitchers, "part_targets", lambda path: parts)
    return calls


def rows():
    return pd.DataFrame({"season": 2027, "mlbam_id": [1, 2], "y": [1.6, 2.6],
                         "avg3_gs_share": [0.9, None]})


def test_parts_are_fitted_one_by_one_and_summed(walk):
    out = pitchers._fit_rate(rows(), rows(), [], [2027], {}, None, "parts", None)
    assert len(walk) == 4
    # mean of each part summed: 2 + 0.5 - 0.5 + 0.1
    assert out["pred"].tolist() == pytest.approx([2.1, 2.1])


def test_roles_are_fitted_apart_and_missing_start_share_is_a_reliever(walk):
    out = pitchers._fit_rate(rows(), rows(), [], [2027], {}, None, "role", None)
    assert dict(zip(out["mlbam_id"], out["pred"], strict=True)) == {1: 1.6, 2: 2.6}


def test_an_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="rate mode"):
        pitchers._fit_rate(rows(), rows(), [], [2027], {}, None, "split", None)
