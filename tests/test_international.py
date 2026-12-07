"""Foreign professionals' first season from their contract (bucco.models.ml.international)."""

import numpy as np
import pandas as pd
import pytest

from bucco.models.ml import international as intl


def _contracts(n, first=2014):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"season": first + np.arange(n) // 2, "mlbam_id": 100 + np.arange(n),
                         "l_rel": rng.normal(-1.0, 0.8, n), "yrs": rng.integers(1, 6, n)
                         .astype(float), "age": rng.uniform(21, 34, n)})


def test_hitter_pa_from_earlier_contracts_only(monkeypatch):
    k = _contracts(20)
    # history: PA = 400 + 100 * l_rel exactly; the learned PA says 150 for everyone
    pa = 400 + 100 * k["l_rel"]
    targets = {"batter": k[["season", "mlbam_id"]].assign(target_pa=pa),
               "pitcher": pd.DataFrame(columns=["season", "mlbam_id", "target_ip",
                                                "target_runs"])}
    monkeypatch.setattr(intl, "_targets", lambda path=None: targets)
    bat = k[["season", "mlbam_id"]].assign(ml_pa=150.0, ml_off600=2.0)
    pit = pd.DataFrame(columns=["season", "mlbam_id", "ml_ip", "ml_runs9"])
    b, _ = intl.adjust(bat, pit, k=k)
    first_fit = k["season"].sort_values().unique()[intl.MIN_TRAIN // 2]
    early = b["season"] < first_fit
    assert (b.loc[early, "ml_pa"] == 150.0).all()          # too few earlier contracts: unchanged
    late = ~early
    assert np.allclose(b.loc[late, "ml_pa"], pa[late])     # the fit recovers the rule
    assert (b["ml_off600"] == 2.0).all()                    # hitters' rate untouched


def test_pitchers_shifted_and_capped(monkeypatch):
    k = _contracts(24)
    ip = 60 + 200 * (k["l_rel"] + 2)                        # big contracts: very many innings
    runs = (0.5 * k["l_rel"]) * ip / 9                      # runs per 9 = 0.5 * l_rel
    targets = {"batter": pd.DataFrame(columns=["season", "mlbam_id", "target_pa"]),
               "pitcher": k[["season", "mlbam_id"]].assign(target_ip=ip, target_runs=runs)}
    monkeypatch.setattr(intl, "_targets", lambda path=None: targets)
    pit = k[["season", "mlbam_id"]].assign(ml_ip=40.0, ml_runs9=0.0)
    bat = pd.DataFrame(columns=["season", "mlbam_id", "ml_pa", "ml_off600"])
    _, p = intl.adjust(bat, pit, k=k)
    late = p["season"] >= 2020
    assert (p["ml_ip"] <= intl.CAPS["ml_ip"]).all()
    assert np.allclose(p.loc[late, "ml_ip"], np.clip(ip[late], 0, intl.CAPS["ml_ip"]))
    assert p.loc[late, "ml_runs9"].to_numpy() == pytest.approx(0.5 * k.loc[late, "l_rel"])


def test_contract_file_parses():
    k = intl.contracts()
    assert len(k) > 50
    assert k["l_rel"].notna().all() and (k["yrs"] >= 1).all()
    assert k["age"].between(17, 40).all()
    assert not k.duplicated(["season", "mlbam_id"]).any()
