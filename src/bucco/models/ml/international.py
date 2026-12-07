"""Playing time and pitcher rates for foreign professionals in the first season of their MLB deal.

The learned models see no history for a player arriving from NPB, KBO or Cuba, so a Yamamoto and a
depth signing get the same row: depth-level playing time and the group's average rate. Their
contract (data/manual/international_signings.csv) is the market's view of what our data cannot
see. Two features per fit, for major-league deals only:

* log(AAV / qualifying offer of that offseason) (data/manual/qualifying_offer.csv), so contracts
  from different winters are on one scale;
* hitters: age on July 1 of the season (young signings, mostly Cuban, often start in the
  minors); pitchers: guaranteed years. Source league adds nothing once age is in.

In the first season a contract covers, with fits on earlier contracts only (MIN_TRAIN or more;
2020 left out as a target):

* hitters' PA: replaced by the contract fit (the learned PA carries no information for them);
* pitchers' innings: the learned innings shifted by the contract fit of their error;
* pitchers' runs per 9: shifted the same way (weighted by innings, MIN_RATE_IP or more).
Hitters' offense rate is left alone: contract value does not predict it (docs/R&D/international.md).

Targets are the learned models' own (marts.ml_*_features target_pa, target_ip, target_runs), the
learned predictions their saved walk-forward ones, so a season's fit uses only what was known
before it.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from bucco.config import DUCKDB_PATH, MANUAL_DIR

CONTRACTS = MANUAL_DIR / "international_signings.csv"
QUALIFYING_OFFER = MANUAL_DIR / "qualifying_offer.csv"
MIN_TRAIN = 8            # earlier contracts needed before a season's fit is used
MIN_RATE_IP = 20.0       # innings for a pitcher's season to count in the rate fit
CAPS = {"ml_pa": 700.0, "ml_ip": 220.0}
FEATURES = {"batter": ["l_rel", "age"], "pitcher": ["l_rel", "yrs"]}


def contracts(path: Path = CONTRACTS, qo_path: Path = QUALIFYING_OFFER,
              db: Path = DUCKDB_PATH) -> pd.DataFrame:
    """season (first season the deal covers), mlbam_id, from_league, l_rel, yrs, age (on July 1
    of the season, from the MLB birth date): major-league deals with a reported guarantee, one
    row per player and season."""
    k = pd.read_csv(path, dtype={"mlbam_id": "Int64"})
    qo = pd.read_csv(qo_path).set_index("season")["qo_usd"]
    k = k[(k["deal_level"] == "major") & k["mlbam_id"].notna() & k["guarantee_usd"].notna()
          & k["years"].notna()].copy()
    k["season"] = k["first_contract_season"].astype(int)
    k["mlbam_id"] = k["mlbam_id"].astype("int64")
    k["yrs"] = k["years"].astype(float)
    k["l_rel"] = np.log(k["guarantee_usd"] / k["yrs"] / k["season"].map(qo))
    with duckdb.connect(str(db), read_only=True) as con:
        born = con.sql("select mlbam_id, birth_date from staging.stg_mlb__people").df()
    k = k.merge(born, on="mlbam_id", how="left")
    k["age"] = (pd.to_datetime(k["season"].astype(str) + "-07-01")
                - pd.to_datetime(k["birth_date"])).dt.days / 365.25
    return k.dropna(subset=["l_rel", "age"]).drop_duplicates(["season", "mlbam_id"])[
        ["season", "mlbam_id", "from_league", "l_rel", "yrs", "age"]].reset_index(drop=True)


def _targets(path=DUCKDB_PATH) -> dict[str, pd.DataFrame]:
    with duckdb.connect(str(path), read_only=True) as con:
        return {"batter": con.sql("select season, mlbam_id, target_pa "
                                  "from marts.ml_batter_features").df(),
                "pitcher": con.sql("select season, mlbam_id, target_ip, target_runs "
                                   "from marts.ml_pitcher_features").df()}


def _wls(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    X = np.column_stack([np.ones(len(x)), x])
    W = w / w.sum()
    return np.linalg.lstsq(X.T @ (X * W[:, None]), X.T @ (y * W), rcond=None)[0]


def training_rows(kind: str, preds: pd.DataFrame, k: pd.DataFrame,
                  targets: pd.DataFrame) -> pd.DataFrame:
    """Contracts joined to the learned prediction and the actual target of their first season."""
    x = k.merge(preds, on=["season", "mlbam_id"]).merge(targets, on=["season", "mlbam_id"])
    x = x[x["season"] != 2020]
    if kind == "batter":
        return x.dropna(subset=["ml_pa", "target_pa"])
    x = x.dropna(subset=["ml_ip", "target_ip"])
    x["runs9"] = x["target_runs"] / x["target_ip"].where(x["target_ip"] > 0) * 9
    return x


def fits(kind: str, rows: pd.DataFrame, season: int) -> dict[str, np.ndarray]:
    """Coefficients (intercept, FEATURES[kind]) fitted on contracts before `season`, per
    adjusted column; empty where fewer than MIN_TRAIN contracts."""
    tr = rows[rows["season"] < season]
    f = FEATURES[kind]
    out = {}
    if kind == "batter":
        if len(tr) >= MIN_TRAIN:
            out["ml_pa"] = _wls(tr[f].to_numpy(), tr["target_pa"].to_numpy(),
                                np.ones(len(tr)))
        return out
    if len(tr) >= MIN_TRAIN:
        out["ml_ip"] = _wls(tr[f].to_numpy(), (tr["target_ip"] - tr["ml_ip"]).to_numpy(),
                            np.ones(len(tr)))
    r = tr[(tr["target_ip"] >= MIN_RATE_IP) & tr["ml_runs9"].notna()]
    if len(r) >= MIN_TRAIN:
        out["ml_runs9"] = _wls(r[f].to_numpy(), (r["runs9"] - r["ml_runs9"]).to_numpy(),
                               r["target_ip"].to_numpy())
    return out


def adjust(bat_preds: pd.DataFrame, pit_preds: pd.DataFrame, path=DUCKDB_PATH,
           k: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The learned predictions with each signing's first contract season replaced (hitters' PA)
    or shifted (pitchers' innings and runs per 9) by the contract fits of earlier signings."""
    k = contracts() if k is None else k
    targets = _targets(path)
    out = []
    for kind, preds in (("batter", bat_preds), ("pitcher", pit_preds)):
        preds = preds.copy()
        rows = training_rows(kind, preds, k, targets[kind])
        hit = preds.reset_index().merge(k, on=["season", "mlbam_id"])
        for season, g in hit.groupby("season"):
            coef = fits(kind, rows, int(season))
            X = np.column_stack([np.ones(len(g)), g[FEATURES[kind]].to_numpy()])
            for col, b in coef.items():
                value = X @ b
                if kind == "pitcher":
                    value = g[col].to_numpy() + value
                if col in CAPS:
                    value = np.clip(value, 0.0, CAPS[col])
                preds.loc[g["index"].to_numpy(), col] = value
        out.append(preds)
    return out[0], out[1]
