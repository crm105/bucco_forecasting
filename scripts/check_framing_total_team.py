"""Does catcher framing explain the frontier's total team error, or only its pitching error?

scripts/check_team_pitching_mechanisms.py: the team's catchers' prior framing correlates -0.22
with the team pitching error (staffs throwing to good framers beat their projection). But
framing is already in our total: projected batting WAR includes each catcher's projected
fielding, framing included (Statcast fielding run value), while actual WAR counts it twice from
2016 (catcher fielding and the pitchers' FIP). If the pitching signal only offsets a credit
given on the batting side, a framing-neutral pitching model would move WAR between columns
without improving the forecast.

Per team-season (2012-2026 without 2020; framing from 2017, two prior seasons needed), the
frontier's projected minus actual WAR for batting, pitching and the total (each centered by
season, as `bucco evaluate`), and its wins error from the backtest, against the team's catchers'
prior-season framing in wins (framing_w, as in check_team_pitching_mechanisms): correlation, and
the RMSE after b x framing (fitted on half the team-seasons, scored on the other; 200 splits).

    uv run python scripts/check_framing_total_team.py [--model ml_il_sim_depth]
"""

from __future__ import annotations

import argparse

import duckdb
import numpy as np
import pandas as pd
from check_team_pitching_mechanisms import framing, held_out

from bucco.config import CACHE_DIR, DUCKDB_PATH
from bucco.evaluate import team_war
from bucco.evaluate.metrics import GAMES, SHORTENED_SEASONS
from bucco.models import FRONTIER, REGISTRY

D = CACHE_DIR / "derived" / "team_pitching_diagnosis"


def team_errors(model: str) -> pd.DataFrame:
    """season, team_id, batting, pitching, total (centered projected minus actual), cached."""
    f = D / f"{model}_team_war_errors.parquet"
    if f.exists():
        return pd.read_parquet(f)
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        features = con.sql("select * from marts.team_season_features").df()
    seasons = [s for s in range(2012, 2027) if s not in SHORTENED_SEASONS]
    err = team_war.errors(team_war.projected(REGISTRY[model](), features, seasons),
                          team_war.load_actual())
    err.to_parquet(f)
    return err


def wins_errors(model: str) -> pd.DataFrame:
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        r = con.sql("select season, team_id, pred_win_pct, actual_win_pct "
                    "from evaluate.backtest_results where model = ?", params=[model]).df()
    r = r[~r["season"].isin(SHORTENED_SEASONS)]
    e = (r["pred_win_pct"] - r["actual_win_pct"]) * GAMES
    r["wins"] = e - e.groupby(r["season"]).transform("mean")
    return r[["season", "team_id", "wins"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=FRONTIER)
    model = ap.parse_args().model
    t = team_errors(model).merge(wins_errors(model), on=["season", "team_id"], how="left") \
        .merge(framing(), on=["season", "team_id"]).dropna()
    t["framing_w"] = t["framing_w"] - t.groupby("season")["framing_w"].transform("mean")
    rng = np.random.default_rng(0)
    rows = []
    for part in ("batting", "pitching", "total", "wins"):
        s = t.assign(e_c=t[part])
        base, after = held_out(s, ["framing_w"], rng)
        b = float(np.sum(s["framing_w"] * s["e_c"]) / np.sum(s["framing_w"] ** 2))
        rows.append({"error": part, "corr with framing": float(s["e_c"].corr(s["framing_w"])),
                     "slope (per framing win)": b, "RMSE": base, "after b x framing": after,
                     "change": after - base})
    print(f"{model}: {len(t)} team-seasons {t['season'].min()}-{t['season'].max()}; "
          f"framing sd {t['framing_w'].std():.2f} wins; negative = good framers beat the "
          "projection")
    print(pd.DataFrame(rows).set_index("error").to_string(float_format=lambda v: f"{v:+.3f}"))


if __name__ == "__main__":
    main()
