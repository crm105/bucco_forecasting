"""The team-offense pitcher input (bucco.models.ml.team_offense) against production, by season.

Production is the saved pitcher fit (pitchers.PREDICTIONS_OWN, bucco fit-ml); the variant is the
same fit with team_off added (scripts/eval_pitcher_inputs.py --variants team_offense, cached in
data/cache/derived/arsenal_experiment/team_offense_*). Production's predictions are also written
there as production_* (files the eval scripts read; rows from the variant, the same rows) so
scripts/eval_pitcher_inputs.py and scripts/eval_staff_team.py can compare both.

Printed: pitcher rate RMSE by target season (runs per 9, centered by season, innings-weighted),
for 30+ IP (the usual window) and everyone who pitched, and the change.

    uv run python scripts/eval_team_offense.py
"""

from __future__ import annotations

import pandas as pd

from bucco.config import CACHE_DIR
from bucco.models.ml import core, pitchers

D = CACHE_DIR / "derived" / "arsenal_experiment"


def main() -> None:
    var = pd.read_parquet(D / "team_offense_rate.parquet").rename(columns={"ml_runs9": "pred"})
    rows = pd.read_parquet(D / "team_offense_rate_rows.parquet")
    prod = pitchers.load_rate_all().rename(columns={"ml_runs9": "pred"})
    own = pd.read_parquet(pitchers.PREDICTIONS_OWN)
    for kind in ("rate", "innings", "rate_rows", "inn_rows"):
        f = D / f"production_{kind}.parquet"
        if kind == "rate":
            own[["season", "mlbam_id", "ml_runs9"]].dropna().to_parquet(f)
        elif kind == "innings":
            own[["season", "mlbam_id", "ml_ip"]].dropna().to_parquet(f)
        else:
            pd.read_parquet(D / f"team_offense_{kind}.parquet").to_parquet(f)

    base = rows[rows["y"].notna() & (rows["vol"] > 0) & (rows["season"] >= 2012)
                & ~rows["season"].isin(core.SHORTENED)]
    out = {}
    for name, p in {"production": prod, "team_offense": var}.items():
        x = base.merge(p[["season", "mlbam_id", "pred"]], on=["season", "mlbam_id"])
        out[name] = x
    common = out["production"][["season", "mlbam_id"]].merge(out["team_offense"][["season",
                                                                                  "mlbam_id"]])
    res = {}
    for cut, lo in (("30+ IP", pitchers.MIN_RATE_IP), ("everyone", 0.0)):
        for name, x in out.items():
            x = x.merge(common)
            x = x[x["vol"] >= lo] if lo else x
            col = {s: core.rmse(g["pred"], g, centered=True) for s, g in x.groupby("season")}
            col["2012-26"] = core.rmse(x["pred"], x, centered=True)
            col["2016-26"] = core.rmse(x.loc[x["season"] >= 2016, "pred"],
                                       x[x["season"] >= 2016], centered=True)
            res[(cut, name)] = col
    t = pd.DataFrame(res)
    for cut in ("30+ IP", "everyone"):
        t[(cut, "change")] = t[(cut, "team_offense")] - t[(cut, "production")]
        t[(cut, "%")] = (t[(cut, "change")] / t[(cut, "production")]).map("{:+.2%}".format)
    t = t[[(c, k) for c in ("30+ IP", "everyone")
           for k in ("production", "team_offense", "change", "%")]]
    print("Pitcher rate RMSE by target season (runs per 9, centered, innings-weighted):")
    print(t.to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
