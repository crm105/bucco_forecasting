"""Which pitchers carry the compression in team pitching WAR? (team pitching compression)

With actual innings ("perfect playing time"), our pitcher rates are calibrated per pitcher (slope
about 1.0) but compressed per team: actual team pitching WAR on projected has slope well above 1,
more than Steamer's. The excess splits exactly by groups of pitchers. With team error e =
actual - projected and projected P (both centered by season),

    slope - 1 = cov(e, P) / var(P) = sum over groups g of cov(e_g, P) / var(P),

where e_g is the team's error summed over its pitchers in group g. Each group's term is its share
of the compression: how much more the group's pitchers beat (or miss) their projections on teams
projected to pitch well. Groups (all known before the season, except "unprojected"):

* projected or not (unprojected pitchers count 0, as in the evaluation);
* MLB history: MLB innings over the three previous seasons;
* prior role: starter (half or more of last season's games started) or reliever;
* age;
* new to the organization: threw for another team last season (or not in MLB);
* projected quality: the pitcher's own projected rate, by tercile within season.

Each term is then split into within-group calibration (the group's slope of actual on projected
rate times its innings) and the rest: e_g = (a_g - p_g), and cov(e_g, P) = cov(a_g, P) -
cov(p_g, P).

Then the direct test of a shared staff effect: per pitcher (20+ IP, IP-weighted, centered by
season), actual WAR per inning on his own projected rate and his teammates' (the team's other
pitchers, weighted by their innings), with standard errors clustered by team-season. A
teammates' coefficient above 0 means a pitcher does better than his own projection says when
his staff is projected to be good. Split by organization status.

2012-2026 without 2020, rates cached in data/cache/derived/team_pitching_diagnosis/
(scripts/diagnose_team_pitching.py).

    uv run python scripts/decompose_pitching_compression.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR
from bucco.evaluate import metrics, projection_report
from bucco.models.ml import features as fx

D = CACHE_DIR / "derived" / "team_pitching_diagnosis"
MODELS = {"ours": "ml_il_sim", "Steamer": "steamer_optimized"}
KEY = ["season", "team_id"]


def centered(s: pd.Series) -> pd.Series:
    return s - s.groupby(level="season").transform("mean")


def groups(x: pd.DataFrame) -> dict[str, pd.Series]:
    hist = x["mlb_ip3"]
    age = x["age"]
    return {
        "projected": np.where(x["projected"], "projected", "unprojected"),
        "MLB IP, prior 3 seasons": pd.cut(hist, [-1, 0, 100, 300, np.inf],
                                          labels=["0", "1-100", "100-300", "300+"]).astype(str),
        "prior role": np.where(x["y1_gs_share"].isna(), "no MLB last season",
                               np.where(x["y1_gs_share"] >= 0.5, "starter", "reliever")),
        "age": pd.cut(age, [0, 25, 28, 31, 99], labels=["<=25", "26-28", "29-31", "32+"])
                 .astype(str),
        "organization": np.where(x["same_org"], "same team as last season", "new to team"),
        "projected rate": x["rate_tercile"],
    }


def load(model: str, act: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    r = pd.read_parquet(D / f"{model}_pitching.parquet").drop_duplicates(["season", "mlbam_id"])
    x = act[act["season"].isin(set(r["season"]))].merge(r, on=["season", "mlbam_id"], how="left")
    x["projected"] = x["rate"].notna()
    x["rate"] = x["rate"].fillna(0.0)
    x["proj"] = x["ip"] * x["rate"]
    x = x.merge(feats, on=["season", "mlbam_id"], how="left")
    x["mlb_ip3"] = x["tot3_mlb_ip"].fillna(0.0)
    q = x[x["projected"]].groupby("season")["rate"].transform(
        lambda s: pd.qcut(s, 3, labels=["low", "mid", "high"]))
    x["rate_tercile"] = q.reindex(x.index).astype(str).replace("nan", "unprojected")
    return x


def clustered_wls(x: pd.DataFrame, cols: list[str], y: str, w: str, cluster: pd.Series
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Weighted least squares of y on an intercept and cols, with cluster-robust standard
    errors."""
    X = np.c_[np.ones(len(x)), x[cols].to_numpy()]
    wt, yv = x[w].to_numpy(), x[y].to_numpy()
    bread = np.linalg.inv((X * wt[:, None]).T @ X)
    b = bread @ (X * wt[:, None]).T @ yv
    score = pd.DataFrame(X * (wt * (yv - X @ b))[:, None]).groupby(cluster.to_numpy()).sum()
    cov = bread @ (score.T.to_numpy() @ score.to_numpy()) @ bread
    return b, np.sqrt(np.diag(cov))


def teammates(x: pd.DataFrame) -> None:
    x = x[x["projected"]]
    s = x.groupby(KEY).agg(sp=("proj", "sum"), si=("ip", "sum"))
    x = x.join(s, on=KEY)
    x["mates"] = (x["sp"] - x["proj"]) / (x["si"] - x["ip"])
    x = x[x["ip"] >= 20].copy()
    x["act"] = x["war"] / x["ip"]
    for c in ("rate", "act", "mates"):
        x[c] = x[c] - x.groupby("season")[c].transform("mean")
    org = np.where(x["prev_team"].isna(), "no MLB last season",
                   np.where(x["same_org"], "returning", "acquired"))
    sd = 180 * np.sqrt(np.average(x["mates"] ** 2, weights=x["ip"]))
    print(f"  teammates' projected rate: sd across pitchers {sd:.2f} WAR per 180 IP")
    for k, sub in [("all", x), *x.groupby(org)]:
        cl = sub["season"].astype(str) + "-" + sub["team_id"].astype(str)
        b, se = clustered_wls(sub, ["rate", "mates"], "act", "ip", cl)
        print(f"    {k:<20} n {len(sub):>5}  own {b[1]:.2f} (se {se[1]:.2f})  "
              f"teammates {b[2]:+.2f} (se {se[2]:.2f})")


def main() -> None:
    act = projection_report.load_actual()
    act = act[(act["part"] == "pitching") & ~act["season"].isin(metrics.SHORTENED_SEASONS)
              & (act["season"] >= 2012) & (act["playing_time"] > 0)]
    act = act.rename(columns={"playing_time": "ip"})[["season", "mlbam_id", "team_id", "ip", "war"]]
    main_team = (act.sort_values("ip").drop_duplicates(["season", "mlbam_id"], keep="last")
                 [["season", "mlbam_id", "team_id"]])
    prev = main_team.assign(season=main_team["season"] + 1).rename(columns={"team_id": "prev_team"})
    act = act.merge(prev, on=["season", "mlbam_id"], how="left")
    act["same_org"] = act["prev_team"] == act["team_id"]
    f = fx.load("pitcher")
    feats = f[["season", "mlbam_id", "age", "tot3_mlb_ip", "y1_gs_share"]].drop_duplicates(
        ["season", "mlbam_id"])

    for label, model in MODELS.items():
        x = load(model, act, feats)
        t = x.groupby(KEY)[["proj", "war"]].sum()
        p, a = centered(t["proj"]), centered(t["war"])
        var = float((p ** 2).mean())
        e = a - p
        print(f"\n=== {label} ({model}): team slope of actual on projected "
              f"{float((p * a).mean()) / var:.2f}, team error RMSE "
              f"{float(np.sqrt((e ** 2).mean())):.2f}")
        for name, g in groups(x).items():
            x["g"] = g
            print(f"  {name}")
            for k, sub in x.groupby("g"):
                s = sub.groupby(KEY)[["proj", "war"]].sum().reindex(t.index, fill_value=0.0)
                pg, ag = centered(s["proj"]), centered(s["war"])
                term = float(((ag - pg) * p).mean()) / var
                sl = sub[sub["projected"] & (sub["ip"] >= 30)]
                if len(sl) > 30:
                    rc = sl["rate"] - sl.groupby("season")["rate"].transform("mean")
                    ac = sl["war"] / sl["ip"]
                    ac = ac - ac.groupby(sl["season"]).transform("mean")
                    w = sl["ip"]
                    own = float((w * rc * ac).sum() / (w * rc * rc).sum())
                    own_s = f"{own:5.2f}"
                else:
                    own_s = "    -"
                print(f"    {k:<28} share of IP {sub['ip'].sum() / x['ip'].sum():5.1%}  "
                      f"compression term {term:+.2f}  pitcher slope {own_s}  "
                      f"cov(actual, P) {float((ag * p).mean()) / var:+.2f}  "
                      f"cov(proj, P) {float((pg * p).mean()) / var:+.2f}")
        print("  actual rate on own and teammates' projected rate")
        teammates(x)


if __name__ == "__main__":
    main()
