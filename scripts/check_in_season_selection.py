"""Is the compressed team pitching projection in-season selection? (team-pitching-compression)

Good organizations may hand innings to whoever is pitching well and take them from whoever is
not, which raises their staff's total beyond any preseason projection of rates. Per team-season,
actual minus projected pitching WAR splits exactly into

* rate:      projected innings x (actual rate - projected rate)
* playing time: (actual - projected innings) x projected rate
* selection: (actual - projected innings) x (actual - projected rate)

(rates in WAR per inning; a pitcher who threw no innings for the team keeps his projected rate,
so his selection term is 0; one the model gave no rate counts at 0, replacement level). The
"perfect playing time" error in bucco evaluate is minus (rate + selection).

Reported per model (2012-2026 without 2020, team sums centered by season): the spread of each
part, its correlation with the staff's actual quality and with the same team's next season, how
much of the perfect-playing-time error it carries, the team slope of actual on projected with
and without it, and, per pitcher, whether rate surprises and innings surprises go together.

    uv run python scripts/check_in_season_selection.py
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR
from bucco.evaluate import backtest, metrics, projection_report
from bucco.models import REGISTRY

OUT = CACHE_DIR / "derived" / "team_pitching_diagnosis"
MODELS = ["ml_il_sim", "steamer_optimized"]


def allocations(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per team: season, team_id, mlbam_id, pt, war; per pitcher: season, mlbam_id, rate)."""
    team_path, rate_path = OUT / f"{name}_pitching_team.parquet", OUT / f"{name}_pitching.parquet"
    if not team_path.exists():
        team_seasons, features = backtest.load_inputs()
        seasons = backtest.supported_seasons(REGISTRY[name], team_seasons) or []
        proj = projection_report.collect(REGISTRY[name](), features, seasons)
        OUT.mkdir(parents=True, exist_ok=True)
        proj["pitching_team"][["season", "team_id", "mlbam_id", "pt", "war"]].to_parquet(team_path)
        proj["pitching"][["season", "mlbam_id", "rate"]].to_parquet(rate_path)
    return pd.read_parquet(team_path), pd.read_parquet(rate_path)


def centered(s: pd.Series) -> pd.Series:
    season = s.index.get_level_values("season")
    return s - s.groupby(season).transform("mean")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    act = projection_report.load_actual()
    act = act[(act["part"] == "pitching") & (act["playing_time"] > 0)][
        ["season", "team_id", "mlbam_id", "playing_time", "war"]].rename(
        columns={"playing_time": "ip_a", "war": "war_a"})
    out, per_pitcher = {}, {}
    for name in MODELS:
        alloc, rate = allocations(name)
        alloc = alloc.groupby(["season", "team_id", "mlbam_id"], as_index=False)[["pt", "war"]].sum()
        alloc = alloc.rename(columns={"pt": "ip_p", "war": "war_p"})
        seasons = set(alloc["season"]) - set(metrics.SHORTENED_SEASONS)
        x = alloc.merge(act, on=["season", "team_id", "mlbam_id"], how="outer")
        x = x[x["season"].isin(seasons) & (x["season"] >= 2012)]
        x = x.merge(rate.drop_duplicates(["season", "mlbam_id"]), on=["season", "mlbam_id"],
                    how="left")
        x[["ip_p", "war_p", "ip_a", "war_a"]] = x[["ip_p", "war_p", "ip_a", "war_a"]].fillna(0.0)
        x["r_p"] = (x["war_p"] / x["ip_p"].where(x["ip_p"] > 0)).fillna(x["rate"]).fillna(0.0)
        x["r_a"] = (x["war_a"] / x["ip_a"].where(x["ip_a"] > 0)).fillna(x["r_p"])
        x["rate_t"] = x["ip_p"] * (x["r_a"] - x["r_p"])
        x["pt_t"] = (x["ip_a"] - x["ip_p"]) * x["r_p"]
        x["sel_t"] = (x["ip_a"] - x["ip_p"]) * (x["r_a"] - x["r_p"])
        t = x.groupby(["season", "team_id"])[["rate_t", "pt_t", "sel_t", "war_a", "war_p"]].sum()
        t = t.apply(centered)
        nxt = t.reset_index().assign(season=lambda d: d["season"] - 1).set_index(
            ["season", "team_id"])
        both = t.join(nxt, rsuffix="_n", how="inner")
        pp = -(t["rate_t"] + t["sel_t"])                     # perfect-playing-time error
        tot = pp.var()

        def slope(a, b):
            return float((a * b).sum() / (a * a).sum())

        row = {"team-seasons": len(t), "perfect-playing-time error (RMSE)": float(np.sqrt((pp ** 2).mean()))}
        for part, lab in (("rate_t", "rate"), ("pt_t", "playing time"), ("sel_t", "selection")):
            row[f"{lab}: RMSE"] = float(np.sqrt((t[part] ** 2).mean()))
            row[f"{lab}: corr with staff quality"] = float(t[part].corr(t["war_a"]))
            row[f"{lab}: corr with next season"] = float(both[part].corr(both[f"{part}_n"]))
        row["selection: share of perfect-PT error variance (incl. covariance)"] = float(
            (-t["sel_t"]).cov(pp) / tot)
        row["team slope, actual on projected"] = slope(t["war_p"], t["war_a"])
        row["team slope, actual less selection on projected"] = slope(t["war_p"], t["war_a"] - t["sel_t"])
        out[name] = row
        # per pitcher: do rate surprises and innings surprises go together?
        p = x[(x["ip_p"] > 0) & (x["ip_a"] > 0)]
        per_pitcher[name] = {
            "pitchers (projected and pitched for the team)": len(p),
            "corr(innings surprise, rate surprise)": float(
                (p["ip_a"] - p["ip_p"]).corr(p["r_a"] - p["r_p"])),
            "projected but threw 0 innings for the team: share of projected innings": float(
                x.loc[(x["ip_p"] > 0) & (x["ip_a"] == 0), "ip_p"].sum() / x["ip_p"].sum()),
        }
    print("Team pitching WAR, actual minus projected, split into rate, playing time and selection")
    print(pd.DataFrame(out).to_string(float_format=lambda v: f"{v:+.3f}" if abs(v) < 1 else f"{v:.2f}"))
    print()
    print(pd.DataFrame(per_pitcher).to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
