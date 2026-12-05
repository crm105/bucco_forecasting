"""Ceiling check for minor-league stuff grades (docs/R&D/stuff_models.md): before building a
stuff model for minor-league pitches, do the raw ingredients of stuff in a pitcher's
minor-league Statcast season explain the frontier's rate error the next season?

Per pitcher and season of minor-league Statcast (Triple-A and Single-A, savant minor_pitches,
300+ pitches): fastball speed (four-seam, sinker, cutter) and its 90th percentile, four-seam
induced vertical break, whiffs per swing, swinging strikes and called strikes plus whiffs per
pitch, chase rate (swings at pitches outside the zone), zone rate, hard-hit rate (95+ mph) and
expected wOBA on contact; each centered by level and season, Triple-A share of his pitches.

Target: the frontier's rate error next season (actual minus predicted runs saved per 9,
centered by season over all pitchers, 30+ MLB innings, weighted by innings; the cached
arsenal_experiment fit). Fitted with each target season held out in turn (leave one season
out), so the gain is out of sample: the RMSE of the error before and after, for pitchers with
no MLB innings the season before and for those with some, and what it would be over all rated
pitchers in those seasons.

    uv run python scripts/ceiling_milb_stuff.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR
from bucco.extract.savant_minor_pitches import MINOR_PITCHES_DIR

EXP = CACHE_DIR / "derived" / "arsenal_experiment"
MIN_PITCHES = 300
MIN_IP = 30.0
FASTBALLS = {"FF", "SI", "FC"}
SWINGS = {"swinging_strike", "swinging_strike_blocked", "foul", "foul_tip", "hit_into_play",
          "foul_bunt", "missed_bunt", "bunt_foul_tip"}
WHIFFS = {"swinging_strike", "swinging_strike_blocked", "missed_bunt"}
METRICS = ["fb_speed", "fb_speed90", "ff_ivb", "whiff", "swstr", "csw", "chase", "zone",
           "hard", "xwoba_con", "aaa_share"]


def season_metrics(season: int) -> pd.DataFrame:
    d = pd.read_parquet(MINOR_PITCHES_DIR / f"season={season}.parquet", columns=[
        "pitcher", "level", "pitch_type", "release_speed", "pfx_z", "description", "zone",
        "type", "launch_speed", "estimated_woba_using_speedangle"])
    d = d.rename(columns={"pitcher": "mlbam_id"})
    d["swing"] = d["description"].isin(SWINGS)
    d["whiff"] = d["description"].isin(WHIFFS)
    d["cs"] = d["description"].eq("called_strike")
    d["in_zone"] = d["zone"].between(1, 9)
    d["out_zone"] = d["zone"].gt(9)
    d["fb"] = d["pitch_type"].isin(FASTBALLS)
    bip = d["type"].eq("X")
    g = d.groupby("mlbam_id")
    out = pd.DataFrame({
        "n": g.size(),
        "fb_speed": d["release_speed"].where(d["fb"]).groupby(d["mlbam_id"]).mean(),
        "fb_speed90": d["release_speed"].where(d["fb"]).groupby(d["mlbam_id"]).quantile(0.9),
        "ff_ivb": (d["pfx_z"] * 12).where(d["pitch_type"].eq("FF")).groupby(d["mlbam_id"]).mean(),
        "whiff": g["whiff"].sum() / g["swing"].sum().where(lambda s: s > 0),
        "swstr": g["whiff"].mean(),
        "csw": (g["whiff"].sum() + g["cs"].sum()) / g.size(),
        "chase": (d["swing"] & d["out_zone"]).groupby(d["mlbam_id"]).sum()
        / g["out_zone"].sum().where(lambda s: s > 0),
        "zone": g["in_zone"].mean(),
        "hard": (d["launch_speed"] >= 95).where(bip).groupby(d["mlbam_id"]).mean(),
        "xwoba_con": d["estimated_woba_using_speedangle"].where(bip).groupby(
            d["mlbam_id"]).mean(),
        "aaa_share": d["level"].eq("AAA").groupby(d["mlbam_id"]).mean(),
    })
    out = out[out["n"] >= MIN_PITCHES].reset_index()
    # center by level: his values against the season's pitchers at his main level
    out["main"] = out["aaa_share"] >= 0.5
    for c in METRICS[:-1]:
        out[c] = out[c] - out.groupby("main")[c].transform("mean")
    out["season"] = season + 1                    # inputs for the next season
    return out.drop(columns="main")


def wls(y, X, w):
    X = np.column_stack([np.ones(len(y)), X])
    W = w / w.sum()
    return np.linalg.lstsq(X * np.sqrt(W)[:, None], y * np.sqrt(W), rcond=None)[0]


def main() -> None:
    files = sorted(MINOR_PITCHES_DIR.glob("season=*.parquet"))
    m = pd.concat([season_metrics(int(f.stem.split("=")[1])) for f in files], ignore_index=True)
    rate = pd.read_parquet(EXP / "frontier_rate.parquet").merge(
        pd.read_parquet(EXP / "frontier_rate_rows.parquet"), on=["season", "mlbam_id"])
    rate = rate[(rate["vol"] >= MIN_IP) & rate["y"].notna()].copy()
    for c in ("y", "ml_runs9"):
        rate[c] = rate[c] - (rate[c] * rate["vol"]).groupby(rate["season"]).transform("sum") \
            / rate["vol"].groupby(rate["season"]).transform("sum")
    rate["err"] = rate["y"] - rate["ml_runs9"]
    seasons = sorted(set(m["season"]) & set(rate["season"]))
    allr = rate[rate["season"].isin(seasons)]
    d = allr.merge(m, on=["season", "mlbam_id"])
    d[METRICS] = d[METRICS].astype(float).fillna(0.0)
    d["no_mlb"] = d["y1_mlb_ip"].fillna(0.0) <= 0
    pred = pd.Series(0.0, index=d.index)
    for s in seasons:
        tr, te = d[d["season"] != s], d["season"] == s
        b = wls(tr["err"].to_numpy(), tr[METRICS].to_numpy(), tr["vol"].to_numpy())
        pred[te] = b[0] + d.loc[te, METRICS].to_numpy() @ b[1:]
    d["adj"] = d["err"] - pred

    def rmse(e, w):
        return float(np.sqrt(np.average(e ** 2, weights=w)))

    print(f"Target seasons {seasons[0]}-{seasons[-1]}: {len(allr)} rated pitcher-seasons "
          f"(30+ IP), {len(d)} with a minor-league Statcast season before "
          f"({int(d['no_mlb'].sum())} with no MLB innings that season)\n")
    print(f"{'group':<32}{'n':>6}{'RMSE':>9}{'with MiLB':>11}{'change':>9}")
    for name, g in (("no MLB innings the season before", d[d["no_mlb"]]),
                    ("some MLB innings", d[~d["no_mlb"]]), ("all with MiLB data", d)):
        a, b = rmse(g["err"], g["vol"]), rmse(g["adj"], g["vol"])
        print(f"{name:<32}{len(g):>6}{a:>9.4f}{b:>11.4f}{(b / a - 1):>+9.2%}")
    sse = float((allr["err"] ** 2 * allr["vol"]).sum())
    sse_adj = sse - float(((d["err"] ** 2 - d["adj"] ** 2) * d["vol"]).sum())
    base = np.sqrt(sse / allr["vol"].sum())
    print(f"{'all rated pitchers':<32}{len(allr):>6}{base:>9.4f}"
          f"{np.sqrt(sse_adj / allr['vol'].sum()):>11.4f}"
          f"{(np.sqrt(sse_adj / sse) - 1):>+9.2%}")
    b = wls(d["err"].to_numpy(), d[METRICS].to_numpy(), d["vol"].to_numpy())
    print("\nAll seasons fit (runs saved per 9 per unit):",
          ", ".join(f"{c} {v:+.3f}" for c, v in zip(METRICS, b[1:], strict=True)))


if __name__ == "__main__":
    main()
