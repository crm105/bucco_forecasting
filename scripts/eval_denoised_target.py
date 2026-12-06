"""Expected home runs in the pitcher rate model: as the training target and as an input
(docs/R&D/pitching_value_beyond_fip.md, "Untested: training on a denoised target").

The rate target is park-neutral FIP-based runs above average per 9 MLB innings. Its home-run part
(13 per home run) carries about three-quarters of its sampling noise: home runs are rare and
partly luck. Expected home runs replace each pitcher's home runs with the chance that his batted
balls leave the park: per season, the home-run rate of batted balls in the same exit-speed and
launch-angle bin (3 mph by 4 degrees), summed over his tracked batted balls; untracked batted
balls count their actual result. Scaled per season so the league's expected home runs equal its home
runs, and park-free by construction (exit speed and angle, not the fence).

Variants of the production rate fit (pitchers.PRODUCTION_EXTRA inputs, everyone who pitched,
early stopping off), all scored on the actual target against production's saved predictions:
* xhr_target: trained on the target with the home-run part replaced by expected home runs,
  -13/9 x (xHR - league park-neutral rate x BF) per 9 innings (training seasons from 2015; earlier
  ones keep the actual target, as Statcast starts then);
* xhr_input: production's target, plus expected home runs per 700 batters faced above the
  league's last season (xhr700_1), over the last three (xhr700_3) and batters faced over the
  three (xhr_bf3);
* xhr_both: both.
Targets before 2016 are unchanged and are production's.

    uv run python scripts/eval_denoised_target.py [xhr_target xhr_input xhr_both]
"""

from __future__ import annotations

import logging
import pickle
import sys

import duckdb
import pandas as pd
from eval_pitch_parts_inputs import report

from bucco.config import CACHE_DIR, DUCKDB_PATH
from bucco.models.ml import core
from bucco.models.ml import pitchers as mlp

PITCHES = "data/cache/savant/pitches/*.parquet"
OUT = CACHE_DIR / "derived" / "denoised_target.pkl"
XHR = CACHE_DIR / "derived" / "pitcher_xhr.parquet"
FIRST_TARGET = 2016

SQL = f"""
with b as (
  select game_year as season, pitcher as mlbam_id, launch_speed, launch_angle,
         (events = 'home_run')::int as hr,
         launch_speed is not null and launch_angle is not null as tracked,
         floor(launch_speed / 3) as sb, floor(launch_angle / 4) as ab
  from '{PITCHES}'
  where game_type = 'R' and type = 'X' and events is not null),
p as (select *, avg(hr) over (partition by season, sb, ab) as p_hr from b)
select season, mlbam_id, count(*) as bip, sum(hr) as hr_raw,
       sum(case when tracked then p_hr else hr end) as xhr
from p group by all
"""


def xhr() -> pd.DataFrame:
    """season, mlbam_id, xhr_runs (expected home-run part of the target, runs), hr_runs (the
    actual park-neutral part), bf, ip; xhr scaled to the league's home runs each season."""
    if XHR.exists():
        return pd.read_parquet(XHR)
    x = duckdb.sql(SQL).df()
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        ps = con.sql("select season, mlbam_id, sum(bf) as bf, sum(ip) as ip, "
                     "sum(hr_runs_neutral) as hr_runs, sum(hr) as hr from "
                     "marts.player_pitching_seasons group by 1, 2").df()
    d = ps.merge(x, on=["season", "mlbam_id"])
    # league home runs per batter faced (raw; park-neutral home runs sum to about the same, and
    # the rate model centers its target by season, so a level difference drops out)
    lg = d.groupby("season").apply(
        lambda g: pd.Series({"bf": g["bf"].sum(), "xhr": g["xhr"].sum(),
                             "hr": g["hr"].sum()}), include_groups=False)
    d = d.merge(lg.add_prefix("lg_").reset_index(), on="season")
    rate = d["lg_hr"] / d["lg_bf"]                    # league home runs per batter faced
    scale = d["lg_hr"] / d["lg_xhr"]
    d["xhr"] = d["xhr"] * scale
    d["xhr_runs"] = -13.0 / 9 * (d["xhr"] - rate * d["bf"])
    out = d[["season", "mlbam_id", "bf", "ip", "hr_runs", "xhr_runs", "xhr"]]
    out.to_parquet(XHR)
    return out


def inputs(x: pd.DataFrame) -> pd.DataFrame:
    """season (target), mlbam_id, xhr700_1, xhr700_3, xhr_bf3: expected home runs above the
    league per 700 batters faced, last season and over the last three."""
    x = x.assign(dev=-x["xhr_runs"] * 9 / 13)          # expected home runs above the league
    rows = []
    for k in (1, 2, 3):
        rows.append(x.assign(season=x["season"] + k, k=k)[["season", "mlbam_id", "k", "dev",
                                                             "bf"]])
    r = pd.concat(rows)
    last = r[r["k"] == 1].set_index(["season", "mlbam_id"])
    tot = r.groupby(["season", "mlbam_id"])[["dev", "bf"]].sum()
    out = pd.DataFrame({"xhr700_1": last["dev"] / last["bf"] * 700})
    out = out.join(pd.DataFrame({"xhr700_3": tot["dev"] / tot["bf"] * 700,
                                 "xhr_bf3": tot["bf"]}), how="outer")
    return out.reset_index()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    names = sys.argv[1:] or ["xhr_target", "xhr_input", "xhr_both"]
    x = xhr()
    extra = mlp.extra_frame(mlp.PRODUCTION_EXTRA).merge(inputs(x), on=["season", "mlbam_id"],
                                                        how="outer")
    rate, _ = mlp.frames(extra=extra)
    upcoming = int(rate["season"].max())
    # denoised target: replace the actual home-run part by the expected one (seasons with xHR)
    d = rate[["season", "mlbam_id", "target_ip"]].merge(x, on=["season", "mlbam_id"],
                                                        how="left")
    shift = ((d["xhr_runs"] - d["hr_runs"]) / d["target_ip"].where(d["target_ip"] > 0) * 9)
    rate["y_x"] = rate["y"] + shift.fillna(0.0).to_numpy()
    base = mlp.features("rate", extra=mlp.PRODUCTION_EXTRA)
    xin = ["xhr700_1", "xhr700_3", "xhr_bf3"]
    spec = {"xhr_target": ("y_x", base), "xhr_input": ("y", [*base, *xin]),
            "xhr_both": ("y_x", [*base, *xin])}
    targets = [t for t in range(FIRST_TARGET, upcoming + 1) if t not in core.SHORTENED]
    prod = mlp.load_rate_all().rename(columns={"ml_runs9": "pred"})
    saved = pickle.load(open(OUT, "rb")) if OUT.exists() else {}  # noqa: SIM115
    m = rate["y"].notna() & (rate["vol"] > 0)
    q = rate[m & (rate["vol"] >= 30)]
    print(f"target sd (30+ IP): actual {q['y'].std():.3f}, denoised {q['y_x'].std():.3f}; "
          f"corr {q['y'].corr(q['y_x']):.3f}", flush=True)
    for name in names:
        if name in saved:
            continue
        ycol, feats = spec[name]
        train = rate[(rate["season"] >= mlp.FIRST_TRAIN["rate"]) & m].assign(y=lambda r,
                                                                                 c=ycol: r[c])
        print(f"Fitting {name} (target {ycol}, {len(feats)} inputs)", flush=True)
        new = core.walk_forward(train, rate, feats, targets, centered=True,
                                early_stopping=False)
        saved[name] = pd.concat([prod[prod["season"] < FIRST_TARGET], new], ignore_index=True)
        with open(OUT, "wb") as fh:
            pickle.dump(saved, fh)
    report(rate, {"production": prod, **{n: saved[n] for n in names}})


if __name__ == "__main__":
    main()
