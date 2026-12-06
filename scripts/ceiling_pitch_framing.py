"""Ceiling check: does framing measured per pitch explain the frontier pitcher rate model's error
better than the team-level framing inputs (bucco.models.ml.framing, tied 2026-12-03)?
(docs/R&D/staff_effect.md, "Framing attribution".)

Mechanism: a pitcher's past strikeouts and walks include the framing he received; if his
catchers change, his rate should move by the change times how many of his pitches are close
calls. The team-level inputs average framing over a team's catchers and ignore who caught him and
how many borderline takes he gets.

Per pitch (Statcast 2015-26, regular season, taken pitches only: ball, blocked ball, called
strike): p, the season's called-strike rate in its cell (0.2 ft across, a tenth of the batter's
zone height, count, batter side, as scripts/catcher_calling.py); d, the season's value of a
called strike over a ball in that count (pitcher's side, from delta_run_exp). Borderline:
0.1 <= p <= 0.9. Per borderline take, framing = (strike - p) * d runs.

* catcher skill, per season: his framing per borderline take, shrunk by SHRINK takes of 0;
* recv9 (pitcher-season): framing on his borderline takes per 9 innings, all sources (catcher,
  umpire, the pitcher's own command and deception);
* cat9: the same with each take valued at its catcher's season skill instead: the part
  attributed to his catchers;
* expo9: his borderline takes per 9 innings.

Inputs for target season t (seasons t-1 to t-3, weighted 3:2:1 by innings): past_recv9,
past_cat9, expo9; fut9, his upcoming catchers' skill (Opening Day team's roster catchers, their
t-1 and t-2 borderline takes pooled and shrunk, weighted by catching innings) times expo9;
delta9 = fut9 - past_cat9. Oracle (not an input; the ceiling of knowing exactly): cat9 in t.

Target: the rate model's walk-forward residual (runs above average per 9, actual minus
predicted, both centered by season, weighted by innings), targets 2017-26 without 2020. Each
input set is fitted by innings-weighted least squares on the other target seasons and scored on
the held-out one.

    uv run python scripts/ceiling_pitch_framing.py [--rebuild]
"""

from __future__ import annotations

import argparse

import duckdb
import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR, DUCKDB_PATH
from bucco.models.ml import framing
from bucco.models.ml import pitchers as mlp

PITCHES = "data/cache/savant/pitches/*.parquet"
OUT = CACHE_DIR / "derived" / "pitch_framing_pairs.parquet"
SHRINK = 1500.0
TARGETS = [2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026]
WEIGHTS = {1: 3.0, 2: 2.0, 3: 1.0}

SQL = f"""
with p as (
  select game_year as season, pitcher, fielder_2 as catcher, stand, balls, strikes,
         (description = 'called_strike')::int as s, -delta_run_exp as rv,
         round(plate_x / 0.2) as xb,
         round((plate_z - sz_bot) / nullif(sz_top - sz_bot, 0) * 10) as zb
  from '{PITCHES}'
  where game_type = 'R' and description in ('ball', 'blocked_ball', 'called_strike')
    and plate_x is not null and plate_z is not null and balls <= 3 and strikes <= 2),
c as (select *, avg(s) over (partition by season, xb, zb, balls, strikes, stand) as p from p),
v as (select season, balls, strikes,
             avg(case when s = 1 then rv end) - avg(case when s = 0 then rv end) as d
      from c group by all)
select season, pitcher, catcher, count(*) as n, sum((s - p) * d) as fr
from c join v using (season, balls, strikes)
where p between 0.1 and 0.9 and catcher is not null
group by all
"""


def pairs(rebuild: bool) -> pd.DataFrame:
    """season, pitcher, catcher, n (borderline takes), fr (framing runs on them)."""
    if OUT.exists() and not rebuild:
        return pd.read_parquet(OUT)
    x = duckdb.sql(SQL).df()
    x.to_parquet(OUT)
    return x


def lagged(d: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """season (target), mlbam_id, cols: 3:2:1 weights times innings over the three seasons
    before."""
    rows = [d.assign(season=d["season"] + k, w=d["ip"] * w) for k, w in WEIGHTS.items()]
    r = pd.concat(rows)
    r = r.assign(**{c: r[c] * r["w"] for c in cols})
    g = r.groupby(["season", "mlbam_id"])[[*cols, "w"]].sum()
    return g[cols].div(g["w"].where(g["w"] > 0), axis=0).reset_index()


def wls(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    xs = np.c_[np.ones(len(x)), x] * np.sqrt(w)[:, None]
    return np.linalg.lstsq(xs, y * np.sqrt(w), rcond=None)[0]


def wcorr(a, b, w) -> float:
    c = np.cov(a, b, aweights=w)
    return c[0, 1] / np.sqrt(c[0, 0] * c[1, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    pc = pairs(a.rebuild)

    cat = pc.groupby(["season", "catcher"])[["n", "fr"]].sum()
    cat["skill"] = cat["fr"] / (cat["n"] + SHRINK)
    raw = (cat["fr"] / cat["n"])[cat["n"] >= 2000]
    print("Catcher framing per borderline take (catchers with 2,000+), sd by season, runs x1000:")
    print((raw.groupby("season").std() * 1000).round(2).to_dict())
    pc = pc.merge(cat["skill"].reset_index(), on=["season", "catcher"])
    pc["cat"] = pc["skill"] * pc["n"]

    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        ip = con.sql("select season, mlbam_id, outs / 3 as ip from marts.player_pitching_seasons "
                     "where outs > 0").df()
    ps = pc.groupby(["season", "pitcher"])[["n", "fr", "cat"]].sum().reset_index() \
        .rename(columns={"pitcher": "mlbam_id"}).merge(ip, on=["season", "mlbam_id"])
    ps = ps[ps["ip"] >= 1]
    ps["recv9"] = ps["fr"] / ps["ip"] * 9
    ps["cat9"] = ps["cat"] / ps["ip"] * 9
    ps["expo9"] = ps["n"] / ps["ip"] * 9
    print("\nPitcher-seasons with 50+ IP, sd (runs per 9): recv9 "
          f"{ps.loc[ps['ip'] >= 50, 'recv9'].std():.3f}, cat9 "
          f"{ps.loc[ps['ip'] >= 50, 'cat9'].std():.3f}; corr(recv9, cat9) "
          f"{ps.loc[ps['ip'] >= 50, ['recv9', 'cat9']].corr().iloc[0, 1]:.2f}")
    # does recv9 net of catchers persist (pitcher's own skill)?
    ps["own9"] = ps["recv9"] - ps["cat9"]
    nx = ps.merge(ps.assign(season=ps["season"] - 1), on=["season", "mlbam_id"],
                  suffixes=("", "_n"))
    nx = nx[(nx["ip"] >= 50) & (nx["ip_n"] >= 50)]
    print("Year-to-year corr (50+ IP both): "
          + ", ".join(f"{c} {nx[c].corr(nx[c + '_n']):.2f}"
                      for c in ("recv9", "cat9", "own9", "expo9")))

    past = lagged(ps, ["recv9", "cat9", "expo9", "own9"]).rename(
        columns={"recv9": "past_recv9", "cat9": "past_cat9", "own9": "past_own9"})

    # upcoming catchers
    _, caught, _, od, rosters = framing._load(DUCKDB_PATH)
    inn = caught.groupby(["season", "mlbam_id"])["innings"].sum()
    cn = cat[["n", "fr"]].reset_index().rename(columns={"catcher": "mlbam_id"}) \
        .set_index(["season", "mlbam_id"])
    r = rosters[["season", "team_id", "mlbam_id"]].drop_duplicates().copy()
    n = fr = w = 0.0
    for k in (1, 2):
        idx = pd.MultiIndex.from_arrays([r["season"] - k, r["mlbam_id"]])
        n = n + cn["n"].reindex(idx).fillna(0).to_numpy()
        fr = fr + cn["fr"].reindex(idx).fillna(0).to_numpy()
        w = w + inn.reindex(idx).fillna(0).to_numpy()
    r["skill"], r["w"] = fr / (n + SHRINK), w
    r = r[r["w"] > 0]
    team = r.groupby(["season", "team_id"]).apply(
        lambda g: np.average(g["skill"], weights=g["w"]), include_groups=False
    ).rename("team_skill").reset_index()
    up = od.merge(team, left_on=["season", "od_team_id"], right_on=["season", "team_id"])

    rate, _ = mlp.frames()
    pred = mlp.load_rate_all()
    x = rate[rate["y"].notna() & (rate["vol"] > 0) & rate["season"].isin(TARGETS)][
        ["season", "mlbam_id", "y", "vol"]].merge(pred, on=["season", "mlbam_id"])
    for c in ("y", "ml_runs9"):
        x[c] = x[c] - (x[c] * x["vol"]).groupby(x["season"]).transform("sum") \
            / x["vol"].groupby(x["season"]).transform("sum")
    x["res"] = x["y"] - x["ml_runs9"]
    x = x.merge(past, on=["season", "mlbam_id"], how="left") \
        .merge(up[["season", "mlbam_id", "team_skill"]], on=["season", "mlbam_id"], how="left") \
        .merge(framing.features(), on=["season", "mlbam_id"], how="left") \
        .merge(ps[["season", "mlbam_id", "cat9"]].rename(columns={"cat9": "oracle_cat9"}),
               on=["season", "mlbam_id"], how="left")
    x["fut9"] = x["team_skill"] * x["expo9"]
    x["delta9"] = x["fut9"] - x["past_cat9"]
    x["has"] = x["past_cat9"].notna()
    print(f"\n{len(x)} pitcher-seasons ({x['vol'].sum():.0f} IP); with pitch-level history "
          f"{x['has'].sum()} ({x.loc[x['has'], 'vol'].sum():.0f} IP)")
    x = x.fillna({c: 0.0 for c in ["past_recv9", "past_cat9", "past_own9", "expo9", "fut9",
                                   "delta9", "team_skill", "oracle_cat9", *framing.FEATURES]})

    cols = ["past_recv9", "past_cat9", "past_own9", "expo9", "fut9", "delta9",
            *framing.FEATURES, "oracle_cat9"]
    h = x[x["has"]]
    print("\nIP-weighted corr with the residual (pitchers with history):")
    print({c: round(wcorr(h[c], h["res"], h["vol"]), 3) for c in cols})

    sets = {
        "team-level (fr_team9, fr_past9, fr_delta9)": list(framing.FEATURES),
        "pitch-level past (past_recv9, past_cat9)": ["past_recv9", "past_cat9"],
        "pitch-level change (fut9, past_cat9, delta9)": ["fut9", "past_cat9", "delta9"],
        "pitch-level all": ["past_recv9", "past_cat9", "past_own9", "expo9", "fut9", "delta9"],
        "pitch-level all + team-level": ["past_recv9", "past_cat9", "past_own9", "expo9",
                                         "fut9", "delta9", *framing.FEATURES],
        "oracle: this season's catcher framing": ["oracle_cat9"],
    }
    groups = {"everyone": x["season"] > 0, "with history": x["has"],
              "50+ IP": x["vol"] >= 50}

    def rmse(e, m):
        return np.sqrt(np.average(e[m] ** 2, weights=x.loc[m, "vol"]))

    base = {g: rmse(x["res"], m) for g, m in groups.items()}
    rows = {"none: frontier residual RMSE (runs per 9)": base}
    for name, cs in sets.items():
        pred_ = pd.Series(0.0, x.index)
        for t in TARGETS:
            tr, te = x["season"] != t, x["season"] == t
            b = wls(x.loc[tr, cs].to_numpy(), x.loc[tr, "res"].to_numpy(),
                    x.loc[tr, "vol"].to_numpy())
            pred_[te] = np.c_[np.ones(te.sum()), x.loc[te, cs]] @ b
        e = x["res"] - pred_
        rows[name] = {g: rmse(e, m) / base[g] - 1 for g, m in groups.items()}
        full = wls(x[cs].to_numpy(), x["res"].to_numpy(), x["vol"].to_numpy())
        print(f"  {name}: coefficients {dict(zip(cs, np.round(full[1:], 3), strict=True))}")
    t = pd.DataFrame(rows).T
    print("\nRate residual, held-out season (change against none):")
    print(t.iloc[:1].round(4).to_string())
    print(t.iloc[1:].map("{:+.2%}".format).to_string())


if __name__ == "__main__":
    main()
