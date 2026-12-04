"""Catcher game-calling: catcher effects on pitch value with framing, throwing and fielding taken
out, their reliability, and whether they explain team pitching error (docs/R&D/staff_effect.md).

Pitch value, from the pitcher's side, per season (Statcast pitches, regular season):
* not baserunning: delta_run_exp (count-aware run expectancy) averaged over pitches with the same
  count and outcome (ball, strike, foul, or the plate appearance's event), so steals, pickoffs,
  wild pitches and passed balls (catcher throwing and blocking) average out.
* not fielding: a ball in play is valued from its expected wOBA (its count's mean plus b times
  its xwOBA's difference from the count's mean), not its result.
* not framing: a taken pitch (ball, called strike, blocked ball, ball four and strike three
  included) is valued at the mean of taken pitches in its cell: location (0.2 ft across, a tenth
  of the batter's zone height), count and batter side. Receiving and the umpire drop out.
* batter-adjusted: less the batter's season mean per pitch, shrunk (BATTER_K pitches).
What is left of the catcher is what he asks for and where (pitch type, sequence, location) and how
hitters respond: calling.

Catcher effects ("with or without you"): per season, value ~ pitcher + catcher-on-a-team,
weighted by pitches (sparse least squares). A team's pitchers throw almost only to its catchers,
so the level of a team's catchers can't be told from its pitchers' quality: only differences
between catchers of one team (a regular against his backups, on the same pitchers) are
identified, so effects are centered within each team-season. Reliability: split halves (odd and
even games) and next season (the same catcher, any team); the true spread is the halves'
covariance.

A team-level calling value needs a catcher's portable skill: his mean centered effect in other
seasons, shrunk (n0 pitches, from the true spread). Team-season calling runs (each catcher's skill
times pitches caught, centered by season) against the frontier's team pitching error with actual
innings (eval_staff_team.py) and its carryover to next season.

Reported for v (framing out) and raw (framing in, a check: framing is a known skill).

    uv run python scripts/catcher_calling.py [--rebuild]
"""

from __future__ import annotations

import argparse
import logging

import duckdb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr

from bucco.config import CACHE_DIR, DUCKDB_PATH

PITCHES = "data/cache/savant/pitches/*.parquet"
OUT = CACHE_DIR / "derived" / "catcher_calling"
BATTER_K = 300.0          # pitches of shrinkage for the batter adjustment
MIN_PITCHES = 1000        # catchers shown in reliability (per half or season)
RUNS_PER_WIN = 10.0
TAKEN = ("ball", "called_strike", "blocked_ball")
log = logging.getLogger(__name__)

PITCH_SQL = f"""
with p as (
  select game_year as season, game_pk, at_bat_number, pitch_number, pitcher, batter,
         fielder_2 as catcher, stand, balls, strikes, description, events,
         estimated_woba_using_speedangle as xwoba, -delta_run_exp as rv,
         case when inning_topbot = 'Top' then home_team else away_team end as fld_team,
         round(plate_x / 0.2) as xb,
         round((plate_z - sz_bot) / nullif(sz_top - sz_bot, 0) * 10) as zb
  from '{PITCHES}'
  where game_type = 'R' and game_year <> 2020 and balls <= 3 and strikes <= 2
    and description not in ('automatic_ball', 'automatic_strike', 'pitchout')
)
select *, sum(rv) over (partition by season, game_pk, at_bat_number order by pitch_number
                        rows between current row and unbounded following) as rv_to_go,
       max(pitch_number) over (partition by season, game_pk, at_bat_number) = pitch_number
         as last_pitch
from p
"""


def pitch_values() -> pd.DataFrame:
    """One row per pitch: season, game_pk, pitcher, batter, catcher, fld_team, v (calling value,
    batter-adjusted), raw (the same with taken pitches at their actual value: framing in)."""
    log.info("Reading pitches")
    x = duckdb.sql(PITCH_SQL).df()
    x = x[x["rv"].notna() & x["catcher"].notna()].copy()
    out = []
    for season, s in x.groupby("season"):
        s = s.copy()
        end = s["last_pitch"] & s["events"].notna()
        cls = np.select([s["description"].isin(["ball", "blocked_ball"]),
                         s["description"].str.startswith("foul")
                         | (s["description"] == "bunt_foul_tip")],
                        ["ball", "foul"], "strike")
        # delta_run_exp is count-aware: a pitch's value is the mean of its count and outcome
        s["outcome"] = np.where(end, s["events"].astype(str), cls)
        key = ["balls", "strikes", "outcome"]
        val = s.groupby(key)["rv"].transform("mean").to_numpy().copy()
        # balls in play from expected wOBA, around their count's mean
        bip = end & (s["description"] == "hit_into_play") & s["xwoba"].notna()
        b = np.polyfit(s.loc[bip, "xwoba"], s.loc[bip, "rv"], 1)[0]
        g = s.loc[bip].groupby(["balls", "strikes"])
        base = g["rv"].transform("mean") + b * (s.loc[bip, "xwoba"]
                                                - g["xwoba"].transform("mean"))
        val[bip.to_numpy()] = base.to_numpy()
        s["raw"] = val
        # framing out: taken pitches at their cell's mean
        taken = s["description"].isin(TAKEN) & s["xb"].notna() & s["zb"].notna()
        cell = ["xb", "zb", "balls", "strikes", "stand"]
        s["v"] = np.where(taken, s.loc[taken].groupby(cell)["raw"].transform("mean")
                          .reindex(s.index).to_numpy(), s["raw"])
        s = s[np.isfinite(s["v"]) & np.isfinite(s["raw"])]
        for col in ("v", "raw"):         # batter adjustment
            g = s.groupby("batter")[col]
            s[col] = s[col] - g.transform("sum") / (g.transform("size") + BATTER_K) \
                - s[col].mean()
        out.append(s[["season", "game_pk", "pitcher", "batter", "catcher", "fld_team", "v",
                      "raw"]])
        log.info("%s: %d pitches", season, len(s))
    return pd.concat(out, ignore_index=True)


def within(s: pd.DataFrame, col: str) -> pd.DataFrame:
    """catcher, fld_team, n (pitches), effect (per pitch, centered within the team, weighted by
    pitches): value ~ pitcher + catcher-on-team over the pitches `s`."""
    s = s.assign(unit=s["catcher"].astype(str) + "_" + s["fld_team"])
    cells = s.groupby(["pitcher", "unit", "catcher", "fld_team"]).agg(
        n=(col, "size"), val=(col, "sum")).reset_index()
    pc, uc = cells["pitcher"].astype("category"), cells["unit"].astype("category")
    pi, ui = pc.cat.codes.to_numpy(), uc.cat.codes.to_numpy()
    npit, m = pi.max() + 1, len(cells)
    w = np.sqrt(cells["n"].to_numpy())
    x = sp.csr_matrix((np.r_[w, w], (np.r_[np.arange(m), np.arange(m)], np.r_[pi, npit + ui])),
                      shape=(m, npit + ui.max() + 1))
    beta = lsqr(x, cells["val"].to_numpy() / cells["n"].to_numpy() * w, damp=1e-4, atol=1e-10,
                btol=1e-10, iter_lim=50000)[0]
    u = cells.groupby(["unit", "catcher", "fld_team"])["n"].sum().reset_index()
    u["effect"] = pd.Series(beta[npit:], index=uc.cat.categories).reindex(u["unit"]).to_numpy()
    mean = (u["effect"] * u["n"]).groupby(u["fld_team"]).transform("sum") \
        / u["n"].groupby(u["fld_team"]).transform("sum")
    u["effect"] -= mean
    return u.drop(columns="unit")


def by_season(p: pd.DataFrame, col: str, half: int | None = None) -> pd.DataFrame:
    """season, catcher, fld_team, n, effect (`within` per season; `half`: odd or even games)."""
    if half is not None:
        p = p[p["game_pk"] % 2 == half]
    return pd.concat([within(s, col).assign(season=season)
                      for season, s in p.groupby("season")], ignore_index=True)


def wcorr(a, b, w) -> float:
    a, b = a - np.average(a, weights=w), b - np.average(b, weights=w)
    return float(np.average(a * b, weights=w)
                 / np.sqrt(np.average(a * a, weights=w) * np.average(b * b, weights=w)))


def reliability(p: pd.DataFrame, col: str) -> tuple[pd.DataFrame, float]:
    """Print split-half and next-season reliability; return (full-season effects, n0)."""
    h = by_season(p, col, 0).merge(by_season(p, col, 1),
                                   on=["season", "catcher", "fld_team"], suffixes=("_0", "_1"))
    h = h[(h["n_0"] >= MIN_PITCHES) & (h["n_1"] >= MIN_PITCHES)]
    w = np.minimum(h["n_0"], h["n_1"])
    cov = np.average((h["effect_0"] - np.average(h["effect_0"], weights=w))
                     * (h["effect_1"] - np.average(h["effect_1"], weights=w)), weights=w)
    tau2 = max(cov, 1e-12)
    n0 = p[col].var() / tau2
    full = by_season(p, col)
    f = full[full["n"] >= 2 * MIN_PITCHES]
    g = f.assign(we=f["effect"] * f["n"]).groupby(["season", "catcher"]).agg(
        we=("we", "sum"), n=("n", "sum")).reset_index()
    g["e"] = g["we"] / g["n"]
    y = g.merge(g.assign(season=g["season"] + 1 + (g["season"] == 2019)),
                on=["season", "catcher"], suffixes=("", "_p"))
    print(f"  {col}: split-half corr {wcorr(h['effect_0'], h['effect_1'], w):+.2f} "
          f"({len(h)} catcher-team-seasons); true sd {np.sqrt(tau2) * 1e4:.1f} runs per 10,000 "
          f"pitches; n0 {n0:,.0f} pitches; next-season corr "
          f"{wcorr(y['e'], y['e_p'], np.minimum(y['n'], y['n_p'])):+.2f} ({len(y)})")
    return full, n0


def team_error() -> pd.DataFrame:
    """season, team_id, err: the frontier's team pitching error with actual innings, in wins,
    centered by season (eval_staff_team.py)."""
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        act = con.sql("select season, team_id, mlbam_id, playing_time as ip, runs "
                      "from marts.player_team_seasons where part = 'pitching' "
                      "and playing_time > 0 and season between 2015 and 2026 "
                      "and season <> 2020").df()
    r = pd.read_parquet(CACHE_DIR / "derived" / "arsenal_experiment" / "frontier_rate.parquet")
    x = act.merge(r.drop_duplicates(["season", "mlbam_id"]), on=["season", "mlbam_id"],
                  how="left")
    x["proj"] = x["ip"] * x["ml_runs9"].fillna(0.0) / 9
    t = x.groupby(["season", "team_id"])[["proj", "runs"]].sum().reset_index()
    e = (t["runs"] - t["proj"]) / RUNS_PER_WIN
    t["err"] = e - e.groupby(t["season"]).transform("mean")
    return t[["season", "team_id", "err"]]


def team_link(full: pd.DataFrame, p: pd.DataFrame, n0: float) -> None:
    """Team-season calling runs from catchers' skill in other seasons, against team pitching
    error and its carryover."""
    caught = p.groupby(["season", "fld_team", "catcher"]).size().rename("caught").reset_index()
    rows = []
    for season in sorted(p["season"].unique()):
        o = full[full["season"] != season]
        o = o.assign(we=o["effect"] * o["n"]).groupby("catcher").agg(we=("we", "sum"),
                                                                    n=("n", "sum"))
        skill = o["we"] / (o["n"] + n0)
        c = caught[caught["season"] == season]
        rows.append(c.assign(calling=c["catcher"].map(skill).fillna(0.0) * c["caught"])
                    .groupby(["season", "fld_team"])["calling"].sum().reset_index())
    t = pd.concat(rows, ignore_index=True)
    t["calling"] = (t["calling"] - t.groupby("season")["calling"].transform("mean")) \
        / RUNS_PER_WIN
    m = t.merge(team_ids(), on=["season", "fld_team"]).merge(team_error(),
                                                             on=["season", "team_id"])
    b = float((m["err"] * m["calling"]).sum() / (m["calling"] ** 2).sum())
    print(f"  {len(m)} team-seasons: calling sd {m['calling'].std():.2f} wins; corr with team "
          f"error {np.corrcoef(m['err'], m['calling'])[0, 1]:+.2f} (b {b:+.2f}); team error RMSE "
          f"{np.sqrt((m['err'] ** 2).mean()):.3f}, less calling "
          f"{np.sqrt(((m['err'] - m['calling']) ** 2).mean()):.3f}")
    lag = m.assign(season=m["season"] + 1 + (m["season"] == 2019))[
        ["season", "team_id", "err", "calling"]]
    q = m.merge(lag, on=["season", "team_id"], suffixes=("", "_p"))
    r0 = np.corrcoef(q["err"], q["err_p"])[0, 1]
    r1 = np.corrcoef(q["err"] - b * q["calling"], q["err_p"] - b * q["calling_p"])[0, 1]
    print(f"  team error next-season corr {r0:+.2f}; with calling (b) taken out of both "
          f"{r1:+.2f} ({len(q)})")


def team_ids() -> pd.DataFrame:
    """season, fld_team (Statcast abbreviation), team_id: matched by the pitchers each team
    used."""
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        pts = con.sql("select season, team_id, mlbam_id, playing_time as ip "
                      "from marts.player_team_seasons where part = 'pitching'").df()
    sc = duckdb.sql(f"select game_year as season, pitcher as mlbam_id, "
                    f"case when inning_topbot = 'Top' then home_team else away_team end "
                    f"as fld_team, count(*) n from '{PITCHES}' where game_type = 'R' "
                    f"group by all").df()
    m = sc.merge(pts, on=["season", "mlbam_id"])
    best = m.groupby(["season", "fld_team", "team_id"])["n"].sum().reset_index() \
        .sort_values("n").drop_duplicates(["season", "fld_team"], keep="last")
    return best[["season", "fld_team", "team_id"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    path = OUT / "pitch_values.parquet"
    if args.rebuild or not path.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        pitch_values().to_parquet(path)
    p = pd.read_parquet(path)
    print(f"{len(p):,} pitches, {p['season'].min()}-{p['season'].max()} without 2020")
    print("1. Catcher effects within teams: reliability")
    fits = {col: reliability(p, col) for col in ("raw", "v")}
    for col, label in (("v", "calling (framing out)"), ("raw", "framing in, for scale")):
        print(f"2. Team link, {label}")
        team_link(*fits[col][:1], p, fits[col][1])


if __name__ == "__main__":
    main()
