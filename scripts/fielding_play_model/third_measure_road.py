"""Third fielding measure: does the play-level homebrew projection add to Statcast + DRS?

Outcome neither measure defines: each fielding team-season's runs saved on balls in play
(non-HR, non-bunt): 0.8 x (league non-out rate x BIP - team non-outs), errors as non-outs.
Projections: each measure's 3:2:1 rate per PA (preseason), times the player's actual PA with
the team (oracle playing time, as in the DRS study), non-catchers only.
"""

import duckdb
import numpy as np
import pandas as pd

from bucco.config import CACHE_DIR, DUCKDB_PATH
from bucco.models.player_inputs import drs_fielding_rates, statcast_fielding_rates

PITCHES_DIR = CACHE_DIR / "savant" / "pitches"
PLAYS_PATH = CACHE_DIR / "derived" / "fielding_plays.parquet"     # written by plays.py

PLAYS, PITCHES = PLAYS_PATH, PITCHES_DIR
OUTS = {"field_out", "force_out", "grounded_into_double_play", "double_play", "sac_fly",
        "fielders_choice_out", "fielders_choice", "sac_fly_double_play", "triple_play"}
NOT = {"single", "double", "triple", "field_error"}
SEASONS = [s for s in range(2017, 2027) if s != 2020]

with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
    pa = con.sql("select season, mlbam_id, pa from marts.player_batting_seasons "
                 "where not is_pitcher and pa > 0").df()
    pts = con.sql("select season, mlbam_id, team_id, playing_time as pa_team "
                  "from marts.player_team_seasons where part = 'batting'").df()
    teams = con.sql("select team_id, team_abbr, aliases from seeds.teams").df()

# ---- outcome ---------------------------------------------------------------------
abbr = {}
for r in teams.itertuples():
    abbr[r.team_abbr] = r.team_id
    for a in str(r.aliases).split("|"):
        if a and a != "nan":
            abbr[a] = r.team_id
rows = []
for s in range(2016, 2027):
    d = pd.read_parquet(PITCHES / f"season={s}.parquet",
                        columns=["type", "events", "des", "home_team", "away_team", "inning_topbot"])
    d = d[(d["type"] == "X") & d["events"].isin(OUTS | NOT)
          & ~d["des"].str.contains("bunt", case=False, na=False)]
    d = d[d["inning_topbot"] == "Bot"]                    # fielding team is the visitor
    fld = d["away_team"].to_numpy()
    g = pd.DataFrame({"team": fld, "non_out": d["events"].isin(NOT)}).groupby("team")["non_out"] \
        .agg(["sum", "count"])
    rate = g["sum"].sum() / g["count"].sum()
    g["saved"] = 0.8 * (rate * g["count"] - g["sum"])
    g = g.reset_index()
    g["team_id"] = g["team"].map(abbr)
    rows.append(g.assign(season=s))
out = pd.concat(rows)
assert out["team_id"].notna().all(), out[out["team_id"].isna()]["team"].unique()

# ---- player projections (runs per PA) ---------------------------------------------
S = statcast_fielding_rates().rename(columns={"fld_rate": "S"})
D = drs_fielding_rates()
pl = pd.read_parquet(PLAYS)
pl = pl[~pl["home"]]                                    # road plays only
hb = pl.groupby(["season", "mlbam_id"], as_index=False)["credit"].sum()
hb = hb.merge(pa, on=["season", "mlbam_id"])
hb["runs"] = 0.8 * 2 * hb["credit"]


def homebrew(k):
    parts = [hb.assign(season=hb["season"] + i, r=w * hb["runs"], p=w * hb["pa"])
             for i, w in enumerate((3, 2, 1), 1)]
    t = pd.concat(parts).groupby(["season", "mlbam_id"], as_index=False)[["r", "p"]].sum()
    return t.assign(H=t["r"] / (t["p"] + k))[["season", "mlbam_id", "H"]]


P = pts[pts["season"].isin(SEASONS)].merge(S, on=["season", "mlbam_id"], how="left") \
    .merge(D, on=["season", "mlbam_id"], how="left")
P = P[~P["is_catcher"].fillna(False).astype(bool)]
results = {}
for k in (1000, 2000, 4000):
    Q = P.merge(homebrew(k), on=["season", "mlbam_id"], how="left").fillna(
        {"S": 0.0, "drs_rate": 0.0, "H": 0.0})
    # put H on Statcast's player-level scale (its raw runs spread ~2x Savant's)
    has = Q[(Q["S"] != 0) & (Q["H"] != 0)]
    Q["Hs"] = Q["H"] * has["S"].std() / has["H"].std()
    for m in ("S", "drs_rate", "Hs"):
        Q[m + "_runs"] = Q[m] * Q["pa_team"]
    T = Q.groupby(["season", "team_id"], as_index=False)[["S_runs", "drs_rate_runs", "Hs_runs"]] \
        .sum().merge(out[["season", "team_id", "saved"]], on=["season", "team_id"])
    T = T.rename(columns={"S_runs": "S", "drs_rate_runs": "D", "Hs_runs": "H"})
    results[k] = T

T = results[2000]
cands = {"Statcast": {"S": 1}, "DRS": {"D": 1}, "Homebrew": {"H": 1},
         "Production: S+D half each": {"S": .5, "D": .5},
         "S+D+H thirds": {"S": 1 / 3, "D": 1 / 3, "H": 1 / 3},
         "S .4 D .4 H .2": {"S": .4, "D": .4, "H": .2},
         "S .25 D .25 H .5": {"S": .25, "D": .25, "H": .5},
         "D+H half each": {"D": .5, "H": .5}}


def corr_by_season(T, w):
    x = sum(c * T[m] for m, c in w.items())
    x = x - x.groupby(T["season"]).transform("mean")
    y = T["saved"] - T["saved"].groupby(T["season"]).transform("mean")
    per = pd.DataFrame({"x": x, "y": y, "s": T["season"]}).groupby("s").apply(
        lambda g: g["x"].corr(g["y"]), include_groups=False)
    return np.corrcoef(x, y)[0, 1], per


print(f"{len(T)} team-seasons, {SEASONS[0]}-{SEASONS[-1]} without 2020; homebrew ballast 2,000 PA")
print(f"{'projection':<28} pooled  by season")
base_per = corr_by_season(T, cands["Production: S+D half each"])[1]
for name, w in cands.items():
    r, per = corr_by_season(T, w)
    diff = per - base_per
    rng = np.random.default_rng(0)
    boot = [diff.sample(len(diff), replace=True, random_state=rng.integers(1e9)).mean()
            for _ in range(2000)]
    lo, hi = np.percentile(boot, [5, 95])
    print(f"{name:<28} {r:6.3f}  {' '.join(f'{v:+.2f}' for v in per)}   "
          f"vs prod {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] better in {(diff > 0).sum()}/{len(diff)}")
print("\nhomebrew ballast sensitivity (pooled corr, S+D+H thirds / H alone):")
for k, Tk in results.items():
    print(f"  {k:>5}: {corr_by_season(Tk, cands['S+D+H thirds'])[0]:.3f} / "
          f"{corr_by_season(Tk, {'H': 1})[0]:.3f}")
print("\nprojection correlations (team level):")
print(T[["S", "D", "H"]].corr().round(2).to_string())


# ---- control for park/positioning persistence: the team's own previous-season outcome -----
prev = out[["season", "team_id", "saved"]].assign(season=out["season"] + 1)
prev = prev.rename(columns={"saved": "prev"})
prev.loc[prev["season"] == 2021, "season"] = -1          # 2020 is short; use 2019 for 2021
p19 = out[out["season"] == 2019][["team_id", "saved"]].rename(columns={"saved": "prev"})
prev = pd.concat([prev[prev["season"] > 0], p19.assign(season=2021)])
T2 = T.merge(prev, on=["season", "team_id"])
print(f"\nControlling for the team's previous-season runs saved on BIP ({len(T2)} team-seasons):")
print(f"  corr(outcome, previous season) = {T2['saved'].corr(T2['prev']):.2f}")


def resid(v, T2):
    X = np.column_stack([np.ones(len(T2)), T2["prev"], pd.get_dummies(T2["season"]).to_numpy(float)])
    b, *_ = np.linalg.lstsq(X, v, rcond=None)
    return v - X @ b


y = resid(T2["saved"].to_numpy(float), T2)
base = None
for name, w in cands.items():
    x = resid(sum(c * T2[m] for m, c in w.items()).to_numpy(float), T2)
    per = pd.DataFrame({"x": x, "y": y, "s": T2["season"]}).groupby("s").apply(
        lambda g: g["x"].corr(g["y"]), include_groups=False)
    if base is None:
        base = None
    if name.startswith("Production"):
        base = per
    print(f"  {name:<28} partial corr {np.corrcoef(x, y)[0, 1]:.3f}   "
          + " ".join(f"{v:+.2f}" for v in per))
