"""Putting a player projection on our WAR scale: league constants, defense and park fit.

* `prior_league`: the league constants (runs per win, replacement level, wOBA weights) of the
  season before each row's target season, the last one known before Opening Day.
* Defense: a hitter's Def starts as his positional adjustment (his last three MLB seasons weighted
  POS_WEIGHTS by PA: bucco.models.ml.projections); `apply_external_def` replaces it with the mean
  of Steamer's and ZiPS's projected Def per PA where they have one, and `apply_fielding_rates`
  then replaces the fielding part with our own projection from Statcast fielding run value
  (player_inputs.statcast_fielding_rates); `apply_drs_blend` takes half of a non-catcher's
  fielding from Defensive Runs Saved (player_inputs.drs_fielding_rates). See
  docs/R&D/fielding.md. `apply_play_outfield` (candidate) takes the outfield part from the
  play-level measure (player_inputs.play_fielding_rates; docs/R&D/fielding_play_model.md).
* Park fit (shown on the outlook, not in the forecast): how a batter's event mix suits a team's
  park (`batter_profiles`, `park_runs_per_pa`).

These came from our Marcel projections (retired; docs/R&D/marcel.md, tag pre-cleanup).
"""

from __future__ import annotations

import pandas as pd

POS_WEIGHTS = (5.0, 4.0, 3.0)       # last season, two seasons ago, three seasons ago
REG_PA = 1200.0                     # weighted PA of league-average event rates in a profile


def prior_league(frame: pd.DataFrame, league: pd.DataFrame) -> pd.DataFrame:
    """League constants of the season before each row's target season."""
    cols = ["season", "runs_per_win", "batting_replacement_runs_per_pa",
            "pitching_replacement_runs_per_ip", "sp_replacement_runs_per_ip",
            "rp_replacement_runs_per_ip", "runs_per_pa", "era"]
    prior = league[cols].assign(season=league["season"] + 1)
    return frame[["season"]].merge(prior, on="season", how="left")


def apply_external_def(batters: pd.DataFrame, def_rates: pd.DataFrame,
                       league: pd.DataFrame) -> pd.DataFrame:
    """Replace each batter's Def rate (positional adjustment only: the history has no fielding
    runs) with an outside projection's Def per PA (fielding + positional), where one exists.

    def_rates: season, mlbam_id, def_rate (Def runs per PA, e.g. the mean of Steamer's and
    ZiPS's for that season). The difference from the positional rate is credited as fielding
    (fld_runs) and added to Def and WAR at the runs per win of the season before. Batters with
    no outside rate keep their positional Def and get no fielding runs. A batter with no MLB
    positional history (`has_position` false) has no positional rate to split it from, so his
    fld_runs are left unknown and the lineup optimizer reads his position from the whole Def, as
    it does for an outside projection's players with no MLB games."""
    out = batters.copy()
    rate = out[["season", "mlbam_id"]].merge(
        def_rates[["season", "mlbam_id", "def_rate"]], on=["season", "mlbam_id"],
        how="left")["def_rate"].to_numpy()
    pa = out["pa"].astype(float)
    pos_rate = (out["def_runs"] / pa.where(pa > 0)).fillna(0.0)
    fld = (pd.Series(rate, index=out.index) - pos_rate).fillna(0.0) * pa
    rpw = prior_league(out, league)["runs_per_win"].to_numpy()
    out["fld_runs"] = fld
    if "has_position" in out:
        out["fld_runs"] = fld.where(out["has_position"].astype(bool))
    out["def_runs"] = out["def_runs"] + fld
    out["war"] = out["war"] + fld / rpw
    return out


def apply_fielding_rates(batters: pd.DataFrame, rates: pd.DataFrame,
                         league: pd.DataFrame) -> pd.DataFrame:
    """Replace each batter's fielding runs (fld_runs: none, or borrowed by apply_external_def)
    with fld_rate x PA where `rates` (season, mlbam_id, fld_rate: fielding runs per PA) has one,
    moving Def and WAR by the difference at the runs per win of the season before. Batters with
    no rate, or no MLB positional history to add fielding to, keep what they had."""
    out = batters.copy()
    rate = out[["season", "mlbam_id"]].merge(rates[["season", "mlbam_id", "fld_rate"]],
                                             on=["season", "mlbam_id"], how="left")["fld_rate"]
    rate = pd.Series(rate.to_numpy(), index=out.index)
    if "has_position" in out:
        rate = rate.where(out["has_position"].astype(bool))
    use = rate.notna()
    old = out["fld_runs"].fillna(0.0).astype(float)
    new = rate * out["pa"].astype(float)
    rpw = prior_league(out, league)["runs_per_win"].to_numpy()
    change = (new - old).where(use, 0.0)
    out["fld_runs"] = out["fld_runs"].where(~use, new)
    out["def_runs"] = out["def_runs"] + change
    out["war"] = out["war"] + change / rpw
    return out


def apply_drs_blend(batters: pd.DataFrame, rates: pd.DataFrame, league: pd.DataFrame,
                    weight: float) -> pd.DataFrame:
    """Blend each non-catcher's fielding runs with his Defensive Runs Saved projection:
    (1 - weight) x fld_runs + weight x drs_rate x PA, moving Def and WAR by the difference at the
    runs per win of the season before. `rates`: season, mlbam_id, drs_rate (runs per PA),
    is_catcher. Catchers, batters with no fielding runs (no MLB positional history) and batters
    with no DRS history keep what they had."""
    out = batters.copy()
    r = out[["season", "mlbam_id"]].merge(rates[["season", "mlbam_id", "drs_rate", "is_catcher"]],
                                          on=["season", "mlbam_id"], how="left")
    r.index = out.index
    use = r["drs_rate"].notna() & ~r["is_catcher"].fillna(False).astype(bool) \
        & out["fld_runs"].notna()
    old = out["fld_runs"].fillna(0.0).astype(float)
    new = (1.0 - weight) * old + weight * r["drs_rate"] * out["pa"].astype(float)
    rpw = prior_league(out, league)["runs_per_win"].to_numpy()
    change = (new - old).where(use, 0.0)
    out["fld_runs"] = out["fld_runs"].where(~use, new)
    out["def_runs"] = out["def_runs"] + change
    out["war"] = out["war"] + change / rpw
    return out


def apply_play_outfield(batters: pd.DataFrame, rates: pd.DataFrame,
                        league: pd.DataFrame) -> pd.DataFrame:
    """Take the outfield part of each non-catcher's fielding from the play-level measure:
    (1 - of_share) x fld_runs + of_share x play_rate x PA, moving Def and WAR by the difference
    at the runs per win of the season before. `rates`: season, mlbam_id, play_rate (runs per
    PA), of_share (his share of fielding chances in the outfield), is_catcher. Catchers, batters
    with no fielding runs and batters with no play history keep what they had."""
    out = batters.copy()
    r = out[["season", "mlbam_id"]].merge(
        rates[["season", "mlbam_id", "play_rate", "of_share", "is_catcher"]],
        on=["season", "mlbam_id"], how="left")
    r.index = out.index
    use = r["play_rate"].notna() & ~r["is_catcher"].fillna(False).astype(bool) \
        & out["fld_runs"].notna()
    old = out["fld_runs"].fillna(0.0).astype(float)
    s = r["of_share"].fillna(0.0)
    new = (1.0 - s) * old + s * r["play_rate"] * out["pa"].astype(float)
    rpw = prior_league(out, league)["runs_per_win"].to_numpy()
    change = (new - old).where(use, 0.0)
    out["fld_runs"] = out["fld_runs"].where(~use, new)
    out["def_runs"] = out["def_runs"] + change
    out["war"] = out["war"] + change / rpw
    return out


# ---- park fit: how a batter's profile suits his team's park ------------------------------
# Events whose rates a park changes, with the league_seasons column of their wOBA weight (runs
# above an out, times the wOBA scale) and of their league rate per PA.
PARK_EVENTS = {"singles": ("w_single", "singles_rate"), "doubles": ("w_double", "doubles_rate"),
               "triples": ("w_triple", "triples_rate"), "hr": ("w_hr", "hr_rate"),
               "ubb": ("w_ubb", "ubb_rate"), "hbp": ("w_hbp", "hbp_rate")}


def batter_profiles(frame: pd.DataFrame, league: pd.DataFrame, reg_pa: float = REG_PA,
                    weights: tuple[float, ...] = POS_WEIGHTS) -> pd.DataFrame:
    """Each batter's event rates per PA (singles, doubles, triples, home runs, unintentional
    walks, hit by pitch) and left-side share: his last three seasons weighted 5/4/3 by PA, with
    reg_pa of league-average rates (of the season before the target) mixed in. Rates are as
    played (the event mix matters here, not the level)."""
    f = frame[~frame["is_pitcher"].fillna(False).astype(bool)].reset_index(drop=True)
    lg = f[["season"]].merge(league.assign(season=league["season"] + 1), on="season", how="left")
    w_pa = sum(w * f[f"y{k}_pa"] for k, w in enumerate(weights, start=1)).astype(float)
    out = pd.DataFrame({"season": f["season"], "mlbam_id": f["mlbam_id"]})
    for event, (_, rate) in PARK_EVENTS.items():
        def count(k: int, event: str = event) -> pd.Series:
            if event == "ubb":
                return f[f"y{k}_bb"] - f[f"y{k}_ibb"]
            return f[f"y{k}_{event}"]
        n = sum(w * count(k) for k, w in enumerate(weights, start=1)).astype(float)
        out[f"rate_{event}"] = (n + reg_pa * lg[rate].to_numpy()) / (w_pa + reg_pa)
    side_w = sum(w * f[f"y{k}_pa"].where(f[f"y{k}_left_share"].notna(), 0)
                 for k, w in enumerate(weights, start=1)).astype(float)
    side = sum(w * f[f"y{k}_pa"] * f[f"y{k}_left_share"].fillna(0)
               for k, w in enumerate(weights, start=1)).astype(float)
    bats_side = f["bats"].map({"L": 1.0, "R": 0.0}).fillna(0.5) if "bats" in f else 0.5
    out["left_share"] = (side / side_w.where(side_w > 0)).fillna(bats_side)
    return out


def park_runs_per_pa(rows: pd.DataFrame, profiles: pd.DataFrame, team_parks: pd.DataFrame,
                     league: pd.DataFrame) -> pd.Series:
    """Runs per PA a batter's profile gains (+) or loses (-) from his team's park, at half the
    park factor (half his games at home), using his side mix. rows: season, mlbam_id, team_id.
    team_parks: season, team_id, side, pf_<event> (the factors to use for that season); a team
    missing there is neutral. Run values are the wOBA weights over the wOBA scale (runs above
    an out) of the season before."""
    keys = ["season", "mlbam_id"]
    r = rows[keys + ["team_id"]].merge(profiles, on=keys, how="left")
    lg = r[["season"]].merge(league.assign(season=league["season"] + 1), on="season", how="left")
    left = r.merge(team_parks[team_parks["side"] == "L"], on=["season", "team_id"], how="left")
    right = r.merge(team_parks[team_parks["side"] == "R"], on=["season", "team_id"], how="left")
    share = r["left_share"].fillna(0.5)
    runs = pd.Series(0.0, index=r.index)
    for event, (weight, _) in PARK_EVENTS.items():
        pf = (share * left[f"pf_{event}"] + (1 - share) * right[f"pf_{event}"]).fillna(1.0)
        value = lg[weight] / lg["woba_scale"]
        runs += r[f"rate_{event}"].fillna(0.0) * (pf - 1.0) / 2.0 * value.fillna(0.0)
    return pd.Series(runs.to_numpy(), index=rows.index)
