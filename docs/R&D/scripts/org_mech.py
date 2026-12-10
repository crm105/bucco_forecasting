"""Which part of a team's actual WAR does minor-league hitting depth (org_hit) predict?

Per team-season, batting and pitching separately, actual WAR (marts.player_team_seasons) is split:
  od_rate    Opening Day 40-man players: actual playing time x (actual rate - projected rate)
             [organization quality; split <=25 / 26+ for young players]
  od_time    Opening Day 40-man players: (actual - projected playing time) x projected rate
  callup     players from the team's own minor-league depth (marts.organization_depth), not on
             its Opening Day 40-man: their actual WAR with the team
  acquired   everyone else not on its Opening Day 40-man (trades, waivers, free agents): WAR
             [trade capital]
Projections: the frontier's Opening Day projections (PA / IP and WAR before the optimizers).
Each part centered by season; regressed on org_hit (z), season-clustered t.
"""
import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm

from bucco.config import DUCKDB_PATH
from bucco.models.ml.projections import load_ml_data
from bucco.models.player_inputs import preseason_rosters

S = "/private/tmp/claude-501/s/056509297388/scratchpad"
YOUNG = 25


def parts(kind, proj, pt_col, act, ros, org):
    """Team-season parts for one kind (batter / pitcher)."""
    r = ros[ros["player_type"] == kind][["season", "team_id", "mlbam_id"]].drop_duplicates()
    o = org[org["player_type"] == kind][["season", "team_id", "mlbam_id"]].drop_duplicates()
    p = proj[proj[pt_col] > 0].copy()
    p["r_proj"] = p["war"] / p[pt_col]
    p = p[["season", "team_id", "mlbam_id", pt_col, "r_proj", "age"]].rename(
        columns={pt_col: "pt_proj"}).drop_duplicates(["season", "team_id", "mlbam_id"])
    a = act.copy()
    od = r.merge(p, on=["season", "team_id", "mlbam_id"], how="left").merge(
        a, on=["season", "team_id", "mlbam_id"], how="left")
    od[["playing_time", "war", "pt_proj"]] = od[["playing_time", "war", "pt_proj"]].fillna(0.0)
    od["r_proj"] = od["r_proj"].fillna(0.0)
    od["r_act"] = np.where(od["playing_time"] > 0, od["war"] / od["playing_time"].where(
        od["playing_time"] > 0), 0.0)
    od["rate"] = od["playing_time"] * (od["r_act"] - od["r_proj"])
    od["time"] = (od["playing_time"] - od["pt_proj"]) * od["r_proj"]
    # the same rate gap weighted by projected time (no in-season selection); players with too
    # little actual time to have a rate count 0
    has = od["playing_time"] >= (100 if kind == "batter" else 20)
    od["rate_pw"] = np.where(has, od["pt_proj"] * (od["r_act"] - od["r_proj"]), 0.0)
    od["rate_aw"] = np.where(has, od["rate"], 0.0)
    od["young"] = od["age"] <= YOUNG
    g = od.groupby(["season", "team_id"])
    out = pd.DataFrame({
        "od_rate": g["rate"].sum(),
        "od_rate_young": od[od["young"]].groupby(["season", "team_id"])["rate"].sum(),
        "od_rate_old": od[~od["young"]].groupby(["season", "team_id"])["rate"].sum(),
        "od_time": g["time"].sum(),
        "od_rate_pw": g["rate_pw"].sum(),
        "od_rate_aw": g["rate_aw"].sum(),
        "od_old_pw": od[~od["young"]].groupby(["season", "team_id"])["rate_pw"].sum(),
        "od_old_aw": od[~od["young"]].groupby(["season", "team_id"])["rate_aw"].sum(),
        "young_share": od[od["young"]].groupby(["season", "team_id"])["pt_proj"].sum()
        / g["pt_proj"].sum(),
    })
    off = a.merge(r.assign(on=True), on=["season", "team_id", "mlbam_id"], how="left")
    off = off[off["on"].isna()].drop(columns="on")
    off = off.merge(o.assign(own=True), on=["season", "team_id", "mlbam_id"], how="left")
    off["own"] = off["own"].fillna(False).astype(bool)
    out["callup"] = off[off["own"]].groupby(["season", "team_id"])["war"].sum()
    out["acquired"] = off[~off["own"]].groupby(["season", "team_id"])["war"].sum()
    out["acquired_pt"] = off[~off["own"]].groupby(["season", "team_id"])["playing_time"].sum()
    return out.fillna({"od_old_pw": 0, "od_old_aw": 0, "od_rate_young": 0, "od_rate_old": 0, "callup": 0, "acquired": 0,
                       "acquired_pt": 0, "young_share": 0})


def reg(y, cols, x, cluster):
    f = sm.OLS(y, sm.add_constant(x[cols])).fit(cov_type="cluster", cov_kwds={"groups": cluster})
    return f


def main():
    d = load_ml_data(0)
    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    act = con.sql("select season, team_id, mlbam_id, part, playing_time, war "
                  "from marts.player_team_seasons").df()
    org = con.sql("select season, team_id, mlbam_id, player_type "
                  "from marts.organization_depth").df()
    ros = preseason_rosters("mlb")
    x = pd.read_parquet(f"{S}/depth_resid.parquet")[["season", "team_id", "resid", "org_hit"]]
    x = x.dropna(subset=["org_hit"])

    frames = {}
    for kind, part, proj, pt in (("batter", "batting", d.batters, "pa"),
                                 ("pitcher", "pitching", d.pitchers, "ip")):
        a = act[act["part"] == part].groupby(["season", "team_id", "mlbam_id"], as_index=False)[
            ["playing_time", "war"]].sum()
        frames[part] = parts(kind, proj, pt, a, ros, org).add_prefix(part[:3] + "_")
    y = x.merge(pd.concat(frames.values(), axis=1).reset_index(), on=["season", "team_id"])
    cols = [c for c in y.columns if c.startswith(("bat_", "pit_"))]
    for c in cols:
        y[c] = y[c] - y.groupby("season")[c].transform("mean")
    y["z"] = (y["org_hit"] - y["org_hit"].mean()) / y["org_hit"].std()

    print(f"{len(y)} team-seasons (2012-26 without 2020 and 2021)\n")
    print("Team WAR part per sd of org_hit (season-clustered t); sd of the part:")
    rows = []
    for c in cols:
        if c.endswith(("young_share", "acquired_pt")):
            continue
        f = reg(y[c], ["z"], y, y["season"])
        rows.append({"part": c, "WAR per sd": f.params["z"], "t": f.tvalues["z"],
                     "sd of part": y[c].std()})
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    for c in ("bat_acquired_pt", "pit_acquired_pt", "bat_young_share", "pit_young_share"):
        f = reg(y[c], ["z"], y, y["season"])
        print(f"{c:18s} per sd of org_hit {f.params['z']:+.3f} (t {f.tvalues['z']:+.2f}), "
              f"mean {y[c].mean() + 0:.3f}")

    print("\nResidual wins on org_hit, adding controls one at a time:")
    base = reg(y["resid"], ["z"], y, y["season"])
    print(f"  org_hit alone                       {base.params['z']:+.2f} (t {base.tvalues['z']:+.2f})")
    for label, ctrl in (("+ acquired WAR (bat, pit)", ["bat_acquired", "pit_acquired"]),
                        ("+ call-up WAR (bat, pit)", ["bat_callup", "pit_callup"]),
                        ("+ young share of projected time", ["bat_young_share", "pit_young_share"]),
                        ("+ OD young rate outperformance", ["bat_od_rate_young", "pit_od_rate_young"]),
                        ("+ OD older rate outperformance", ["bat_od_rate_old", "pit_od_rate_old"])):
        f = reg(y["resid"], ["z", *ctrl], y, y["season"])
        print(f"  {label:35s} {f.params['z']:+.2f} (t {f.tvalues['z']:+.2f})")

    # by era for the main parts
    print("\nBy era, WAR per sd of org_hit:")
    for lo, hi in ((2012, 2018), (2019, 2026)):
        m = (y["season"] >= lo) & (y["season"] <= hi)
        out = []
        for c in ("bat_od_rate", "pit_od_rate", "bat_acquired", "pit_acquired", "resid"):
            f = reg(y.loc[m, c], ["z"], y[m], y.loc[m, "season"])
            out.append(f"{c} {f.params['z']:+.2f} (t {f.tvalues['z']:+.1f})")
        print(f"  {lo}-{hi}: " + ", ".join(out))
    y.to_parquet(f"{S}/org_mech.parquet")


if __name__ == "__main__":
    main()
