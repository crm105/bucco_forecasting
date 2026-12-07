"""What kind of injuries a player has had: optional inputs of the injured-list model.

From intermediate.int__il_stints (one row per injured-list placement, with the injury's body
group, severe and traumatic flags parsed from the transaction text), for each player and target
season t:

* ih_{group}_d1 / _d3: regular-season injured-list days in each body group (GROUPS) in season
  t - 1 and over t - 3 .. t - 1 (each day once per group);
* ih_repeat4: the most episodes in any one body group starting in t - 4 .. t - 1 (placements
  of a season that end at the same activation are one episode);
* ih_severe2: any severe episode (surgery, a tear, Tommy John, a fracture or stress reaction) in
  t - 2 .. t - 1;
* ih_since_ucl: seasons since the last Tommy John or other UCL surgery named (missing if none
  since 2009);
* ih_traumatic4: share of t - 4 .. t - 1 injured-list days in traumatic episodes: a contusion,
  bruise, laceration, concussion or fracture other than a stress fracture, or a hand, arm,
  elbow, head or leg-joint placement within HBP_DAYS after he was hit by a pitch (MLB pitches
  from 2015); missing with no days;
* ih_od_{group}, ih_od_severe, ih_od_traumatic: the episode he is in on Opening Day of t
  (placed that spring, or the season before and activated during t, and not activated by the
  roster snapshot), which od_il_60 / od_il_short in the
  base inputs record only as a list length.

Nothing from after Opening Day of t is used: the Opening Day episode needs only that he was not
activated by then. See docs/R&D/injury_inputs.md.
"""

from __future__ import annotations

import duckdb
import pandas as pd

from bucco.config import DUCKDB_PATH
from bucco.extract.savant_pitches import PITCHES_DIR

GROUPS = ("elbow", "shoulder", "arm", "hand", "core", "leg_soft", "leg_joint", "head")
HBP_DAYS = 3
HBP_GROUPS = ("hand", "arm", "elbow", "head", "leg_joint")   # where a pitch can do it
KEY = ["mlbam_id", "season", "episode_end"]
FEATURES = ([f"ih_{g}_d{k}" for g in GROUPS for k in (1, 3)]
            + ["ih_repeat4", "ih_severe2", "ih_since_ucl", "ih_traumatic4"]
            + [f"ih_od_{g}" for g in GROUPS] + ["ih_od_severe", "ih_od_traumatic"])
_UCL = r"tommy john|(?:\bucl\b|ulnar collateral).*(?:surgery|reconstruct|repair)" \
       r"|(?:surgery|reconstruct|repair).*(?:\bucl\b|ulnar collateral)"


def hit_by_pitch(pitches=PITCHES_DIR) -> pd.DataFrame:
    """mlbam_id, game_date of every MLB hit-by-pitch in the saved pitches (batter hit)."""
    files = sorted(pitches.glob("season=*.parquet"))
    if not files:
        return pd.DataFrame({"mlbam_id": pd.Series(dtype="int64"),
                             "game_date": pd.Series(dtype="datetime64[ns]")})
    glob = str(pitches / "season=*.parquet")
    return duckdb.sql(f"select distinct batter::bigint as mlbam_id, "
                      f"game_date::date as game_date from read_parquet('{glob}') "
                      f"where events = 'hit_by_pitch'").df()


def load(path=DUCKDB_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """(stints from int__il_stints, Opening Day by season: the preseason roster snapshot)."""
    with duckdb.connect(str(path), read_only=True) as con:
        stints = con.sql("select season, mlbam_id, placed_on, start_day, end_day, episode_end, "
                         "clip_start, clip_end, injury, body_group, severe, traumatic_text "
                         "from intermediate.int__il_stints").df()
        od = con.sql("select season, max(snapshot_date) as od "
                     "from marts.player_preseason_status group by season").df()
    return stints, od.set_index("season")["od"].pipe(pd.to_datetime)


def episodes(stints: pd.DataFrame, hbp: pd.DataFrame) -> pd.DataFrame:
    """One row per episode (KEY: placements of a season that end at the same activation):
    placed_on and start_day of its first placement, body_group of the first placement that
    names one (else "other"), severe, ucl surgery, hbp (in HBP_GROUPS, beginning HBP_DAYS or
    fewer days after he was hit by a pitch) and traumatic (the text's flag, or hbp)."""
    s = stints.copy()
    for c in ("placed_on", "start_day", "end_day", "episode_end"):
        s[c] = pd.to_datetime(s[c])
    s["ucl"] = s["injury"].fillna("").str.lower().str.contains(_UCL, regex=True)
    s["named"] = s["body_group"] != "other"
    s = s.sort_values([*KEY, "start_day"])
    g = s.groupby(KEY, sort=False)
    first = g.head(1).set_index(KEY)
    named = s[s["named"]].groupby(KEY)["body_group"].first()
    e = first[["placed_on", "start_day"]].assign(
        body_group=named.reindex(first.index).fillna("other").to_numpy(),
        severe=g["severe"].any().to_numpy(), traumatic=g["traumatic_text"].any().to_numpy(),
        ucl=g["ucl"].any().to_numpy()).reset_index()
    if len(hbp):
        h = hbp.assign(game_date=pd.to_datetime(hbp["game_date"]))
        m = e[["mlbam_id", "start_day", "body_group"]].reset_index().merge(h, on="mlbam_id")
        lag = (m["start_day"] - m["game_date"]).dt.days
        hit = set(m.loc[(lag >= 0) & (lag <= HBP_DAYS) & m["body_group"].isin(HBP_GROUPS),
                        "index"])
        e["hbp"] = e.index.isin(hit)
        e["traumatic"] = e["traumatic"] | e["hbp"]
    else:
        e["hbp"] = False
    return e


def season_days(stints: pd.DataFrame, eps: pd.DataFrame) -> pd.DataFrame:
    """season, mlbam_id, body_group, traumatic, days: regular-season injured-list days by the
    episode's group and traumatic flag (each day once per group and flag)."""
    s = stints[["season", "mlbam_id", "episode_end", "clip_start", "clip_end"]].copy()
    s["episode_end"] = pd.to_datetime(s["episode_end"])
    s = s.merge(eps[[*KEY, "body_group", "traumatic"]], on=KEY)
    s = s[pd.to_datetime(s["clip_end"]) >= pd.to_datetime(s["clip_start"])]
    return duckdb.sql("""
        with d as (
            select season, mlbam_id, body_group, traumatic,
                   unnest(generate_series(clip_start::date, clip_end::date, interval 1 day)) as day
            from s)
        select season, mlbam_id, body_group, traumatic, count(distinct day)::double as days
        from d group by all""").df()


def build(stints: pd.DataFrame, od: pd.Series, hbp: pd.DataFrame,
          targets) -> pd.DataFrame:
    """season (target), mlbam_id and FEATURES for every player with an injured-list placement
    before Opening Day of a target season; players without one have no row (their inputs are
    zero, see `features`)."""
    eps = episodes(stints, hbp)
    days = season_days(stints, eps)
    out = []
    for t in targets:
        od_t = od.get(t, pd.Timestamp(f"{t}-03-28"))
        d = days[(days["season"] < t) & (days["season"] >= t - 4)]
        f = pd.DataFrame(index=pd.Index(sorted(set(eps.loc[eps["placed_on"] <= od_t,
                                                             "mlbam_id"])), name="mlbam_id"))
        for g in GROUPS:
            x = d[d["body_group"] == g]
            f[f"ih_{g}_d1"] = x[x["season"] == t - 1].groupby("mlbam_id")["days"].sum()
            f[f"ih_{g}_d3"] = x[x["season"] >= t - 3].groupby("mlbam_id")["days"].sum()
        e4 = eps[(eps["season"] < t) & (eps["season"] >= t - 4) & (eps["body_group"] != "other")]
        f["ih_repeat4"] = e4.groupby(["mlbam_id", "body_group"]).size().groupby("mlbam_id").max()
        e2 = eps[(eps["season"] < t) & (eps["season"] >= t - 2)]
        f["ih_severe2"] = e2.groupby("mlbam_id")["severe"].any().astype(float)
        ucl = eps[eps["ucl"] & (eps["placed_on"] <= od_t)].groupby("mlbam_id")["season"].max()
        f["ih_since_ucl"] = (t - ucl).astype(float)
        tot = d.groupby("mlbam_id")["days"].sum()
        f["ih_traumatic4"] = d[d["traumatic"]].groupby("mlbam_id")["days"].sum() \
            .reindex(tot.index).fillna(0.0) / tot.where(tot > 0)
        on = eps[(eps["placed_on"] <= od_t) & (eps["episode_end"] > od_t)
                 & ((eps["season"] == t)
                    | ((eps["season"] == t - 1) & (eps["episode_end"].dt.year == t)))]
        on = on.sort_values("placed_on").groupby("mlbam_id").last()
        for g in GROUPS:
            f[f"ih_od_{g}"] = (on["body_group"] == g).astype(float)
        f["ih_od_severe"] = on["severe"].astype(float)
        f["ih_od_traumatic"] = on["traumatic"].astype(float)
        fill = [c for c in FEATURES if c not in ("ih_since_ucl", "ih_traumatic4")]
        f[fill] = f[fill].fillna(0.0)
        out.append(f.reset_index().assign(season=t))
    return pd.concat(out, ignore_index=True)[["season", "mlbam_id", *FEATURES]]


def features(path=DUCKDB_PATH, pitches=PITCHES_DIR) -> pd.DataFrame:
    """season (target), mlbam_id and FEATURES for every target season from 2010 to the
    upcoming one; merge left and fill: zero for the counts, missing for ih_since_ucl and
    ih_traumatic4 (as `with_defaults` does)."""
    stints, od = load(path)
    targets = range(2010, int(od.index.max()) + 1)
    return build(stints, od, hit_by_pitch(pitches), targets)


def with_defaults(rows: pd.DataFrame) -> pd.DataFrame:
    """rows (merged with `features`) with zero for players with no injured-list history."""
    fill = [c for c in FEATURES if c not in ("ih_since_ucl", "ih_traumatic4")]
    return rows.fillna({c: 0.0 for c in fill})
