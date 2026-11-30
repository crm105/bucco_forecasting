"""Reconciled playing time: the learned models decide who plays, where and how much; this layer
only makes each team add up and credits value where players are predicted to play.

The lineup and staff optimizers decide playing time by maximizing team runs, as a perfectly
rational manager would. The learned models predict what teams actually do, and predict it
better: hitter PA, pitcher innings and where hitters play (docs/R&D/ml_playing_time.md,
docs/R&D/positions.md). Here nothing is re-decided.

Hitters (`reconcile_team`): each hitter's PA (his learned PA, or his drawn capacity in an injury
simulation, at most his cap) are split over positions by his predicted shares
(`position_shares`: the positions table the optimizer reads, which holds the learned shares with
`ml_positions`). At each position, PA beyond the team's slot (lineup_optimizer.SLOT_PA: 640 at C,
700 elsewhere) are taken from everyone there in proportion, then given back at positions with
room (`spill_over`: first his other predicted positions, then DH, which anyone can play); a
shortfall goes to replacement level. Without the spill, 380-530 PA a team were cut at full
positions while about 1,000 went to replacement level elsewhere. Value per PA at position q: offense rate + replacement credit + (positional adjustment at
q + his fielding) / 700. His fielding is his projected Def at his main position less that
position's adjustment, carried to every position he is predicted to play (players teams move keep
their fielding relative to the new position's average; see docs/R&D/positions.md), with the
optimizer's catcher assumptions: a non-catcher behind the plate fields at PART_TIME_CATCHER_FLD,
and a catcher elsewhere at CATCHER_AS_1B_FLD (his catching value does not carry). DH: the DH
adjustment, no fielding.

Pitchers (`reconcile_staff`): each pitcher's innings are split into the rotation and the bullpen
by his projected starts times the league's innings per start (IP_PER_START, ROTATION_IP over a
season of starts), the rest in relief. Each pool is scaled down to its total if over
(ROTATION_IP, BULLPEN_IP), and the innings cut go to the other pool where it has room (only
pitchers who can start join the rotation); a shortfall goes to replacement level. Value per inning: his rate plus
the pool's replacement level plus the staff optimizer's role adjustment (a pitcher loses
start_penalty x (1 - start share) starting and gains start_penalty x start share relieving).

Both return the optimizers' formats, so the injury simulation, leverage and the reports work
unchanged. See docs/R&D/reconcile.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bucco.models import lineup_optimizer as lo
from bucco.models import staff_optimizer as so
from bucco.models.base import GAMES
from bucco.models.depth_chart import POSITION_ADJ_RUNS, SLOT_PA

POSITIONS = lo.POSITIONS
SHARES = [f"share_{q}" for q in POSITIONS]
# Shares under this are dropped and the rest rescaled, so a player is not split onto (or spilled
# onto) positions the position model only gives a sliver to (0: keep every share).
MIN_SHARE = 0.0
IP_PER_START = so.ROTATION_IP / GAMES


def position_shares(players: pd.DataFrame, positions: pd.DataFrame,
                    min_share: float | None = None) -> pd.DataFrame:
    """share_<position> for each row of `players` (lineup_optimizer.player_inputs rows: mlbam_id,
    natives), from `positions` (mlbam_id, position, games: one season's table, as the optimizer
    reads it). A player with no games there gets equal shares over his `natives`. Shares under
    `min_share` (default MIN_SHARE) are dropped and the rest rescaled; his largest always stays."""
    g = positions[positions["position"].isin(POSITIONS)].pivot_table(
        index="mlbam_id", columns="position", values="games", aggfunc="sum", fill_value=0.0
    ).reindex(columns=list(POSITIONS), fill_value=0.0)
    g = g[g.sum(axis=1) > 0]
    share = g.div(g.sum(axis=1), axis=0)
    out = share.reindex(players["mlbam_id"].to_numpy()).to_numpy(dtype=float, copy=True)
    for i, natives in enumerate(players["natives"]):
        if np.isnan(out[i]).any():
            natives = [q for q in (natives or ()) if q in POSITIONS] or ["DH"]
            out[i] = [1.0 / len(natives) if q in natives else 0.0 for q in POSITIONS]
    cut = MIN_SHARE if min_share is None else min_share
    if cut > 0:
        keep = (out >= cut) | (out == out.max(axis=1, keepdims=True))
        out = np.where(keep, out, 0.0)
        out = out / out.sum(axis=1, keepdims=True)
    return pd.DataFrame(out, columns=SHARES, index=players.index)


def defense_by_position(players: pd.DataFrame) -> np.ndarray:
    """(players, positions) defensive runs per 700 PA at each position (see the module notes):
    def700 is taken to be at his anchor (no anchor: DH only, no fielding)."""
    adj = np.array([POSITION_ADJ_RUNS[q] for q in POSITIONS])
    anchor = players["anchor"].to_numpy()
    def700 = players["def700"].astype(float).to_numpy()
    fld = np.array([d - POSITION_ADJ_RUNS[a] if isinstance(a, str) else 0.0
                    for d, a in zip(def700, anchor, strict=True)])
    out = adj[None, :] + fld[:, None]
    c, dh = POSITIONS.index("C"), POSITIONS.index("DH")
    is_c = anchor == "C"
    out[~is_c, c] = adj[c] + lo.PART_TIME_CATCHER_FLD
    field = [k for k, q in enumerate(POSITIONS) if q not in ("C", "DH")]
    out[np.ix_(is_c, field)] = adj[field][None, :] + lo.CATCHER_AS_1B_FLD
    out[:, dh] = adj[dh]
    return out


def fill_slots(want: np.ndarray, slots: np.ndarray) -> np.ndarray:
    """`want` (players, positions) PA with every position over its slot scaled down to it, in
    proportion."""
    e = want.copy()
    total = e.sum(axis=0)
    over = total > slots
    e[:, over] *= slots[over] / total[over]
    return e


SPILL_PASSES = 3
DH = POSITIONS.index("DH")


def spill_over(e: np.ndarray, pa: np.ndarray, shares: np.ndarray, slots: np.ndarray,
               passes: int = SPILL_PASSES) -> np.ndarray:
    """Give the PA a full position took from a player back to him at positions with room:
    first those he is predicted to play, in proportion to his shares there, then DH (anyone can
    DH); each position's room is shared in proportion to what is asked of it. What finds no room
    goes unplayed (his team has no place for it)."""
    e = e.copy()
    for _ in range(passes):
        cut = pa - e.sum(axis=1)
        room = slots - e.sum(axis=0)
        if not (cut > 1e-6).any() or not (room > 1e-6).any():
            break
        w = shares * (room > 1e-6)[None, :]
        none = w.sum(axis=1) <= 0
        w[none, DH] = 1.0 if room[DH] > 1e-6 else 0.0
        tot = w.sum(axis=1, keepdims=True)
        ask = np.where(tot > 0, cut[:, None] * w / np.where(tot > 0, tot, 1.0), 0.0)
        ask[cut <= 1e-6] = 0.0
        e += fill_slots(ask, np.maximum(room, 0.0))
    return e


def _tiers(p: pd.DataFrame) -> list[np.ndarray]:
    """Row masks in the order they are given playing time: everyone, or, with a `depth` column
    (load_marcel_data(org_depth=True)), the 40-man and then minor-league depth, which only gets
    the room the 40-man leaves."""
    if "depth" not in p:
        return [np.ones(len(p), dtype=bool)]
    depth = p["depth"].fillna(False).astype(bool).to_numpy()
    return [~depth, depth]


def reconcile_team(players: pd.DataFrame, rep_runs: float, runs_per_win: float,
                   slot_pa=SLOT_PA, spill: bool = True) -> pd.DataFrame:
    """One team's PA and WAR by player and position (see the module notes). players:
    lineup_optimizer.player_inputs rows (mlbam_id, player_name, proj_pa, o_rate, def700, anchor)
    with SHARES (`position_shares`) and optionally pa_cap. Returns mlbam_id, player_name,
    position, pa, war, with replacement level as mlbam_id -1 (0 WAR). `spill`: PA a full
    position takes from a player move to his other positions with room, then DH
    (`spill_over`)."""
    p = players.reset_index(drop=True)
    pa = p["proj_pa"].astype(float).to_numpy()
    if "pa_cap" in p:
        pa = np.minimum(pa, p["pa_cap"].astype(float).fillna(np.inf).to_numpy())
    pa = np.maximum(pa, 0.0)
    shares = p[SHARES].to_numpy(dtype=float)
    slots = np.array([slot_pa[q] for q in POSITIONS], dtype=float)
    e = np.zeros_like(shares)
    for tier in _tiers(p):                  # the 40-man first, then minor-league depth
        room = np.maximum(slots - e.sum(axis=0), 0.0)
        t = fill_slots(pa[tier, None] * shares[tier], room)
        if spill:
            t = spill_over(t, pa[tier], shares[tier], room)
        e[tier] = t
    rep_pa = np.maximum(slots - e.sum(axis=0), 0.0)
    value = (p["o_rate"].astype(float).to_numpy()[:, None] + rep_runs
             + defense_by_position(p) / 700.0)
    war = e * value / runs_per_win
    i, k = np.nonzero(e > 1e-6)
    rows = pd.DataFrame({"mlbam_id": p["mlbam_id"].to_numpy()[i],
                         "player_name": p["player_name"].to_numpy()[i],
                         "position": np.array(POSITIONS)[k], "pa": e[i, k], "war": war[i, k]})
    rep = pd.DataFrame({"mlbam_id": -1, "player_name": "replacement level",
                        "position": list(POSITIONS), "pa": rep_pa, "war": 0.0})
    return pd.concat([rows, rep[rep["pa"] > 1e-6]], ignore_index=True)


def reconcile_league(players: pd.DataFrame, positions: pd.DataFrame, rep_runs: float,
                     runs_per_win: float) -> pd.DataFrame:
    """`reconcile_team` for every team (players: player_inputs rows with team_id), with team_id."""
    players = players.join(position_shares(players, positions))
    out = [reconcile_team(g, rep_runs, runs_per_win).assign(team_id=t)
           for t, g in players.groupby("team_id")]
    return pd.concat(out, ignore_index=True)


def rotation_fraction(pitchers: pd.DataFrame) -> np.ndarray:
    """Share of each pitcher's projected innings that come in his starts: projected starts x
    IP_PER_START over projected innings (gs and ip; start_share where gs is missing)."""
    ip = pitchers["ip"].astype(float).to_numpy()
    gs = (pitchers["gs"].astype(float).to_numpy() if "gs" in pitchers
          else np.full(len(pitchers), np.nan))
    frac = np.divide(gs * IP_PER_START, ip, out=np.full(len(ip), np.nan), where=ip > 0)
    if "start_share" in pitchers:
        frac = np.where(np.isnan(frac), pitchers["start_share"].astype(float).to_numpy(), frac)
    return np.clip(np.nan_to_num(frac), 0.0, 1.0)


# Pitcher rule options, scored with reconciled hitters and no injury draws (record RMSE
# 2012-2026; staff optimizer 9.427, no options 9.452; docs/R&D/reconcile.md):
PITCHER_SPILL = True       # cut innings go to the other pool with room: 9.418 (kept)
SWING_FILL = False         # a short rotation filled from its swingmen's relief innings: 9.436
TILT = 0.0                 # innings tilted toward better pitchers (`tilt_innings`): 0.1 gave
                           # 9.412, a noise-sized gain on the seasons it was chosen on


def tilt_innings(ip: np.ndarray, rate: np.ndarray, starter: np.ndarray, tilt: float) -> np.ndarray:
    """Each pitcher's innings times exp(tilt x his runs per 9 above his team's innings-weighted
    mean), rescaled so the team's own total is unchanged, at most MAX_SP_IP (MAX_RP_IP for a
    pitcher who cannot start)."""
    if not tilt or ip.sum() <= 0:
        return ip
    mean = float(np.average(rate, weights=ip))
    out = ip * np.exp(tilt * 9.0 * (rate - mean))
    out *= ip.sum() / out.sum()
    return np.minimum(out, np.where(starter, so.MAX_SP_IP, so.MAX_RP_IP))


def _fill_pools(want: np.ndarray, ip: np.ndarray, can_start: np.ndarray, totals: np.ndarray,
                spill: bool) -> np.ndarray:
    """(pitchers, [SP, RP]) innings: `want` scaled down to `totals`, with the innings cut given to
    the other pool where it has room when `spill` (only pitchers who can start join the
    rotation)."""
    alloc = fill_slots(want, totals)
    if spill:
        cut = ip - alloc.sum(axis=1)
        over = want.sum(axis=0) > totals
        ask = np.zeros_like(alloc)
        if over[0] and not over[1]:
            ask[:, 1] = cut                 # anyone can relieve
        elif over[1] and not over[0]:
            ask[:, 0] = cut * can_start
        alloc += fill_slots(ask, np.maximum(totals - alloc.sum(axis=0), 0.0))
    return alloc


def reconcile_staff(pitchers: pd.DataFrame, rep_sp: float, rep_rp: float, runs_per_win: float,
                    start_penalty: float = 0.0, rotation_ip: float = so.ROTATION_IP,
                    bullpen_ip: float = so.BULLPEN_IP, spill: bool | None = None,
                    swing: bool | None = None, tilt: float | None = None) -> pd.DataFrame:
    """One team's innings and WAR by pitcher and pool (see the module notes). pitchers: mlbam_id,
    player_name, rate (runs above average per inning), base_ip (his innings: learned, or drawn
    capacity), ip and gs (his projection, for the rotation share), start_share, optionally ip_cap.
    Returns mlbam_id, player_name, pool, ip, war, with replacement level as mlbam_id -1."""
    p = pitchers.reset_index(drop=True)
    ip = p["base_ip"].astype(float).to_numpy()
    if "ip_cap" in p:
        ip = np.minimum(ip, p["ip_cap"].astype(float).fillna(np.inf).to_numpy())
    ip = np.maximum(ip, 0.0)
    spill = PITCHER_SPILL if spill is None else spill
    swing = SWING_FILL if swing is None else swing
    tilt = TILT if tilt is None else tilt
    frac = rotation_fraction(p)
    share = (p["start_share"].astype(float).fillna(0.0).to_numpy() if "start_share" in p
             else frac)
    rate = p["rate"].astype(float).to_numpy()
    can_start = share >= so.ROTATION_MIN_SHARE
    ip = tilt_innings(ip, rate, can_start, tilt)
    totals = np.array([rotation_ip, bullpen_ip])
    want = np.c_[ip * frac, ip * (1.0 - frac)]
    alloc = np.zeros_like(want)
    for tier in _tiers(p):                  # the 40-man first, then minor-league depth
        alloc[tier] = _fill_pools(want[tier], ip[tier], can_start[tier],
                                  np.maximum(totals - alloc.sum(axis=0), 0.0), spill)
    if swing:                               # swingmen move from relief into a short rotation
        room = rotation_ip - alloc[:, 0].sum()
        weight = alloc[:, 1] * share * can_start
        if room > 1e-6 and weight.sum() > 0:
            move = np.minimum(alloc[:, 1], room * weight / weight.sum())
            alloc[:, 0] += move
            alloc[:, 1] -= move
    rep_ip = np.maximum(totals - alloc.sum(axis=0), 0.0)
    value = np.c_[rate + rep_sp - start_penalty * (1.0 - share),
                  rate + rep_rp + start_penalty * share]
    war = alloc * value / runs_per_win
    i, k = np.nonzero(alloc > 1e-6)
    pools = np.array(["SP", "RP"])
    rows = pd.DataFrame({"mlbam_id": p["mlbam_id"].to_numpy()[i],
                         "player_name": p["player_name"].to_numpy()[i], "pool": pools[k],
                         "ip": alloc[i, k], "war": war[i, k]})
    rep = pd.DataFrame({"mlbam_id": -1, "player_name": "replacement level", "pool": pools,
                        "ip": rep_ip, "war": 0.0})
    return pd.concat([rows, rep[rep["ip"] > 1e-6]], ignore_index=True)


def reconcile_staffs(pitchers: pd.DataFrame) -> pd.DataFrame:
    """`reconcile_staff` for every team (pitchers as for optimize_staffs: team_id, the season's
    sp_rep_per_ip, rp_rep_per_ip, runs_per_win, optionally start_penalty), with team_id."""
    out = []
    for team_id, g in pitchers.groupby("team_id"):
        first = g.iloc[0]
        pen = float(first["start_penalty"]) if "start_penalty" in g else 0.0
        out.append(reconcile_staff(g, float(first["sp_rep_per_ip"]),
                                   float(first["rp_rep_per_ip"]), float(first["runs_per_win"]),
                                   start_penalty=pen).assign(team_id=team_id))
    return pd.concat(out, ignore_index=True)
