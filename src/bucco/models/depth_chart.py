"""Fixed slot sizes and the pitcher depth chart for a raw list of pitchers.

`SLOT_PA` and `POSITION_ADJ_RUNS` are the lineup optimizer's slot sizes and FanGraphs
positional adjustments. `build_pitcher_depth_chart` shares a team's innings among pitchers
whose own projected innings are not a team budget (a raw projection list): a pitcher is a
starter if he is projected for at least `min_starts` starts (`classify_pitcher_role`). The five
best starters share `starter_ip_share` of the team's innings, the rest of that share goes to the
next starters with a decay, and relievers share what remains with a decay.

The batter depth chart, the ZiPS models and the proportional fill that used to live here were
retired with the models outside production (see the git tag `pre-cleanup`).

Nothing here reads files or the database.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

BATTER_SLOTS = ("C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH")
SLOT_PA = {"C": 640.0, **{s: 700.0 for s in BATTER_SLOTS if s != "C"}}  # FanGraphs
# FanGraphs positional adjustments, runs per 162 games (about 700 PA for a regular).
POSITION_ADJ_RUNS = {"C": 12.5, "1B": -12.5, "2B": 2.5, "3B": 2.5, "SS": 7.5,
                     "LF": -7.5, "CF": 2.5, "RF": -7.5, "DH": -17.5}

MIN_STARTS = 15               # projected starts to be called a starter
ROTATION_SIZE = 5
IP_BUDGET = 1500.0
STARTER_IP_SHARE = 0.57       # real starters throw about 57% of team innings
SP_DECAY = 0.5
RP_DECAY = 0.85
MIN_RP_IP = 20.0              # relievers projected for less than this are not ranked


def _spread_bench(pool: float, capacity: np.ndarray, decay: float) -> np.ndarray:
    """Split `pool` over players in rank order with geometric weights, respecting capacities.

    Weights are decay**0, decay**1, ... A player who would get more than his capacity gets
    exactly his capacity, and the excess is re-split over the rest by the same weights.
    """
    n = len(capacity)
    out = np.zeros(n)
    if n == 0 or pool <= 0:
        return out
    weights = decay ** np.arange(n)
    open_ = capacity > 0
    remaining = pool
    for _ in range(n + 1):
        if remaining <= 1e-9 or not open_.any():
            break
        w = np.where(open_, weights, 0.0)
        want = remaining * w / w.sum()
        room = capacity - out
        give = np.minimum(want, room)
        out += give
        remaining -= give.sum()
        open_ &= out < capacity - 1e-9
    return out


def classify_pitcher_role(projected_starts: Iterable[float] | pd.Series,
                          min_starts: float = MIN_STARTS) -> np.ndarray:
    """"SP" if ZiPS projects at least `min_starts` starts, otherwise "RP".

    On 2023 to 2026 ZiPS files, a cutoff of 15 starts labelled 88% of pitchers who threw 30 or
    more innings correctly, found 92% of real starters and captured 93% of their innings. A
    top-five-by-starts rule captured only 55%, because teams really use about seven starters.
    """
    starts = np.asarray(list(projected_starts), dtype=float)
    return np.where(starts >= min_starts, "SP", "RP")


def build_pitcher_depth_chart(
    pitchers: pd.DataFrame,
    ip_budget: float = IP_BUDGET,
    starter_ip_share: float = STARTER_IP_SHARE,
    rotation_size: int = ROTATION_SIZE,
    sp_decay: float = SP_DECAY,
    rp_decay: float = RP_DECAY,
    min_starts: float = MIN_STARTS,
    min_rp_ip: float = MIN_RP_IP,
) -> pd.DataFrame:
    """Share one team's innings among its pitchers.

    `pitchers` needs ip, war and gs (projected starts). Returns the frame with `role` (SP, RP
    or unused), `allocated` (IP), `fraction` and `scaled_war`.
    """
    out = pitchers.reset_index(drop=True).copy()
    n = len(out)
    ip = out["ip"].astype(float).to_numpy()
    war = out["war"].astype(float).to_numpy()
    rate = np.divide(war, ip, out=np.zeros(n), where=ip > 0)
    is_sp = classify_pitcher_role(out["gs"], min_starts) == "SP"
    allocated = np.zeros(n)

    # Starters: the best `rotation_size` by WAR at a full-slot workload get that workload.
    sp_budget = ip_budget * starter_ip_share
    slot_ip = sp_budget / rotation_size
    sp_idx = [i for i in range(n) if is_sp[i] and ip[i] > 0 and rate[i] > 0]
    sp_idx.sort(key=lambda i: -(rate[i] * min(ip[i], slot_ip)))
    for i in sp_idx[:rotation_size]:
        allocated[i] = min(ip[i], slot_ip)
    # Whatever the rotation could not absorb (a starter projected for fewer innings than a full
    # slot) goes to the next starters, with a decay, within each pitcher's projected innings.
    rest = sorted(sp_idx[rotation_size:], key=lambda i: (-rate[i], -ip[i]))
    ordered = sp_idx[:rotation_size] + rest
    shortfall = sp_budget - allocated.sum()
    if shortfall > 0 and ordered:
        room = np.array([ip[i] - allocated[i] for i in ordered])
        for i, amount in zip(ordered, _spread_bench(shortfall, room, sp_decay), strict=True):
            allocated[i] += amount

    # Relievers: every pitcher not labelled a starter.
    rp_idx = [i for i in range(n) if not is_sp[i] and ip[i] >= min_rp_ip and rate[i] > 0]
    rp_idx.sort(key=lambda i: (-rate[i], -ip[i]))
    rp_budget = ip_budget - sp_budget
    shares = _spread_bench(rp_budget, np.array([ip[i] for i in rp_idx]), rp_decay)
    for i, amount in zip(rp_idx, shares, strict=True):
        allocated[i] += amount

    out["role"] = np.where(allocated > 0, np.where(is_sp, "SP", "RP"), "unused")
    out["allocated"] = allocated
    out["fraction"] = np.divide(allocated, ip, out=np.zeros(n), where=ip > 0)
    out["scaled_war"] = rate * allocated
    return out
