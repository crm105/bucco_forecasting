"""Team-error carryover: nudge a forecast by part of how wrong the model was about the team lately.

Some teams beat (or miss) their projections year after year, for reasons the projections do not
see, such as player development or coaching. This wrapper takes any season forecaster and adds a
share of each team's recent forecast error:

    forecast = base forecast + share * (team's recent error)

"Recent error" is the team's actual win percentage minus the base model's forecast, averaged
over the last `years` full seasons (2020 is skipped). Every error comes from an honest forecast:
the base model is fitted only on the seasons before the one it predicts.

The share is learned without look-ahead, inside `fit`, from the seasons it is given: for each
earlier season, how much of the team's previous recent error showed up again (least squares
through the origin). It is clipped to [0, 1], and 0 until there are MIN_SHARE_SEASONS seasons to
learn from. The added amounts are centered each season so league wins still add up. The 80%
range is the base model's (measuring it on the same errors the share was learned from made it
too narrow: 76% coverage).

See docs/R&D/carryover.md.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import date

import numpy as np
import pandas as pd

from bucco.models.base import forecast_frame

log = logging.getLogger(__name__)

MIN_SHARE_SEASONS = 3      # seasons with a previous error needed before the share is learned
SHORTENED_GAMES = 150      # 2020 (60 games) is skipped: its errors are mostly noise


class CarryoverModel:
    """base forecast + share * (mean of the team's last `years` honest forecast errors)."""

    def __init__(self, make_base: Callable[[], object], name: str = "carryover",
                 years: int = 1, min_share_seasons: int = MIN_SHARE_SEASONS) -> None:
        self.name = name
        self.make_base = make_base
        self.years = years
        self.min_share_seasons = min_share_seasons
        self.seasons = set(getattr(make_base(), "seasons", set()))
        self.share = 0.0
        self.n_share_seasons = 0
        self.errors = pd.DataFrame(columns=["season", "team_id", "error"])
        self.base = None

    def _honest_errors(self, history: pd.DataFrame) -> pd.DataFrame:
        """Actual minus forecast win percentage for each earlier full season, with the base
        model fitted only on the seasons before it."""
        full = history[history["games_played"] >= SHORTENED_GAMES] \
            if "games_played" in history else history
        rows = []
        for t in sorted(set(full["season"]) & self.seasons):
            actual = full[full["season"] == t][["team_id", "win_pct"]]
            model = self.make_base()
            model.fit(history[history["season"] < t])
            pred = model.predict(int(t), None, actual).set_index("team_id")["mean_win_pct"]
            err = actual.set_index("team_id")["win_pct"] - pred
            rows.append(pd.DataFrame({"season": t, "team_id": err.index, "error": err.values}))
        return pd.concat(rows, ignore_index=True) if rows else self.errors.iloc[0:0]

    def _recent(self, errors: pd.DataFrame, season: int) -> pd.Series:
        """Each team's mean error over its last `years` full seasons before `season`."""
        past = sorted(s for s in errors["season"].unique() if s < season)[-self.years:]
        if not past:
            return pd.Series(dtype=float)
        return errors[errors["season"].isin(past)].groupby("team_id")["error"].mean()

    def fit(self, history: pd.DataFrame) -> None:
        """`history` is team_seasons for seasons before the target season only."""
        self.base = self.make_base()
        self.base.fit(history)
        self.errors = self._honest_errors(history)
        pairs = []
        for t in sorted(self.errors["season"].unique()):
            prev = self._recent(self.errors, t)
            if prev.empty:
                continue
            now = self.errors[self.errors["season"] == t].set_index("team_id")["error"]
            pairs.append(pd.DataFrame({"prev": prev - prev.mean(), "now": now}).dropna())
        self.n_share_seasons = len(pairs)
        if self.n_share_seasons >= self.min_share_seasons:
            p = pd.concat(pairs)
            denom = float((p["prev"] ** 2).sum())
            share = float((p["prev"] * p["now"]).sum() / denom) if denom > 0 else 0.0
            self.share = float(np.clip(share, 0.0, 1.0))
        else:
            self.share = 0.0
        log.info("%s: share %.2f of the recent error from %d seasons", self.name, self.share,
                 self.n_share_seasons)

    def predict(self, season: int, as_of: date, features: pd.DataFrame) -> pd.DataFrame:
        out = self.base.predict(season, as_of, features)
        recent = self._recent(self.errors, season)
        if self.share == 0.0 or recent.empty:
            return out
        nudge = features["team_id"].map(recent - recent.mean()).fillna(0.0).to_numpy()
        nudge = nudge - nudge.mean()                    # league wins still add up
        return forecast_frame(features, out["mean_win_pct"].to_numpy() + self.share * nudge,
                              float(out["sd_win_pct"].iloc[0]))
