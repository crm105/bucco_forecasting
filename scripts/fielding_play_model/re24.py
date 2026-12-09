"""Run value of every plate appearance from base-out run expectancy (RE24), 2016-2026.

    uv run python scripts/fielding_play_model/re24.py

Statcast's delta_run_exp does not price baserunner outcomes as expected (a ground-ball double
play from a runner on first, nobody out, comes out at -0.32 against a force out's -0.31), so
plays that turn on runners are valued here from the play-by-play instead. Per season:
RE(outs, bases) = mean runs from the start of a plate appearance in that state to the end of
the half-inning; run value = RE(state at the next plate appearance in the half-inning, or 0 at
its end) - RE(state at the final pitch) + runs scored on the play. Writes
data/cache/derived/re24_pa.parquet: season, game_pk, at_bat_number, events, outs, bases,
re24, delta_run_exp (Statcast's, for comparison).
"""
import pandas as pd

from bucco.config import CACHE_DIR

OUT = CACHE_DIR / "derived" / "re24_pa.parquet"
frames = []
for s in range(2016, 2027):
    d = pd.read_parquet(CACHE_DIR / "savant" / "pitches" / f"season={s}.parquet",
                        columns=["game_pk", "at_bat_number", "pitch_number", "inning",
                                 "inning_topbot", "outs_when_up", "on_1b", "on_2b", "on_3b",
                                 "bat_score", "post_bat_score", "events", "delta_run_exp"])
    d = d.sort_values(["game_pk", "at_bat_number", "pitch_number"])
    first = d.groupby(["game_pk", "at_bat_number"], as_index=False).first()
    last = d.groupby(["game_pk", "at_bat_number"], as_index=False).last()
    pa = last[["game_pk", "at_bat_number", "inning", "inning_topbot", "outs_when_up", "on_1b",
               "on_2b", "on_3b", "bat_score", "post_bat_score", "events", "delta_run_exp"]].copy()
    pa["start_score"] = first["bat_score"].to_numpy()
    pa["start_outs"] = first["outs_when_up"].to_numpy()
    pa["start_bases"] = (first["on_1b"].notna().astype(int) + 2 * first["on_2b"].notna()
                         + 4 * first["on_3b"].notna()).to_numpy()
    pa["bases"] = pa["on_1b"].notna().astype(int) + 2 * pa["on_2b"].notna() \
        + 4 * pa["on_3b"].notna()
    pa["outs"] = pa["outs_when_up"]
    half = ["game_pk", "inning", "inning_topbot"]
    pa = pa.sort_values(["game_pk", "at_bat_number"])
    pa["inning_end_score"] = pa.groupby(half)["post_bat_score"].transform("max")
    # RE table: runs from the start of a PA to the end of its half-inning, by starting state
    pa["runs_rest"] = pa["inning_end_score"] - pa["start_score"]
    re = pa.groupby(["start_outs", "start_bases"])["runs_rest"].mean()
    nxt = pa.groupby(half)[["start_outs", "start_bases"]].shift(-1)
    re_next = pd.Series(re.reindex(pd.MultiIndex.from_arrays(
        [nxt["start_outs"].fillna(-1).astype(int), nxt["start_bases"].fillna(-1).astype(int)]))
        .to_numpy(), index=pa.index).fillna(0.0)
    re_now = re.reindex(pd.MultiIndex.from_arrays([pa["outs"], pa["bases"]])).to_numpy()
    pa["re24"] = re_next - re_now + (pa["post_bat_score"] - pa["bat_score"])
    pa["season"] = s
    frames.append(pa[["season", "game_pk", "at_bat_number", "events", "outs", "bases", "re24",
                      "delta_run_exp"]])
    if s == 2025:
        print("RE table 2025 (rows outs, columns bases 0-7: 1 = first, 2 = second, 4 = third)")
        print(re.unstack().round(2).to_string())
out = pd.concat(frames, ignore_index=True)
out.to_parquet(OUT)
chk = out[(out["outs"] == 0) & (out["bases"] == 1)].groupby("events")[
    ["re24", "delta_run_exp"]].mean().round(3)
print("\nrunner on first, nobody out:")
print(chk.loc[["grounded_into_double_play", "force_out", "field_out", "single"]].to_string())
print(f"\n{len(out):,} plate appearances written to {OUT}")
