"""Predictions for future or hypothetical matchups (e.g. the ATP Finals round robin)."""
import numpy as np
import pandas as pd

from src.features import add_deltas

PROFILE_COLS = ["rank", "rank_points", "unranked", "age", "ht", "bmi", "ape_index", "explosiveness"]


def build_player_profiles(df_matches, as_of=None):
    """Latest known profile of every player (one row per player, indexed by name).
    `df_matches` is the clean winner/loser dataset; `as_of` ages players up to that date."""
    sides = []
    for side in ("winner", "loser"):
        cols = {f"{side}_name": "name", **{f"{side}_{c}": c for c in PROFILE_COLS}}
        sides.append(df_matches[["match_date_estimated", *cols]].rename(columns=cols))
    long = pd.concat(sides).sort_values("match_date_estimated")
    profiles = long.groupby("name").last()   # last non-null value per column
    if as_of is not None:
        years = (pd.Timestamp(as_of) - profiles["match_date_estimated"]).dt.days / 365.25
        profiles["age"] = profiles["age"] + years
    return profiles


def matchup_frame(matchups, profiles, best_of=3):
    """p1_/p2_ rows for a list of (p1, p2) names, with the SAME add_deltas used in training
    (one single implementation -> no training-serving skew)."""
    names = {p for m in matchups for p in m}
    missing = sorted(names - set(profiles.index))
    if missing:
        raise KeyError(f"Players not found (use full lowercase names): {missing}")

    p1 = profiles.loc[[a for a, _ in matchups], PROFILE_COLS].add_prefix("p1_").reset_index(drop=True)
    p2 = profiles.loc[[b for _, b in matchups], PROFILE_COLS].add_prefix("p2_").reset_index(drop=True)
    frame = pd.concat([p1, p2], axis=1)
    frame["best_of"] = best_of
    return add_deltas(frame)


def predict_matchups(model, matchups, profiles, features, best_of=3):
    """P(p1 wins), averaged over both orderings (p1-p2 and p2-p1) -> position invariant."""
    X      = matchup_frame(matchups, profiles, best_of)[features]
    X_swap = matchup_frame([(b, a) for a, b in matchups], profiles, best_of)[features]
    p1_win = (model.predict_proba(X)[:, 1] + model.predict_proba(X_swap)[:, 0]) / 2

    out = pd.DataFrame(matchups, columns=["p1", "p2"])
    out["p1_win_prob"] = p1_win.round(3)
    out["predicted_winner"] = np.where(p1_win >= 0.5, out["p1"], out["p2"])
    return out
