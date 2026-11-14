"""From winner/loser match rows to model-ready p1/p2 rows with delta features."""
import numpy as np
import pandas as pd

# Player attributes turned into a simple p1 - p2 difference
DELTA_COLS = ["ht", "age", "bmi", "ape_index", "explosiveness", "unranked"]


def to_p1_p2(df, swap=False):
    """Rename winner_/loser_ (and w_/l_) columns into p1_/p2_.

    swap=False -> winner is p1 (target = 1)
    swap=True  -> loser is p1  (target = 0)
    """
    first, second = ("p2_", "p1_") if swap else ("p1_", "p2_")
    out = df.copy()
    out.columns = (
        out.columns
        .str.replace(r"^winner_", first, regex=True)
        .str.replace(r"^loser_", second, regex=True)
        .str.replace(r"^w_", first, regex=True)
        .str.replace(r"^l_", second, regex=True)
    )
    out["target"] = 0 if swap else 1
    # Deltas computed upstream have no prefix, so they must be flipped by hand
    if swap and "delta_serve_reach_cm" in out:
        out["delta_serve_reach_cm"] = -out["delta_serve_reach_cm"]
    return out


def make_balanced(df):
    """Every match twice (original + swapped): no positional bias, exactly 50% target = 1.
    Call it AFTER the train/validation split, never before (see Twin Leakage in the README)."""
    return pd.concat([to_p1_p2(df), to_p1_p2(df, swap=True)], ignore_index=True)


def add_deltas(df):
    """Add log-ranking and p1 - p2 delta features. Works on any frame with p1_/p2_ columns:
    the training set, the validation set and hypothetical matchups (see src.predict)."""
    df = df.copy()   # never modify the caller's DataFrame (no hidden side effects)

    for p in ("p1", "p2"):
        df[f"log_{p}_rank"] = np.log1p(df[f"{p}_rank"])
        df[f"log_{p}_rank_points"] = np.log1p(df[f"{p}_rank_points"])
    df["delta_log_rank"] = df["log_p1_rank"] - df["log_p2_rank"]
    df["delta_log_rank_points"] = df["log_p1_rank_points"] - df["log_p2_rank_points"]

    for col in DELTA_COLS:
        if f"p1_{col}" in df and f"p2_{col}" in df:
            df[f"delta_{col}"] = df[f"p1_{col}"] - df[f"p2_{col}"]
    return df
