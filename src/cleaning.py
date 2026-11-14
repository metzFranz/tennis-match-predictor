"""Rules used by 01_data_cleaning to build the clean, match-level dataset."""
import numpy as np
import pandas as pd

from src.config import UNRANKED_RANK

# ------------------------------------------------------------------------------
# Match date estimation
# Each event format has a length (start -> final) and a typical "days before the final" per round.
# ------------------------------------------------------------------------------
DAYS_BEFORE_FINAL = {
    "slam":      {"R128": 12, "R64": 10, "R32": 8, "R16": 6, "QF": 4, "SF": 2, "F": 0},  # 2 weeks
    "masters12": {"R128": 10, "R64": 8,  "R32": 6, "R16": 4, "QF": 2, "SF": 1, "F": 0},  # 96/128 draw
    "week":      {"R64": 6,   "R32": 5,  "R16": 3, "QF": 2,  "SF": 1, "F": 0},           # 250, 500, M56
    "finals":    {"RR": 4,    "SF": 1,   "F": 0},                                         # RR -> mid group stage
}
EVENT_LENGTH = {"slam": 13, "masters12": 11, "week": 6, "finals": 6}


def event_format(level, draw_size):
    """Map tourney level + draw size to one of the event formats above."""
    if level == "G":
        return "slam"
    if level == "F":
        return "finals"
    if level == "M" and draw_size >= 96:
        return "masters12"
    return "week"


def estimate_match_date(row):
    """Tourney start date + estimated offset of the round (counted back from the final)."""
    fmt = event_format(row["tourney_level"], row["draw_size"])
    days_before_final = DAYS_BEFORE_FINAL[fmt].get(row["round"], EVENT_LENGTH[fmt])  # unknown round -> day 0
    return row["tourney_date"] + pd.Timedelta(days=EVENT_LENGTH[fmt] - days_before_final)


# ------------------------------------------------------------------------------
# Missing values handled with FIXED RULES (no statistics computed on the data -> no leakage).
# Statistic-based imputation (median, mean...) belongs to the training pipeline instead.
# ------------------------------------------------------------------------------
def fill_unranked(df, unranked_rank=UNRANKED_RANK):
    """Players without a ranking (wildcards, protected rankings) get a rank worse than anyone
    else, 0 ranking points and an explicit flag, so the model can still tell them apart."""
    df = df.copy()
    for side in ("winner", "loser"):
        df[f"{side}_unranked"] = df[f"{side}_rank"].isna().astype(int)
        df[f"{side}_rank"] = df[f"{side}_rank"].fillna(unranked_rank)
        df[f"{side}_rank_points"] = df[f"{side}_rank_points"].fillna(0)
    return df


# ------------------------------------------------------------------------------
# Serve / return stats as percentages (0.0 - 1.0)
# WARNING: these are IN-MATCH stats (known only after the match is played).
# Never use them directly as features: only as rolling averages of PREVIOUS matches.
# ------------------------------------------------------------------------------
def compute_match_percentages(df):
    """Add serve, return and break-point percentages for winner (w_) and loser (l_)."""
    df = df.copy()
    for me in ("w", "l"):
        svpt, first_in = df[f"{me}_svpt"], df[f"{me}_1stIn"]
        second_pts = svpt - first_in

        df[f"{me}_1st_in_pct"]  = np.where(svpt > 0, first_in / svpt, np.nan)
        df[f"{me}_1st_won_pct"] = np.where(first_in > 0, df[f"{me}_1stWon"] / first_in, np.nan)
        df[f"{me}_2nd_won_pct"] = np.where(second_pts > 0, df[f"{me}_2ndWon"] / second_pts, np.nan)
        df[f"{me}_serve_pts_won_pct"] = np.where(
            svpt > 0, (df[f"{me}_1stWon"] + df[f"{me}_2ndWon"]) / svpt, np.nan
        )
        # Break points saved (if 0 BP faced, assign 1.0 -> never broken)
        df[f"{me}_bp_saved_pct"] = np.where(
            df[f"{me}_bpFaced"] > 0, df[f"{me}_bpSaved"] / df[f"{me}_bpFaced"], 1.0
        )

    for me, opp in (("w", "l"), ("l", "w")):
        # Return points won = 1 - opponent's service points won
        df[f"{me}_return_pts_won_pct"] = 1.0 - df[f"{opp}_serve_pts_won_pct"]
        # Break points converted (if the opponent faced 0 BP, assign 0.0)
        df[f"{me}_bp_converted_pct"] = np.where(
            df[f"{opp}_bpFaced"] > 0,
            (df[f"{opp}_bpFaced"] - df[f"{opp}_bpSaved"]) / df[f"{opp}_bpFaced"],
            0.0,
        )
    return df
