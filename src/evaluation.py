"""Baseline and diagnostics shared by every modelling notebook."""
import pandas as pd


def ranking_baseline(df):
    """Always predict the higher-ranked player: delta_log_rank < 0 -> p1 wins (1)."""
    return (df["delta_log_rank"] < 0).astype(int)


def feature_importance(model, features):
    """Feature importances of a fitted tree-based model (or of the last step of a Pipeline),
    sorted from highest to lowest."""
    estimator = model[-1] if hasattr(model, "steps") else model
    return pd.Series(estimator.feature_importances_, index=features).sort_values(ascending=False)
