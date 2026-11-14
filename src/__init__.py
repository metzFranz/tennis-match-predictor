"""Reusable code of the Tennis Match Outcome Predictor.

Notebooks import from here, so the same logic is never copy-pasted twice:
    config      -> paths and project-wide constants
    cleaning    -> rules used to build the clean dataset (01_data_cleaning)
    features    -> winner/loser -> p1/p2 format, 50/50 swap, delta features
    evaluation  -> baseline and model diagnostics
    predict     -> predictions for future / hypothetical matchups
"""
