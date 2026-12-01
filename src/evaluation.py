"""Baseline and diagnostics shared by every modelling notebook."""
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, log_loss
from src.features import add_deltas, make_balanced

def ranking_baseline(df):
    """Always predict the higher-ranked player: delta_log_rank < 0 -> p1 wins (1)."""
    return (df["delta_log_rank"] < 0).astype(int)


def feature_importance(model, features):
    """Feature importances of a fitted tree-based model (or of the last step of a Pipeline),
    sorted from highest to lowest."""
    estimator = model[-1] if hasattr(model, "steps") else model
    return pd.Series(estimator.feature_importances_, index=features).sort_values(ascending=False)


def time_series_cv(model, df, features, folds, date_col="tourney_date"):
    """Expanding-window cross validation on the clean winner/loser dataset.

    Parameters
    ----------
    model     : an UNFITTED sklearn estimator or Pipeline (imputer + model)
    df        : clean winner/loser matches (NOT balanced, NOT with deltas yet)
    features  : list of feature column names to train on
    folds     : list of (train_end, val_end) date strings, e.g. [("2024-01-01", "2024-07-01"), ...]
                train = all matches before train_end
                val   = matches in [train_end, val_end)
    date_col  : column used to split (tourney_date -> a tournament is never cut in two)

    Returns
    -------
    DataFrame with one row per fold: sizes, accuracy and log loss on train AND validation
    (train vs val -> overfitting check), ranking-baseline accuracy on validation.
    """
    results = []   # one dict per fold

    for fold_num, (train_end, val_end) in enumerate(folds, start=1):
        # 1. Split the RAW matches by date, BEFORE the swap (Twin Leakage, see README)
        train_raw = df[df[date_col] < train_end]
        val_raw   = df[(df[date_col] >= train_end) & (df[date_col] < val_end)]

        # 2. 50/50 swap + delta features, on each set separately
        train = add_deltas(make_balanced(train_raw))
        val   = add_deltas(make_balanced(val_raw))

        # 3. Fresh, unfitted copy of the model for this fold
        fold_model = clone(model)

        # 4. Fit: the imputer inside the Pipeline learns the median from THIS fold's train only
        fold_model.fit(train[features], train.target)

        # 5. Metrics on train (data the model has already seen -> optimistic)
        #    and on validation (unseen data -> honest estimate)
        acc_train = accuracy_score(train.target, fold_model.predict(train[features]))
        acc_val   = accuracy_score(val.target, fold_model.predict(val[features]))
        ll_tr     = log_loss(train.target, fold_model.predict_proba(train[features])[:, 1])
        ll_val    = log_loss(val.target, fold_model.predict_proba(val[features])[:, 1])
        base_acc  = accuracy_score(val.target, ranking_baseline(val))

        # 6. Store the fold's results (sizes in real matches, not doubled rows)
        results.append({
            "fold": fold_num,
            "train_matches": len(train_raw),
            "val_matches": len(val_raw),
            "acc_train": acc_train,
            "acc_val": acc_val,
            "log_loss_train": ll_tr,
            "log_loss_val": ll_val,
            "baseline_acc": base_acc,
        })

    return pd.DataFrame(results)
