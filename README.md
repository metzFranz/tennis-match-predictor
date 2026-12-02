# Professional Tennis Match Outcome Predictor

A Machine Learning framework designed to predict ATP professional tennis match outcomes, assessing different features'importance that have to be taken into account when making the prediction. The training of the model was strictly engineered to prevent **Data Leakage**, ensure positional invariance ($P1/P2$), and implement robust temporal backtesting.

---

## Project Overview

Predicting tennis match outcomes is a complex domain where official ATP rankings already provide a strong baseline (usually being around the interval 60-70%). The primary goal of this project is not merely to overfit on historical results, but to **build a realistic statistical pipeline** suitable for real-world sports analytics and betting simulations. In this process, the design of new hypothetical useful features and the analysis of their impact on the quality of the training was also performed.

---

## Data Pipeline & Biomechanical Feature Engineering

### 1. Data Ingestion & Sources
* **Raw Match Logs:** Historical ATP match logs were ingested from **Jeff Sackmann's open-source Tennis Data repository** (`tennis_atp`), providing comprehensive records of match scores, tournament metadata, player demographics, and detailed match statistics.
* **External Datasets:** Supplemented with custom-curated CSV files containing player weights and wingspan measurements (scraped and estimated for Top 200 players).

### 2. Data Cleaning & Normalization
* **Tournament Filtering:** Retained only official tour-level events (`Grand Slams`, `Masters 1000`, `ATP 500`, `ATP 250`, `ATP Finals`).
* **Match Integrity:** Filtered out uncompleted matches (Retirements `RET`, Walkovers `W/O`, Disqualifications `DEF`).
* **Estimated Match Date:** Engineered `match_date_estimated` by mapping tournament start dates + round offsets (`R128` through `F`) to aim for a precise chronological sequence.

### 3. Custom Biomechanical Feature Creation
To model physical advantages at the serve and from the baseline, external player height and weight data were merged with custom formulas:
* **Ape Index:** $\text{Wingspan} / \text{Height}$. Formulated via top-200 target scraped datasets and fallback scaling ($\text{Height} \times 1.025$).
* **BMI (Body Mass Index):** $\frac{\text{Weight (kg)}}{\text{Height (m)}^2}$
* **Explosiveness Index:** $\text{Ape Index} \times \frac{\text{Weight (kg)}}{\text{Height (m)}^{2.5}}$ (combines leverage with power-to-weight ratio).
* **Serve Reach (cm):** Estimating theoretical serve impact height:
  $$\text{Serve Reach} = (\text{Height} \times 0.82) + (\text{Wingspan} \times 0.45) + 93.5\text{ cm}$$

---

## Key Features & Pipeline Logics

### 1. Position Invariance (50/50 Data Swap)
In head-to-head tabular sports datasets, there is no inherent "home team." To prevent the model from learning a positional bias (e.g., assuming `p1` wins more often):
* Every match is duplicated in a mirrored format.
* The swapped copy flips all `p1` and `p2` features and assigns `target = 0`.
* This transformation is applied **strictly AFTER splitting the data** to avoid data leakage.

### 2. Time-Based Validation (Strict Chronological Split)
Using standard random `train_test_split` in time-series sports data introduces severe *Temporal Data Leakage* (allowing the model to peek into future matches to predict the past).
So initially the split was done manually in this way:
* **Training Set:** Match data from **2023 to 2025**
* **Validation Set:** Match data from **2026** (Out-of-sample temporal evaluation, with last Tournaments being ATP Bruxelles and ATP Basil).

### 3. Time-Series Cross Validation (Expanding Window)
A single split gives **one** number: there is no way to tell whether a +0.5% comes from a better feature or from the luck of that season. The evaluation was therefore moved to a cross validation adapted to time series (`time_series_cv` in `src/evaluation.py`, used in `00b_sandbox_cross_validation`):

* **2026 is held out as the final test set:** it is never used to choose features or parameters, and it will be evaluated **once**, with the final model. Otherwise it would stop being an honest estimate of the real accuracy.
* **Cross validation on 2023–2025** with an *expanding window*: each fold trains on everything before a date and validates on the following 6 months.

| Fold | Train | Validation | Train / Val matches |
| :--- | :--- | :--- | :--- |
| 1 | 2023 | 2024 H1 | 2614 / 1469 |
| 2 | 2023 → 2024 H1 | 2024 H2 | 4083 / 1140 |
| 3 | 2023 → 2024 | 2025 H1 | 5223 / 1489 |
| 4 | 2023 → 2025 H1 | 2025 H2 | 6712 / 975 |

* **Split on `tourney_date`** (the tournament start date, equal for every match of the event), so a tournament is never cut in two. Example: Wimbledon 2025 started on 30 June, so all of it falls in 2025 H1 — which is why 2025 H2 is the smallest fold.
* **Inside every fold** the same pipeline as before: split raw matches → 50/50 swap → delta features → fresh copy of the model (`clone`) → fit (the median imputer learns from that fold's train only) → metrics.
* `sklearn`'s `TimeSeriesSplit` was not used: it cuts by row count, not by date, and knows nothing about the 50/50 swap.
* Results are summarised with a **weighted mean** (by validation size) and the **standard deviation** across folds, which is used as the noise level when comparing feature sets.

---

## Lessons Learned & Data Leakage Post-Mortem

During the prototyping phase, two critical forms of Data Leakage were identified and resolved:

1. **The Twin Leakage (Random Split vs. Data Swap Order):**
   * *Issue:* Applying the data swap before a random split resulted in the `P1 vs P2` version landing in the training set while the `P2 vs P1` twin landed in the validation set. This yielded a false, memorized accuracy of **~79%**.
   * *Fix:* Enforced a strict chronological split on raw data *prior* to generating the mirrored 50/50 copies.

2. **Identity Overfitting via Biometric Features:**
   * *Issue:* Passing raw individual height values (`p1_ht`, `p2_ht`) allowed the decision tree to combine height pairs as unique "Player Fingerprints" (e.g., Sinner vs. Alcaraz), memorizing player records instead of learning generalizable athletic rules (artificially inflating accuracy to **>90%**).
   * *Fix:* Converted raw physical metrics into relative differentials (`delta_ht = p1_ht - p2_ht`, `delta_log_rank`).

---

## Benchmark & Model Performance

Evaluated on the **2026 Out-of-Sample Validation Set**:

| Model / Rule | Accuracy (%) | Status / Diagnosis |
| :--- | :--- | :--- |
| **Simple Ranking Rule (Baseline)** | **63.97%** | Always predicts higher-ranked player (`delta_log_rank < 0`) |
| **Decision Tree (max_depth=6)** | **62.31%** | Leak-free baseline model (currently underfitting) |
| **Random Forest Classifier** | **62.36%** | Ensemble model without hyperparameter tuning |
| **XGBoost (max_depth=3)** | **64.46%** | Gradient boosting, conservative default-area parameters |

> **Current Status:** With all leakage paths closed, performance reflects a clean ~62%. Currently, `delta_log_rank` dominates model feature importance (~78%), masking lower-level physical metrics (BMI, Ape Index, Explosiveness).
Ape Index and Explosiveness are features personally implemented by me, further detail about how they are computed later in the document.

### Time-Series Cross Validation (2023–2025, 4 folds)
XGBoost (`max_depth=3`) with the base features (`delta_log_rank`, `delta_ht`, `delta_ape_index`, `delta_bmi`, `delta_age`, `best_of`):

| Fold | Validation | XGBoost Acc. | Log Loss | Ranking Baseline | Model − Baseline |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 2024 H1 | 63.04% | 0.631 | 65.35% | −2.31 |
| 2 | 2024 H2 | 61.32% | 0.645 | 61.93% | −0.61 |
| 3 | 2025 H1 | 64.20% | 0.638 | 65.48% | −1.28 |
| 4 | 2025 H2 | 64.41% | 0.625 | 63.79% | +0.62 |
| **Weighted mean** | | **63.26% (± 1.42)** | | **64.32%** | **−1.06** |

> **Diagnosis (base features):** the model beats the ranking baseline in only 1 fold out of 4. The +0.5% over the baseline on 2026 (single split) is within the noise of a single season (≈ ±1%). Honest conclusion: with the current features the model is roughly equivalent to "the higher-ranked player wins". The physical features add little on top of the ranking, which is the goal of the upcoming feature engineering.

### Validation Curve (Model Complexity)
Same CV, XGBoost with growing `max_depth`, mean over the 4 folds. Train = data the model has already seen (optimistic), validation = unseen data (honest). For log loss, **lower = better**.

| max_depth | Train Log Loss | Val Log Loss | Train − Val Gap | Val Accuracy |
| :--- | :--- | :--- | :--- | :--- |
| 1 | 0.622 | **0.632** | 0.009 | 63.4% |
| 2 | 0.611 | **0.632** | 0.022 | **63.8%** |
| 3 | 0.592 | 0.635 | 0.043 | 63.2% |
| 4 | 0.563 | 0.638 | 0.075 | 62.8% |

> **Diagnosis:** the train loss keeps improving with depth while the validation loss gets worse from depth 2 on: deeper trees memorise the training matches (**overfitting**). Depth 1 and 2 are tied on log loss (0.0005 apart, pure noise); `max_depth=2` is kept for the next experiments, since it allows simple two-feature interactions (useful once the surface is added). The signal is almost entirely in the ranking, a simple rule that does not need deep trees. The curve will be recomputed after feature engineering.
>
> **Why log loss to decide:** accuracy only checks which side of 50% a prediction falls on, so a confident 95% mistake counts like a 51% one, and a few borderline matches can move it by tenths of a point (here it suggests depth 2 is better by 0.4 points, which is within noise). Accuracy is kept to *communicate* results, log loss to *choose*.

### Learning Curve (How Much Data?)
XGBoost `max_depth=2`, validation fixed on **all of 2025**, training window growing **backwards in time** (the question is whether older seasons would help):

| Train Window | Train Matches | Train Log Loss | Val Log Loss | Train Acc. | Val Acc. |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2024 H2 (6 months) | 1140 | 0.593 | 0.644 | 69.0% | 62.6% |
| 2024 (12 months) | 2609 | 0.605 | 0.635 | 66.1% | 63.4% |
| 2023 H2 → 2024 (18 months) | 3732 | 0.612 | 0.635 | 65.7% | 63.7% |
| 2023 → 2024 (24 months) | 5223 | 0.614 | **0.631** | 65.4% | **64.3%** |

> **Diagnosis:** both metrics improve with more data, but the log loss says the gain is shrinking: the first doubling (6 → 12 months) is worth −0.009, the second (12 → 24) only −0.003. Train and validation are converging towards a **ceiling of ≈ 65% accuracy with the current features**, so more seasons could give at most about +1 point. The limit is the information in the features, not the amount of data.
>
> **Decision:** older seasons are still worth downloading, mainly as **history** to compute Elo, recent form and H2H (an Elo started in January 2023 is meaningless for months). Whether to also use them as training rows will be decided by re-running this curve after feature engineering, on the same 4 validation folds.

### Feature Ablation
XGBoost `max_depth=2`, same 4 folds. Each variant changes **only the feature list**; for every fold the variant is compared with `base` on the same matches (*variant − base*), so the difficulty of each period cancels out. `folds_better` = in how many folds the variant beats `base` (4/4 or 0/4 = consistent signal, 2/4 = noise). For a `base − X` row, getting **worse** means X **is useful**.

| Variant | Val Log Loss | Δ Log Loss vs base | Δ Accuracy | Folds Better |
| :--- | :--- | :--- | :--- | :--- |
| rank_only (`delta_log_rank`, `best_of`) | 0.6313 | −0.0009 | +0.27% | 2/4 |
| base − delta_bmi | 0.6313 | −0.0009 | +0.13% | 3/4 |
| base + delta_unranked | 0.6319 | −0.0003 | −0.21% | 2/4 |
| base − delta_ape_index | 0.6320 | −0.0002 | −0.10% | 2/4 |
| **base** | **0.6322** | — | — | — |
| base − delta_age | 0.6324 | +0.0002 | −0.10% | 1/4 |
| base + delta_log_rank_points | 0.6324 | +0.0002 | −0.10% | 2/4 |
| base − best_of | 0.6326 | +0.0004 | +0.03% | 1/4 |
| base − delta_ht | 0.6338 | +0.0016 | −0.28% | 1/4 |
| base − delta_log_rank | 0.6817 | **+0.0495** | **−6.48%** | 0/4 |

> **Diagnosis:**
> * **The ranking carries almost all the signal:** removing `delta_log_rank` costs 6.5 accuracy points in every fold; every other feature moves the log loss by ~0.001, about 50 times less.
> * **Physical features and age add nothing on top of the ranking today:** `rank_only` is tied with `base`. This does not make them meaningless — the ranking already contains their effect (a tall player with a big serve has climbed the ranking *because* of that serve).
> * `delta_ht` is the only one with a weak, fairly consistent signal (removing it hurts in 3 folds out of 4); `delta_bmi` looks like noise (removing it helps in 3 folds out of 4).
> * **Next features must bring information the ranking does not have:** surface, recent form, Elo (more reactive than a 12-month ranking), H2H.

### Time-Decay Sample Weights
Hypothesis: recent matches should teach the model more than old ones. Each training match gets a weight that halves every *half-life* days, counted from the end of each fold's training period (`half_life_days` in `time_series_cv`, both swapped copies of a match get the same weight). XGBoost `max_depth=2`, base features, same 4 folds, compared with *no decay*:

| Half-life | Val Log Loss | Δ Log Loss | Δ Accuracy | Folds Better |
| :--- | :--- | :--- | :--- | :--- |
| **No decay** | **0.6322** | — | — | — |
| 2 years | 0.6325 | +0.0003 | −0.17% | 2/4 |
| 1 year | 0.6335 | +0.0013 | −0.11% | 1/4 |
| 6 months | 0.6346 | +0.0024 | −0.39% | 1/4 |

> **Diagnosis:** hypothesis not confirmed with the current data — the stronger the decay, the worse the model. With only 3 seasons, down-weighting old matches mostly reduces the effective amount of data, and the main pattern ("better ranking wins more") is stable over time. In the later folds (more training data) a mild 2-year decay is neutral or marginally better, so it will be re-tested once older seasons are added.

---

## Roadmap & Next Steps

**Done**
- [x] **Data Imputation:** Median imputation inside the training `Pipeline`, fitted on the training set only.
- [x] **Advanced Estimators (XGBoost / Gradient Boosting):** Upgrade from Random Forest to sequential boosting models to capture non-linear relationships.
- [x] **Time-Series Cross Validation:** Expanding-window CV on 2023–2025, 2026 held out as final test set.
- [x] **Validation Curve:** Train vs validation score as model complexity (`max_depth`) grows → best at depth 1–2. To be recomputed after feature engineering.
- [x] **Learning Curve:** Train vs validation as the training window grows → small, shrinking gains; ceiling ≈ 65% with the current features.
- [x] **Feature Ablation:** Add / remove one feature at a time and compare the CV log loss fold by fold → ranking dominates, physical features add nothing on top of it. To be repeated after feature engineering.
- [x] **Time-Decay Sample Weights:** Recent matches weighted more during training → no gain with 3 seasons; to be re-tested with older seasons.

**Feature engineering, in priority order** (every feature must bring information the ranking does not have; all history-based features use only matches played *before* the current one, ordered by round inside a tournament since `tourney_date` is the same for the whole event)
1. [ ] **Surface:** Clay / Hard / Grass via One-Hot Encoding — also the base for surface-specific Elo and H2H.
2. [ ] **More Seasons as History:** Download older seasons (e.g. 2019–2022) so that Elo, recent form and H2H have a past to start from; then re-run the learning curve to decide whether to use them as training rows too.
3. [ ] **Dynamic Rating Engine:** Custom Elo rating (overall, then surface-specific), more reactive than the 12-month ATP ranking.
4. [ ] **Recent Form & Fatigue (with time decay):** recent win rate, minutes / sets played in the last 7–14 days (including the previous round of the same event), days since the last match (rust, comebacks from injury), "ability to recover" related to age.
5. [ ] **Serve / Return Stats (with time decay):** rolling averages of the in-match percentages already computed in `src/cleaning.py` (1st serve in / won, return points won, break points saved / converted) over *previous* matches only.
6. [ ] **Weaker / rarer signals:** H2H (more weight to recent matches and similar conditions), left-handed vs right-handed, entry type (qualifier / wildcard / lucky loser), ranking trend over the last 3–6 months, home advantage (player country vs tournament country).
7. [ ] **Time-Decay Weights, again:** once older seasons are in the training set.

**Before the final test**
- [ ] **2026 `tourney_date` Inconsistency:** In 2026 data `tourney_date` varies match by match (e.g. Wimbledon 29/06 → 12/07) instead of being the tournament start date. To be fixed in `01_data_cleaning`.
- [ ] **Final Evaluation on 2026:** once, with the final feature set and parameters.
---

## Project Structure

```
TennisProject/
├── data/
│   ├── raw/            # Jeff Sackmann ATP CSVs (not versioned, see How to Run)
│   ├── external/       # custom-curated wingspan & weight datasets
│   └── processed/      # df_clean.parquet, built by 01_data_cleaning (not versioned)
├── notebooks/          # exploration & storytelling, run in numeric order
│   ├── 00_sandbox_test..ipynb      # first models: Decision Tree vs Random Forest vs XGBoost vs baseline
│   ├── 00b_sandbox_cross_validation.ipynb  # time-series CV, validation & learning curves, feature ablation, time-decay weights
│   └── 01_data_cleaning.ipynb      # raw CSVs -> clean match-level dataset
├── src/                # reusable logic imported by the notebooks
│   ├── config.py       # paths and constants (split date, cleaning rules)
│   ├── cleaning.py     # match date estimation, unranked rule, match-stat percentages
│   ├── features.py     # winner/loser -> p1/p2, 50/50 swap, delta features
│   ├── evaluation.py   # ranking baseline, feature importance, time-series CV (+ time-decay weights), paired comparison
│   └── predict.py      # predictions for future / hypothetical matchups
├── models/             # trained models (not versioned)
└── requirements.txt
```

**Missing values policy:** fixed rules (e.g. unranked players → rank 3000 + `unranked` flag) are applied in `01_data_cleaning`; statistic-based imputation (median) lives inside the training `Pipeline`, fitted on the training set only, to avoid leakage.

---

## How to Run

```bash
pip install -r requirements.txt
# download the 2023-2026 ATP match CSVs from github.com/JeffSackmann/tennis_atp into data/raw/
# then run, in order: notebooks/01_data_cleaning.ipynb -> notebooks/00_sandbox_test..ipynb
#                     -> notebooks/00b_sandbox_cross_validation.ipynb
```

---

## Tech Stack

* **Raw Data Source:** [Jeff Sackmann / Tennis Data](https://github.com/JeffSackmann/tennis_atp)
* **Language:** Python 3.14
* **Data Processing:** `pandas`, `numpy`
* **Machine Learning:** `scikit-learn` (DecisionTree, RandomForest, Pipeline), `xgboost`
* **Visualization:** `matplotlib`
* **Storage Format:** Apache Parquet