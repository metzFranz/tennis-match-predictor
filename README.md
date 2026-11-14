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

> **Current Status:** With all leakage paths closed, performance reflects a clean ~62%. Currently, `delta_log_rank` dominates model feature importance (~78%), masking lower-level physical metrics (BMI, Ape Index, Explosiveness).
Ape Index and Explosiveness are features personally implemented by me, further detail about how they are computed later in the document.
---

## Roadmap & Next Steps

- [ ] **Categorical Encoding:** Incorporate match surfaces (`surface`: Clay, Hard, Grass) via One-Hot Encoding (`pd.get_dummies`).
- [ ] **Data Imputation:** Handle missing values in player biomechanical metrics efficiently.
- [ ] **Advanced Estimators (XGBoost / Gradient Boosting):** Upgrade from Random Forest to sequential boosting models to capture non-linear relationships.
- [ ] **Dynamic Rating Engine:** Implement a custom surface-specific Elo Rating system to outpace ATP ranking latency.
- [ ] **Calculating Recent Form:** This implies recent win streaks, calculating also components such as "tiredness" and "ability to recover" (strictly related to the age of the player).
- [ ] **Introducing H2H:** Adding a H2H could also be a useful feature, keeping in mind that more recent head-to-heads and matches in similar conditions/surfaces/tournaments should be more indicative.
---

## Project Structure

```
TennisProject/
├── data/
│   ├── raw/            # Jeff Sackmann ATP CSVs (not versioned, see How to Run)
│   ├── external/       # custom-curated wingspan & weight datasets
│   └── processed/      # df_clean.parquet, built by 01_data_cleaning (not versioned)
├── notebooks/          # exploration & storytelling, run in numeric order
│   ├── 00_sandbox_test..ipynb      # first models: Decision Tree vs Random Forest vs baseline
│   └── 01_data_cleaning.ipynb      # raw CSVs -> clean match-level dataset
├── src/                # reusable logic imported by the notebooks
│   ├── config.py       # paths and constants (split date, cleaning rules)
│   ├── cleaning.py     # match date estimation, unranked rule, match-stat percentages
│   ├── features.py     # winner/loser -> p1/p2, 50/50 swap, delta features
│   ├── evaluation.py   # ranking baseline, feature importance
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
```

---

## Tech Stack

* **Raw Data Source:** [Jeff Sackmann / Tennis Data](https://github.com/JeffSackmann/tennis_atp)
* **Language:** Python 3.14
* **Data Processing:** `pandas`, `numpy`
* **Machine Learning:** `scikit-learn` (DecisionTree, RandomForest)
* **Visualization:** `matplotlib`
* **Storage Format:** Apache Parquet