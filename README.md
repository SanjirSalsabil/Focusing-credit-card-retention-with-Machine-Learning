# Using Machine Learning to Focus Credit Card Retention Efforts

![Using Machine Learning to Focus Credit Card Retention Efforts — Thumbnail](assets/images/00_github_thumbnail.png)

[![Python](https://img.shields.io/badge/Python-3.10%2B-1E3765?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-007FA3?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/Champion-LightGBM-1E3765)](https://lightgbm.readthedocs.io/)
[![TensorFlow](https://img.shields.io/badge/Deep%20Learning-Keras%20MLP-C8102E?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![University of Toronto](https://img.shields.io/badge/UofT%20SCS%203253-Group%201-1E3765)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Business Question:** *Which credit card customers are most likely to leave, and how can a retail bank prioritize scarce retention outreach capacity while validating commercial value?*

This repository contains the complete end-to-end machine learning pipeline, finalized Jupyter notebook, presentation decks, and analytical visuals for **University of Toronto SCS 3253 (Machine Learning) — Group 1**.

---

## Table of Contents

1. [Executive Summary & Headline KPIs](#1-executive-summary--headline-kpis)
2. [Dataset, Data Quality Audit & Model Assumptions](#2-dataset-data-quality-audit--model-assumptions)
3. [Exploratory Data Analysis](#3-exploratory-data-analysis)
4. [Experimental Protocol & Baseline (3-Fold CV)](#4-experimental-protocol--baseline-3-fold-cv)
5. [Extended 10-Model Benchmark & Ensembles (5-Fold CV)](#5-extended-10-model-benchmark--ensembles-5-fold-cv)
6. [Deep Learning Applicability (Keras MLP vs. LightGBM)](#6-deep-learning-applicability-keras-mlp-vs-lightgbm)
7. [Champion Diagnostics: Cumulative Gains, Risk Bands, Calibration & Fairness](#7-champion-diagnostics-cumulative-gains-risk-bands-calibration--fairness)
8. [Explainability, Progressive Ablation & Leakage Audit](#8-explainability-progressive-ablation--leakage-audit)
9. [Early Churn Prevention vs. Late-Stage Detection](#9-early-churn-prevention-vs-late-stage-detection)
10. [Multi-Split Robustness (5 Random Seeds)](#10-multi-split-robustness-5-random-seeds)
11. [Synthetic 36-Month Longitudinal Stress-Test (Experiments M1–M6)](#11-synthetic-36-month-longitudinal-stress-test-experiments-m1m6)
12. [Retention Economics & Four-Gate Path to Production](#12-retention-economics--four-gate-path-to-production)
13. [Repository Structure & Quickstart](#13-repository-structure--quickstart)
14. [Reference & License](#14-reference--license)

---

## 1. Executive Summary & Headline KPIs

| Metric | Result | Benchmark / Context |
| :--- | :--- | :--- |
| **Portfolio Analyzed** | **10,127** credit card holders | 8,500 existing (83.9%) / 1,627 attrited (16.1%) |
| **Champion Model** | **LightGBM** (One Standard Error rule) | Ties Soft Voting & Stacking (`0.970` test AP) at **2.2×–2.6× faster scoring** (`61 ms`) |
| **Held-Out Discrimination** | **0.970** Average Precision · **0.993** ROC-AUC | Baseline Random Forest: `0.943` AP · Tuned Logistic Regression: `0.764` AP |
| **Outreach Targeting Lift** | **61.8%** capture @ 10% · **96.3%** capture @ 20% | **1.9× relative lift** vs. 5-group rule-based segments (`51.9%` @ 20%) |
| **Probability Calibration** | **0.0223** Raw Brier Score (`0.0220` Isotonic) | Predicted probabilities closely track observed churn across all risk bands |
| **Multi-Split Robustness** | **5 / 5** random train/test splits won | Mean AP `0.9776 ± 0.0056` vs. Baseline RF `0.9466 ± 0.0087` |
| **Leakage Control** | **0.161** CV AP · **0.484** ROC-AUC (shuffled labels) | Confirms zero hidden pipeline leakage |

### Five Core Takeaways
1. **Best Overall Model:** Under our pre-committed **One Standard Error (1-SE) parsimony rule**, **LightGBM** is the recommended champion—matching Soft Voting and LR Stacking within statistical noise (`95% CI: −0.0026 to +0.0021`), running in `61 ms` vs. `132–159 ms`, and outperforming Baseline Random Forest on `5/5` random splits.
2. **Why We Passed on Deep Learning:** A tuned **Keras Multi-Layer Perceptron (MLP)** learns the task (`0.917` test AP) but trails gradient-boosted trees on both full and early-prevention sets, takes `~10×` longer to tune (`2.3×` slower to score), and slightly hurts performance when blended with LightGBM (`0.9640` vs. `0.9708` CV AP).
3. **Early Prevention vs. Late Detection:** Nearly **89%** (`88.6%`) of test attriters already sit below the median 12-month transaction count (`67`). Removing transaction volume features (**Prevention Set A**, XGBoost) lowers test AP to `0.774`, yet still catches **52.3%** of all churners at 10% outreach (`74.8%` at 20%) and **64.9%** of still-active attriters in the top decile.
4. **Operational & Fairness Readiness:** Out-of-Fold (OOF) risk bands isolate **95.1%** of all attriters in the High + Critical tiers (`19.0%` of the base) with balanced recall across Gender (`F: 97.2%`, `M: 92.4%`) and Age (`<40: 93.8%`, `40–54: 95.1%`, `55+: 96.4%`).
5. **Synthetic Temporal Stress-Test (M1–M6):** Because `BankChurners.csv` has no timestamps, a quarantined **36-month synthetic panel** (`81,845` customer-months) verified that trailing behavioural trends lift 1–2 month AP (`0.143 → 0.208` LightGBM; `0.191 → 0.240` LR), naive random splits inflate AP by **+50%** (`0.311` vs. `0.208`), and accuracy decays sharply by month 3 (`18.9%` top-10% capture).

---

## 2. Dataset, Data Quality Audit & Model Assumptions

* **Source:** Kaggle Credit Card Customers (`BankChurners.csv`, Goyal, 2020) — `10,127` rows × `23` raw columns.
* **Leakage Exclusions (removed before splitting):** `CLIENTNUM` (customer ID) and both precomputed `Naive_Bayes_Classifier_*` columns.
* **Features Retained:** `19` clean original predictors (`9` profile/relationship + `10` account activity) plus `1` domain feature engineered inside fold-safe pipelines: `Avg_Ticket = Total_Trans_Amt / clip(Total_Trans_Ct, lower=1)`.
* **Split:** Stratified `80/20` (`SEED = 42`) → `8,101` training customers (`16.07%` churn) / `2,026` held-out test customers (`16.04%` churn).
* **Data Quality Checks (All Passed):** `0` missing values, `0` duplicate rows, `10,127` unique IDs, `Avg_Open_To_Buy = Credit_Limit − Total_Revolving_Bal` (`max diff = 0.0`), `Avg_Utilization_Ratio = Total_Revolving_Bal / Credit_Limit` (`max diff = 0.0005`), strongest single predictor `Total_Trans_Ct` (`ROC-AUC = 0.796`, next `Total_Ct_Chng_Q4_Q1 = 0.745`).

### Model Assumption Checks

| Statistical / Model Assumption | Observed Diagnostic in `BankChurners.csv` | Modeling Treatment Applied |
| :--- | :--- | :--- |
| **Exact Multicollinearity (`VIF = ∞`)** | `Avg_Open_To_Buy = Credit_Limit − Total_Revolving_Bal` (exact linear identity; max diff `0.0`) | Handled via `L1`/`L2` regularization in Logistic Regression and split invariance in tree models; collinear linear coefficients are not interpreted causally. |
| **Feature Skewness & Outliers** | Strong right skew: `Total_Ct_Chng_Q4_Q1` (`2.06`), `Total_Trans_Amt` (`2.04`), `Total_Amt_Chng_Q4_Q1` (`1.73`) | Fold-safe `StandardScaler` + median imputation inside pipelines for Logistic Regression, SVM, and Keras MLP; tree ensembles are monotonic-invariant. |
| **Class Imbalance (`5.22 : 1`)** | `16.07%` attrited (`1,627`) vs. `83.93%` existing (`8,500`) — naive majority classifier gets `83.9%` accuracy with `0%` recall | Evaluated using **Average Precision (AP)** and **F2-Score** on stratified splits, with `class_weight` tuning where applicable. |

---

## 3. Exploratory Data Analysis

Attrition is heavily concentrated among low-activity and shallow-relationship customers:
* **Transaction Activity Quartiles** (training cut-offs `[45, 67, 81]` transactions in 12 months): **37%** of the lowest-activity quartile churned vs. **1%** of the highest-activity quartile (`88.6%` of test attriters fall below the median).
* **Product Depth:** Customers with 1–2 products churn at **26%–28%**, dropping to **11%–12%** for customers holding 4–6 products.
* **Demographics vs. Behaviour:** Income exhibits minimal univariate spread (`13.5%–17.3%`). Under 3-fold Logistic Regression, profile/relationship features alone achieve `0.227` CV AP vs. `0.691` for account activity features.

![Exploratory Data Analysis: Activity Quartiles & Products Held](assets/images/01_eda_activity_and_products.png)

---

## 4. Experimental Protocol & Baseline (3-Fold CV)

Every model was developed under a unified, leak-free pipeline (`SimpleImputer` + `OneHotEncoder` + optional `StandardScaler` + fold-internal `Avg_Ticket` engineering).

### 3-Fold Cross-Validation Baseline Results

| Model | CV Avg Precision (Mean) | CV AP Std Dev | CV ROC-AUC | CV Balanced Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest (Baseline Winner)** | **0.939** | 0.004 | **0.986** | **0.878** |
| Support Vector Machine (RBF) | 0.862 | 0.005 | 0.964 | 0.824 |
| Tuned Logistic Regression | 0.762 | 0.013 | 0.923 | 0.767 |
| Logistic Regression (Default) | 0.760 | 0.015 | 0.924 | 0.774 |
| Naive Baseline (Most Frequent) | 0.161 | 0.000 | 0.500 | 0.500 |

* **Baseline Held-Out Test (Random Forest, OOF F2 threshold `0.25`):** `AP = 0.943`, `ROC-AUC = 0.984`, `Precision = 0.764`, `Recall = 0.948` (`TP = 308/325`, `FP = 95`), Top-10% capture `61.5%` (`6.14×` lift).

---

## 5. Extended 10-Model Benchmark & Ensembles (5-Fold CV)

We tuned **eight standalone model families** via `RandomizedSearchCV` (5 stratified folds, optimizing Average Precision) and built **two ensembles** (`Soft Voting` and `Stacking (LR meta)`) from the top three probabilistic models (`LightGBM`, `HistGradientBoosting`, `XGBoost`).

### One Standard Error (1-SE) Parsimony Rule
$$\text{threshold} = \text{CV AP}_{\text{best}} - \frac{\text{Std Dev}_{\text{best}}}{\sqrt{5}}$$
Among all candidates statistically indistinguishable from the top CV score (within 1 Standard Error), we select the fastest-scoring, operationally simplest model (**LightGBM**).

> **Methodological Caveat:** Because ensemble base learners were tuned on the same 5-fold CV splits, ensemble CV Average Precision can be mildly optimistic. Final model comparisons therefore rely strictly on the untouched 20% held-out test set and 1,000-draw paired bootstrap 95% Confidence Intervals.

### Full 10-Model Leaderboard (5-Fold CV & Held-Out Test Set)

| CV Rank | Model | CV AP | CV Std | Within 1-SE | Scoring Time (ms) | Test AP | Test ROC-AUC | Test Brier | Test Log-Loss | Cap @ 10% | Cap @ 20% | Test Rank |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Stacking (LR meta) | 0.972 | 0.005 | Yes | 158.8 | 0.970 | 0.994 | 0.022 | 0.090 | 61.8% | 95.7% | 1 |
| 2 | Soft Voting | 0.972 | 0.005 | Yes | 132.0 | 0.970 | 0.993 | **0.022** | **0.077** | 61.8% | 95.7% | 3 |
| **3** | **LightGBM (Champion)** | **0.971** | **0.006** | **Yes** | **61.0** | **0.970** | **0.993** | **0.022** | **0.079** | **61.8%** | **96.3%** | **2** |
| 4 | HistGradientBoosting | 0.969 | 0.006 | No | 53.5 | 0.965 | 0.992 | 0.023 | 0.083 | 61.8% | 95.4% | 5 |
| 5 | XGBoost | 0.969 | 0.005 | No | 10.6 | 0.967 | 0.993 | 0.022 | 0.079 | 61.8% | 94.8% | 4 |
| 6 | Random Forest (Tuned) | 0.953 | 0.011 | No | 42.8 | 0.954 | 0.988 | 0.034 | 0.127 | 61.5% | 94.8% | 6 |
| 7 | Extra Trees | 0.938 | 0.011 | No | 42.1 | 0.931 | 0.983 | 0.040 | 0.143 | 60.0% | 92.9% | 7 |
| 8 | Keras MLP | 0.929 | 0.008 | No | 143.0 | 0.917 | 0.977 | 0.039 | 0.139 | 60.9% | 90.2% | 8 |
| 9 | SVM (RBF) | 0.882 | 0.007 | No | 444.6 | 0.868 | 0.964 | — | — | 58.5% | 87.4% | 9 |
| 10 | Logistic Regression | 0.783 | 0.015 | No | 7.5 | 0.764 | 0.932 | 0.067 | 0.228 | 52.9% | 78.8% | 10 |

* **Paired Bootstrap 95% CI (`LightGBM − Stacking`):** `(-0.0026, +0.0021)` → crosses `0` (statistically tied).
* **Paired Bootstrap 95% CI (`LightGBM − Baseline Random Forest`):** `(+0.0155, +0.0379)` → statistically significant improvement.
* **Best Calibrated (Proper Scoring Rules):** Soft Voting (`Brier = 0.0217`, `Log-Loss = 0.0766`), with LightGBM virtually tied (`Brier = 0.0223`, `Log-Loss = 0.079`).

![10-Model Ranking: 5-Fold CV vs Held-Out Test](assets/images/02_model_ranking_10_models.png)

<details>
<summary>View Compact Benchmark Visual (Presentation Slide 9) & Notebook Inline Figure 1</summary>

![Compact 10-Model Benchmark](assets/images/04_model_benchmark_compact.png)
![Notebook Figure 1: Model Ranking & Cumulative Gains](assets/images/09_notebook_fig1_ranking_and_gains.png)

</details>

---

## 6. Deep Learning Applicability (Keras MLP vs. LightGBM)

Our tuned **Keras Multi-Layer Perceptron** (ReLU activations, He initialization, Dropout, L2 regularization, Adam optimizer, Early Stopping) was tested for both standalone performance and ensemble diversity:

* **Learning Curves (5-Fold CV AP):** At `1,620` → `3,240` → `4,860` → `6,480` training rows, LightGBM advances `0.953 → 0.965 → 0.969 → 0.971` while Keras MLP trails `0.837 → 0.880 → 0.892 → 0.928` (gap narrows from `0.117` to `0.043` but never closes).
* **Prevention Set A:** Keras MLP trails LightGBM (`0.728` vs. `0.800` CV AP).
* **Blend Test (`LightGBM + Keras MLP` Soft Vote):** Drops 5-fold CV AP from `0.9708` to `0.9640` (`−0.0068`).
* **Compute Cost:** `~10×` slower to tune and `2.3×` slower to score (`143 ms` vs. `61 ms`).

![Neural Network Learning Curve & Scoring Latency](assets/images/03_neural_network_learning_curve_latency.png)

---

## 7. Champion Diagnostics: Cumulative Gains, Risk Bands, Calibration & Fairness

### Operating Threshold & Outreach Capacity (Held-Out Test Set, `n = 2,026`)
* **OOF F2-Optimal Threshold (`0.15`):** `Recall = 0.951`, `Precision = 0.803`, `F2-Score = 0.917` (`TP = 309`, `FN = 16`, `FP = 76`, `TN = 1,625`).

| Outreach Capacity | Contacted | Attriters Caught | Precision | LightGBM Capture | Baseline RF Capture | 5-Group Rule Capture | LightGBM Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Top 5%** | 102 | 102 | 100.0% | 31.4% | 31.4% | 21.2% | 6.23× |
| **Top 10%** | 203 | 201 | 99.0% | **61.8%** | 61.5% | 31.3% | **6.17×** |
| **Top 20%** | 406 | 313 | 77.1% | **96.3%** | 94.8% | 51.9% | **4.81×** |
| **Top 30%** | 608 | 324 | 53.3% | 99.7% | 97.5% | 72.2% | 3.32× |

![Held-Out Cumulative Gains Curve](assets/images/05_cumulative_gains_heldout.png)

### OOF-Calibrated Risk Bands (`Low < 0.03 ≤ Medium < 0.15 ≤ High < 0.50 ≤ Critical`)

| Risk Band | Customers | Share of Base | Attrited | Observed Churn (95% Wilson CI) | Mean Predicted Prob | Share of Attriters | Recommended Action |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Low** | 1,480 | 73.1% | 1 | 0.1% (0.0%–0.4%) | 0.4% | 0.3% | Routine service |
| **Medium** | 161 | 7.9% | 15 | 9.3% (5.7%–14.8%) | 6.4% | 4.6% | Passive monitoring |
| **High** | 91 | 4.5% | 28 | 30.8% (22.2%–40.9%) | 27.3% | 8.6% | Proactive review |
| **Critical** | 294 | 14.5% | 281 | 95.6% (92.6%–97.4%) | 90.8% | 86.5% | Urgent outreach |

![OOF-Calibrated Risk Bands & Reliability](assets/images/06_oof_risk_bands_calibration.png)

### Probability Calibration & Demographic Fairness Screen
* **Brier Score:** Raw LightGBM = `0.0223` | Isotonic Calibrated = `0.0220` (confirming strong native calibration).
* **Fairness Screen (Held-Out Test @ Threshold `0.15`):**

| Demographic Group | `n` | Actual Attrition Rate | Flagged Rate | Recall | Precision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Gender = F` | 1,086 | 16.7% | 19.3% | 97.2% | 83.8% |
| `Gender = M` | 940 | 15.3% | 18.6% | 92.4% | 76.0% |
| `Age < 40` | 432 | 14.8% | 17.6% | 93.8% | 78.9% |
| `Age 40–54` | 1,280 | 16.0% | 19.0% | 95.1% | 80.2% |
| `Age 55+` | 314 | 17.8% | 21.0% | 96.4% | 81.8% |

---

## 8. Explainability, Progressive Ablation & Leakage Audit

* **Top 8 SHAP Feature Drivers (Mean `|SHAP|` on 1,500 training rows):** `Total_Trans_Ct` (`1.532`), `Total_Trans_Amt` (`0.888`), `Total_Revolving_Bal` (`0.707`), `Avg_Ticket` (`0.565`), `Total_Ct_Chng_Q4_Q1` (`0.409`), `Total_Relationship_Count` (`0.332`), `Total_Amt_Chng_Q4_Q1` (`0.326`), `Months_Inactive_12_mon` (`0.310`).
* **Unified 8-Step Progressive Ablation & Shuffled-Label Control:** Progressively stripping behavioural cues smoothly reduces CV AP from `0.971` down to `0.176` (demographics only), while scrambling labels drops the pipeline to chance (`0.161` CV AP, `0.484` ROC-AUC)—confirming **zero pipeline leakage**.

![Progressive Ablation, Leakage Control & Top 8 SHAP Drivers](assets/images/07_ablation_leakage_and_shap.png)

---

## 9. Early Churn Prevention vs. Late-Stage Detection

Because `88.6%` of test attriters already have below-median transaction counts (only `37/325` are above the median), we trained dedicated reduced-feature prevention models to test whether actionable signal persists *before* steep transaction drop-offs:

| Model Variant | CV AP | Test AP | Test ROC-AUC | Cap @ 10% | Cap @ 20% | Recall | Precision | Still-Active Cap @ 10% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Detection: LightGBM (All 19 + Avg_Ticket)** | 0.971 | **0.970** | 0.993 | 61.8% | 96.3% | 95.1% | 80.3% | 100.0% |
| **Baseline Random Forest (19 features)** | 0.939 | 0.943 | 0.984 | 61.5% | 94.8% | 94.8% | 76.4% | 94.6% |
| **Prevention Set A (No Tx Volume) [XGBoost]** | 0.801 | **0.774** | 0.913 | **52.3%** | **74.8%** | 83.4% | 54.2% | **64.9%** |
| **Prevention Set B (No Volume or Q4/Q1) [LightGBM]** | 0.638 | **0.650** | 0.866 | 45.2% | 65.8% | 84.0% | 35.3% | 64.9% |

---

## 10. Multi-Split Robustness (5 Random Seeds)

Across five independent `80/20` stratified random splits (`seeds 1–5`), **LightGBM beats Baseline Random Forest in 5/5 splits**:

| Model | Mean Test AP | Std Dev | Mean Capture Top 10% | Std Dev |
| :--- | :---: | :---: | :---: | :---: |
| **LightGBM (Champion)** | **0.9776** | 0.0056 | **62.03%** | 0.0035 |
| Baseline Random Forest | 0.9466 | 0.0087 | 60.49% | 0.0077 |
| Logistic Regression | 0.7727 | 0.0134 | 51.75% | 0.0040 |

---

## 11. Synthetic 36-Month Longitudinal Stress-Test (Experiments M1–M6)

> **Scope Guardrail:** `BankChurners.csv` is a static historical snapshot without dates. Experiments **M1–M6** simulate a strictly quarantined **36-month panel** (`2,500` customers, `81,845` customer-months, `0.695%` 1-month churn rate) calibrated to `BankChurners.csv` marginals solely to validate temporal feature engineering, split hygiene, and multi-horizon early warning—not real bank ROI.

* **M1 (Panel Simulation):** 36 monthly periods (`2023–2025`), 12-month seasonality, 3-month pre-churn behavioural decay; 6-month burn-in and 3-month right-censored tail excluded.
* **M2–M3 (Temporal Engineering):** Cyclical calendar features (`sin`/`cos` month, quarter, year-end/post-holiday flags) + strictly trailing rolling averages (`3m`/`6m`), `3v6` velocity ratio, contact surges, utilization delta, and inactivity streaks.
* **M4 (Feature Lift, 1-Month Horizon, Strict Split):**
  * **LightGBM:** Static `0.143` → +Calendar `0.120` → **+Calendar + Trends `0.208`** (`ROC-AUC 0.950`, `85.7%` Cap @ 10%).
  * **Logistic Regression:** Static `0.191` → +Calendar `0.190` → **+Calendar + Trends `0.240`** (`ROC-AUC 0.949`, `82.1%` Cap @ 10%).
* **M5 (Split Leakage Trap):** Naive random row split inflates LightGBM AP by **+50%** (`0.311` vs. `0.208` under strict chronological + customer-disjoint splitting).
* **M6 (Intervention Horizon Decay, LightGBM):** Temporal AP & Top-10% capture decline across horizons: **1 month ahead** `0.208` (`85.7%` cap) → **2 months ahead** `0.192` (`65.5%` cap) → **3 months ahead** `0.024` (`18.9%` cap).

![Synthetic Longitudinal Results: M4 Temporal Lift & M6 Horizon Decay](assets/images/08_synthetic_temporal_m4_m6_deck.png)

<details>
<summary>View Notebook Inline Figure 2 (M4 & M6)</summary>

![Notebook Figure 2: Synthetic Temporal Extension](assets/images/10_notebook_fig2_synthetic_temporal.png)

</details>

---

## 12. Retention Economics & Four-Gate Path to Production

Predictive targeting lift (`1.9×` vs. rule-based segments at 20% capacity) is **not** equivalent to financial ROI. True commercial value requires measuring causal treatment response:

$$\text{Net Value} = (\Delta P_{\text{retention}} \times \text{Future Customer Contribution}) - \text{Outreach Cost} - \text{Incentive Cost} - \text{Servicing Cost}$$

### Recommended Four Decision Gates Before Production
1. **Analytical Reliability:** Complete nested cross-validation and ensemble ablation without LightGBM (building on our `5/5` split wins and `0.484` AUC leakage control).
2. **Temporal Validity:** Acquire real timestamped monthly account snapshots and validate 1–3 month horizons chronologically using our `M1–M6` blueprint.
3. **Commercial Viability:** Execute a randomized outreach A/B pilot across the High and Critical risk bands to measure incremental retention uplift and net contribution.
4. **Operational Readiness:** Assign model ownership and deploy continuous monitoring for data drift, Brier probability calibration, demographic fairness, and customer complaints.

---

## 13. Repository Structure & Quickstart

```text
credit-card-retention-ml/
├── README.md                                              # Project documentation & visual walkthrough
├── LICENSE                                                # MIT License
├── .gitignore                                             # Python, Jupyter, cache & raw-data ignore rules
├── requirements.txt                                       # Reproducible Python dependencies
├── data/
│   └── README.md                                          # Kaggle BankChurners.csv download instructions
├── notebooks/
│   └── SCS3253_Group1_Credit_Card_Retention.ipynb         # Complete finalized notebook (Cells 1–7)
├── presentation/
│   ├── Group1_Credit_Card_Retention_Full_Deck.pptx        # Full 19-slide presentation deck
│   └── Group1_Credit_Card_Retention_5Slide_Overview.pptx  # 5-minute management overview deck
├── reports/
│   └── SCS3253_Group1_Credit_Card_Retention_Code.pdf      # Exported code & output report PDF
└── assets/
    └── images/                                            # GitHub thumbnail + all 10 unique visuals
        ├── 00_github_thumbnail.png                      # 1280x640 GitHub Social Preview & Hero Banner
        ├── 01_eda_activity_and_products.png
        ├── 02_model_ranking_10_models.png
        ├── 03_neural_network_learning_curve_latency.png
        ├── 04_model_benchmark_compact.png
        ├── 05_cumulative_gains_heldout.png
        ├── 06_oof_risk_bands_calibration.png
        ├── 07_ablation_leakage_and_shap.png
        ├── 08_synthetic_temporal_m4_m6_deck.png
        ├── 09_notebook_fig1_ranking_and_gains.png
        └── 10_notebook_fig2_synthetic_temporal.png
```

### Quickstart (Local Reproduction)

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/credit-card-retention-ml.git
cd credit-card-retention-ml

# 2. Create a virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Launch the finalized notebook (downloads BankChurners.csv automatically via kagglehub)
jupyter notebook notebooks/SCS3253_Group1_Credit_Card_Retention.ipynb
```

---

## 14. Reference & License

* **Dataset Reference (APA):** Goyal, S. (2020). *Credit Card Customers* [`BankChurners.csv`]. Kaggle. https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers
* **License:** Released under the [MIT License](LICENSE).
