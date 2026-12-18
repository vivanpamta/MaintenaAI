# Phase 3C — Feature Engineering Experiments Report

**Split & Seed:** Exact Phase 3A stratified split (`6,000` train / `2,000` validation, `random_state = 42`).  
**Test Set Accessed:** `False` (untouched).  
**Threshold / Weighting:** Default `0.50` threshold, no SMOTE, no class/sample weights, no hyperparameter tuning.

---

## 1. Feature Sets Compared

- **Experiment A — Original (6 features):** `Type, Air temperature, Process temperature, Rotational speed, Torque, Tool wear`
- **Experiment B — Engineered (6 + 2 features):** Same 6 original features plus two experimental derived features computed inside `DomainFeatureEngineer`:
  - `temp_diff_k = Process temperature - Air temperature`
  - `power_proxy_w = Torque * Rotational speed`

*(Note: These derived features represent experimental numerical combinations for predictive testing, not proven physical measurements or causal indicators.)*

---

## 2. All Eight Validation Runs (`n = 2,000`, Failures = `68`)

| Exp | Model | Features | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TP | TN | FP | FN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exp A | Logistic Regression | 6 | 0.9705 | 0.7647 | 0.1912 | 0.3059 | 0.8792 | 0.4054 | 13 | 1928 | 4 | 55 |
| Exp A | Decision Tree | 6 | 0.9730 | 0.6094 | 0.5735 | 0.5909 | 0.7803 | 0.3640 | 39 | 1907 | 25 | 29 |
| Exp A | Random Forest | 6 | 0.9815 | 0.9429 | 0.4853 | 0.6408 | 0.9618 | 0.7679 | 33 | 1930 | 2 | 35 |
| Exp A | Gradient Boosting | 6 | 0.9825 | 0.8235 | 0.6176 | 0.7059 | 0.9769 | 0.7449 | 42 | 1923 | 9 | 26 |
| Exp B | Logistic Regression | 8 | 0.9715 | 0.7619 | 0.2353 | 0.3596 | 0.9019 | 0.4693 | 16 | 1927 | 5 | 52 |
| Exp B | Decision Tree | 8 | 0.9805 | 0.7377 | 0.6618 | 0.6977 | 0.8267 | 0.4997 | 45 | 1916 | 16 | 23 |
| Exp B | Random Forest | 8 | 0.9885 | 0.9787 | 0.6765 | 0.8000 | 0.9622 | 0.8468 | 46 | 1931 | 1 | 22 |
| Exp B | Gradient Boosting | 8 | 0.9870 | 0.9200 | 0.6765 | 0.7797 | 0.9876 | 0.8700 | 46 | 1928 | 4 | 22 |

---

## 3. Per-Model Comparison: Experiment A vs. Experiment B (`Δ = B - A`)

| Model | PR-AUC (A -> B, Δ) | Recall (A -> B, Δ) | F1 (A -> B, Δ) | Precision (A -> B, Δ) | Δ FN | Δ FP |
| --- | --- | --- | --- | --- | ---: | ---: |
| Logistic Regression | 0.4054 -> 0.4693 (+0.0639) | 0.1912 -> 0.2353 (+0.0441) | 0.3059 -> 0.3596 (+0.0537) | 0.7647 -> 0.7619 (-0.0028) | -3 | +1 |
| Decision Tree | 0.3640 -> 0.4997 (+0.1357) | 0.5735 -> 0.6618 (+0.0883) | 0.5909 -> 0.6977 (+0.1068) | 0.6094 -> 0.7377 (+0.1283) | -6 | -9 |
| Random Forest | 0.7679 -> 0.8468 (+0.0789) | 0.4853 -> 0.6765 (+0.1912) | 0.6408 -> 0.8000 (+0.1592) | 0.9429 -> 0.9787 (+0.0358) | -13 | -1 |
| Gradient Boosting | 0.7449 -> 0.8700 (+0.1251) | 0.6176 -> 0.6765 (+0.0589) | 0.7059 -> 0.7797 (+0.0738) | 0.8235 -> 0.9200 (+0.0965) | -4 | -5 |

---

## 4. Analytical Interpretation

- **Did engineered features improve PR-AUC?**
  - Improved in **4/4** models (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting).
- **Did they improve Recall or F1?**
  - Recall improved in **4/4** models (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting).
  - F1 improved in **4/4** models (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting).
- **Did they increase False Positives?**
  - False positives increased in **1/4** models (Logistic Regression).
- **Consistency across models:**
  - Improvements were **consistent across all four models**; see exact per-model deltas above.
- **Best Validation Results Observed:**
  - **Best PR-AUC:** **Exp B — Gradient Boosting** (`PR-AUC = 0.8700`, `F1 = 0.7797`, `Recall = 0.6765`)
  - **Best F1-Score:** **Exp B — Random Forest** (`F1 = 0.8000`, `PR-AUC = 0.8468`)
  - **Best Recall:** **Exp B — Random Forest** (`Recall = 0.6765`, `FN = 22`, `FP = 1`)

---

## 5. Generated Plots (`ml/reports/phase_3c_plots/`)

- `01_pr_auc_comparison_a_vs_b.png`
- `02_recall_f1_comparison_a_vs_b.png`
- `03_pr_curves_a_vs_b.png`
- `04_fp_fn_tradeoff_a_vs_b.png`
