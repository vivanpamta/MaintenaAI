# Phase 3B — Baseline Model Training & Validation Comparison

**Experiment Scope:** 6 original input features (`Type, Air temperature, Process temperature, Rotational speed, Torque, Tool wear`), no engineered features, no resampling/class weighting, no hyperparameter search, no threshold tuning.  
**Training Set:** 6,000 rows (203 failures)  
**Validation Set:** 2,000 rows (68 failures, 3.40%)  
**Test Set Status:** **Untouched (never loaded into model training or validation evaluation)**

---

## 1. Why Accuracy Alone Is Insufficient

Machine failures account for only **3.39%** of the dataset (3.40% in validation). A trivial classifier that predicts `0` (Healthy) for every machine achieves **~96.60% accuracy** while missing **100% of actual failures (Recall = 0.00)**. Therefore, validation evaluation prioritizes **PR-AUC, Recall, Precision, F1-score, and False Negatives vs. False Positives**.

---

## 2. Baseline Models & Hyperparameters (`random_state = 42`)

- **Logistic Regression (`LogisticRegression`):** `{'C': 1.0, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 1000, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': 42, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}`
- **Decision Tree (`DecisionTreeClassifier`):** `{'ccp_alpha': 0.0, 'class_weight': None, 'criterion': 'gini', 'max_depth': None, 'max_features': None, 'max_leaf_nodes': None, 'min_impurity_decrease': 0.0, 'min_samples_leaf': 1, 'min_samples_split': 2, 'min_weight_fraction_leaf': 0.0, 'monotonic_cst': None, 'random_state': 42, 'splitter': 'best'}`
- **Random Forest (`RandomForestClassifier`):** `{'bootstrap': True, 'ccp_alpha': 0.0, 'class_weight': None, 'criterion': 'gini', 'max_depth': None, 'max_features': 'sqrt', 'max_leaf_nodes': None, 'max_samples': None, 'min_impurity_decrease': 0.0, 'min_samples_leaf': 1, 'min_samples_split': 2, 'min_weight_fraction_leaf': 0.0, 'monotonic_cst': None, 'n_estimators': 100, 'n_jobs': -1, 'oob_score': False, 'random_state': 42, 'verbose': 0, 'warm_start': False}`
- **Gradient Boosting (`GradientBoostingClassifier`):** `{'ccp_alpha': 0.0, 'criterion': 'friedman_mse', 'init': None, 'learning_rate': 0.1, 'loss': 'log_loss', 'max_depth': 3, 'max_features': None, 'max_leaf_nodes': None, 'min_impurity_decrease': 0.0, 'min_samples_leaf': 1, 'min_samples_split': 2, 'min_weight_fraction_leaf': 0.0, 'n_estimators': 100, 'n_iter_no_change': None, 'random_state': 42, 'subsample': 1.0, 'tol': 0.0001, 'validation_fraction': 0.1, 'verbose': 0, 'warm_start': False}`

---

## 3. Validation Comparison Table (`n = 2,000`, Positive Class = `1`)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | TP | FN | FP | TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.9705 | 0.7647 | 0.1912 | 0.3059 | 0.8792 | 0.4054 | 13 | 55 | 4 | 1928 |
| Decision Tree | 0.9730 | 0.6094 | 0.5735 | 0.5909 | 0.7803 | 0.3640 | 39 | 29 | 25 | 1907 |
| Random Forest | 0.9815 | 0.9429 | 0.4853 | 0.6408 | 0.9618 | 0.7679 | 33 | 35 | 2 | 1930 |
| Gradient Boosting | 0.9825 | 0.8235 | 0.6176 | 0.7059 | 0.9769 | 0.7449 | 42 | 26 | 9 | 1923 |

---

## 4. Key Analytical Findings

- **Most Failures Detected (Highest Recall):** **Gradient Boosting** (`Recall = 0.6176`, `TP = 42/68`, `FN = 26`).
- **Highest Precision:** **Random Forest** (`Precision = 0.9429`, `FP = 2`).
- **Best F1-Score:** **Gradient Boosting** (`F1 = 0.7059`).
- **Best PR-AUC (Average Precision):** **Random Forest** (`PR-AUC = 0.7679`).
- **False Negatives vs. False Positives Trade-Off:**
  - Missing a real machine failure (**False Negative**) risks unplanned downtime, equipment damage, or safety hazards.
  - Raising a false alarm (**False Positive**) adds inspection overhead.
  - Tree-based ensembles (`Random Forest` and `Gradient Boosting`) achieve substantially higher PR-AUC and recall than linear `Logistic Regression` because failure boundaries in AI4I 2020 are non-linear (e.g., high torque + low speed or high torque × tool wear).

---

## 5. Strongest Candidate for Further Experiments

- **Strongest Candidate:** **Random Forest**
- **Status:** Candidate for Phase 3C experiments (NOT final production model)
- **Selection Criterion:** Primary: Validation PR-AUC; Tie-breakers: Validation F1, Validation Recall
- **Rationale:** **Random Forest** leads on **PR-AUC (`0.7679`)** and balances failure detection (**Recall = `0.4853`**, **F1 = `0.6408`**) with controlled false positives (`FP = 2`). Subsequent Phase 3C experiments (engineered features, imbalance handling, and validation threshold tuning) will test whether performance—especially failure recall—can be improved further across candidates before selecting a final model.

---

## 6. Generated Plots (`ml/reports/phase_3b_plots/`)

- `01_validation_metrics_comparison.png`
- `02_validation_pr_curves.png`
- `03_validation_roc_curves.png`
- `04_validation_confusion_matrices.png`
