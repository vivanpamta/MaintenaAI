# Phase 3E — Final Model Selection & Untouched Test Evaluation

**Evaluation Date (UTC):** `2026-12-18T10:15:02.096481+00:00`  
**Dataset SHA-256:** `ffc3c28f35b1a1636eacd2bf46aca0ff5e795b4a8eb934309c5819079e9b5a18`  
**Random Seed:** `42`

---

## 1. Validation-Based Model Selection (Zero Test Leakage)

All eight Phase 3D candidates (4 classifiers × unweighted/balanced-weighted on the 8-feature set) were ranked strictly using Phase 3D validation metrics:
1. Higher validation **F2-score** (primary)
2. Higher validation **PR-AUC** (tie-breaker 1)
3. Higher validation **Precision** (tie-breaker 2)

- **Selected Classifier:** **Random Forest** (`RandomForestClassifier`)
- **Training Strategy:** **unweighted**
- **Input Features (6 raw + 2 pipeline-engineered):** `Type, Air temperature, Process temperature, Rotational speed, Torque, Tool wear` + `temp_diff_k, power_proxy_w`
- **Selected Validation Threshold:** **`0.2900`**
- **Why Selected:** Achieved the highest validation **F2-score (`0.7958`)** across all 8 Phase 3D experiments—edging out the runner-up (`Unweighted Gradient Boosting`, `F2 = 0.7932`) while delivering strong **Precision (`0.8689`)**, **PR-AUC (`0.8468`)**, and low false alarms (`FP = 8`).

---

## 2. Validation vs. Untouched Test Evaluation

The selected pipeline was fitted strictly on the **6,000 training rows** and evaluated **once** on the untouched **2,000 held-out test rows** (`68` failures, `3.40%`) using the fixed validation threshold (`0.2900`).

| Metric | Validation (n=2,000) | Untouched Test (n=2,000) | Test - Val |
| --- | ---: | ---: | ---: |
| Accuracy | 0.9885 | 0.9890 | +0.0005 |
| Precision | 0.8689 | 0.8485 | -0.0204 |
| Recall | 0.7794 | 0.8235 | +0.0441 |
| F1-Score | 0.8217 | 0.8358 | +0.0141 |
| F2-Score | 0.7958 | 0.8284 | +0.0326 |
| ROC-AUC | 0.9622 | 0.9638 | +0.0016 |
| PR-AUC | 0.8468 | 0.8656 | +0.0188 |

### Confusion Matrix Counts (`n = 2,000` each, `68` Failures)
- **Validation:** `TP = 53`, `FN = 15`, `FP = 8`, `TN = 1924`
- **Untouched Test:** `TP = 56`, `FN = 12`, `FP = 10`, `TN = 1922`

### Interpretation of Validation vs. Test Differences
- Overall test **F2-score (`0.8284`)** is **slightly higher than** validation **F2 (`0.7958`, `Δ = +0.0326`)**, and test **PR-AUC (`0.8656`)** vs. validation **PR-AUC (`0.8468`, `Δ = +0.0188`)** reflects natural sample variance across `68` positive failure cases per split without overfitting to the validation threshold.

---

## 3. Global Feature Importances (Training-Fitted Model)

| Transformed Feature | Importance |
| --- | ---: |
| `num__power_proxy_w` | 0.2526 |
| `num__Rotational speed` | 0.1703 |
| `num__Torque` | 0.1694 |
| `num__temp_diff_k` | 0.1455 |
| `num__Tool wear` | 0.1380 |
| `num__Air temperature` | 0.0541 |
| `num__Process temperature` | 0.0482 |
| `cat__Type_L` | 0.0097 |
| `cat__Type_M` | 0.0074 |
| `cat__Type_H` | 0.0049 |

---

## 4. Saved Production Artifacts & Plots

- **Joblib Pipeline:** `backend/artifacts/best_model.joblib` (`1,534,075` bytes, SHA-256: `a4cdd9a9d59a4afe14d89c327f1273d5732a7281852233be8874e007d0785290`)
- **Model Metadata:** `backend/artifacts/model_metadata.json`
- **Plots (`ml/reports/phase_3e_plots/`):**
- `01_test_confusion_matrix.png`
- `02_test_pr_curve.png`
- `03_test_roc_curve.png`
- `04_validation_vs_test_comparison.png`
