# Phase 3D — Class Imbalance Handling & Validation Threshold Tuning

**Feature Set:** Phase 3C Experiment B (`6` original features + `temp_diff_k`, `power_proxy_w`) inside scikit-learn `Pipeline`.  
**Training Set:** `6,000` rows (`203` failures); **Validation Set:** `2,000` rows (`68` failures, `3.40%`).  
**Test Set Accessed:** `False` (strictly untouched).  
**Sample Weights (`compute_sample_weight("balanced", y=y_train)`):** Healthy (`0`) = `0.517509`, Failure (`1`) = `14.778325`.

---

## 1. Key Principles Applied

- **PR-AUC measures probability ranking** across all thresholds and is unchanged by threshold selection.
- **Threshold tuning changes classification decisions** (`p >= threshold`), shifting the precision/recall and FP/FN balance using validation data only.
- **0.50 boundary convention:** Phase 3D classifies `p >= 0.50` as failure (`1`), whereas Phase 3C's `pipeline.predict()` uses `argmax` (classifying an exact `0.50` tie as `0`). On Unweighted Random Forest (`n_estimators=100`), one positive validation row has `p = 0.50` exactly, producing `TP=47, FN=21, F1=0.8103` at `>= 0.50` versus `TP=46, FN=22, F1=0.8000` in Phase 3C (`PR-AUC = 0.8468` and `ROC-AUC = 0.9622` are identical).
- **F2-score (`beta = 2`)** is the primary threshold-selection metric because missing a real machine failure (False Negative) is weighted more heavily than a false inspection alert (False Positive).
- *Note:* Optimal validation thresholds are candidates for final evaluation on the held-out test set and do **not** guarantee identical metrics on unseen data.

---

## 2. All Eight Experiments: Default `0.50` vs. Tuned Thresholds

| Strategy | Model | PR-AUC | Default 0.50 (P/R/F1/F2, Errors) | Best-F2 Threshold & Metrics | Best-F1 Threshold & Metrics |
| --- | --- | ---: | --- | --- | --- |
| unweighted | Logistic Regression | 0.4693 | 0.7619/0.2353/0.3596/0.2730 (FN=52, FP=5) | **0.1145** (P=0.3014, R=0.6471, F1=0.4112, **F2=0.5263**, FN=24, FP=102) | 0.2276 (F1=0.4889, F2=0.4867, FN=35, FP=34) |
| unweighted | Decision Tree | 0.4997 | 0.7377/0.6618/0.6977/0.6757 (FN=23, FP=16) | **0.5000** (P=0.7377, R=0.6618, F1=0.6977, **F2=0.6757**, FN=23, FP=16) | 0.5000 (F1=0.6977, F2=0.6757, FN=23, FP=16) |
| unweighted | Random Forest | 0.8468 | 0.9792/0.6912/0.8103/0.7344 (FN=21, FP=1) | **0.2900** (P=0.8689, R=0.7794, F1=0.8217, **F2=0.7958**, FN=15, FP=8) | 0.3300 (F1=0.8387, F2=0.7927, FN=16, FP=4) |
| unweighted | Gradient Boosting | 0.8700 | 0.9200/0.6765/0.7797/0.7143 (FN=22, FP=4) | **0.1045** (P=0.6914, R=0.8235, F1=0.7517, **F2=0.7932**, FN=12, FP=25) | 0.3455 (F1=0.8189, F2=0.7855, FN=16, FP=7) |
| weighted | Logistic Regression | 0.4509 | 0.1605/0.8235/0.2686/0.4509 (FN=12, FP=293) | **0.6730** (P=0.2345, R=0.7794, F1=0.3605, **F2=0.5321**, FN=15, FP=173) | 0.8900 (F1=0.4681, F2=0.4783, FN=35, FP=40) |
| weighted | Decision Tree | 0.5345 | 0.7581/0.6912/0.7231/0.7036 (FN=21, FP=15) | **0.5000** (P=0.7581, R=0.6912, F1=0.7231, **F2=0.7036**, FN=21, FP=15) | 0.5000 (F1=0.7231, F2=0.7036, FN=21, FP=15) |
| weighted | Random Forest | 0.8323 | 0.9512/0.5735/0.7156/0.6230 (FN=29, FP=2) | **0.3000** (P=0.8667, R=0.7647, F1=0.8125, **F2=0.7831**, FN=16, FP=8) | 0.3000 (F1=0.8125, F2=0.7831, FN=16, FP=8) |
| weighted | Gradient Boosting | 0.8063 | 0.4567/0.8529/0.5949/0.7268 (FN=10, FP=69) | **0.7978** (P=0.7937, R=0.7353, F1=0.7634, **F2=0.7463**, FN=18, FP=13) | 0.8794 (F1=0.7899, F2=0.7276, FN=21, FP=4) |

---

## 3. Unweighted vs. Balanced Sample-Weighted Summary

| Model | PR-AUC (Unw -> Wgt, Δ) | Unweighted Best-F2 | Weighted Best-F2 | Error Trade-off at Best-F2 |
| --- | --- | --- | --- | --- |
| Logistic Regression | 0.4693 -> 0.4509 (-0.0184) | 0.5263 (t=0.1145) | 0.5321 (t=0.6730) | Unw FN=24/FP=102 vs. Wgt FN=15/FP=173 |
| Decision Tree | 0.4997 -> 0.5345 (+0.0348) | 0.6757 (t=0.5000) | 0.7036 (t=0.5000) | Unw FN=23/FP=16 vs. Wgt FN=21/FP=15 |
| Random Forest | 0.8468 -> 0.8323 (-0.0145) | 0.7958 (t=0.2900) | 0.7831 (t=0.3000) | Unw FN=15/FP=8 vs. Wgt FN=16/FP=8 |
| Gradient Boosting | 0.8700 -> 0.8063 (-0.0637) | 0.7932 (t=0.1045) | 0.7463 (t=0.7978) | Unw FN=12/FP=25 vs. Wgt FN=18/FP=13 |

---

## 4. Top Model & Threshold Candidates (For Phase 3E Final Evaluation — NOT Final Production Model)

1. **Unweighted Random Forest** — `F2 = 0.7958` at threshold `0.2900` (Recall=`0.7794`, Precision=`0.8689`, F1=`0.8217`, PR-AUC=`0.8468`, FN=`15`, FP=`8`; Best-F1 threshold=`0.3300` with F1=`0.8387`)
2. **Unweighted Gradient Boosting** — `F2 = 0.7932` at threshold `0.1045` (Recall=`0.8235`, Precision=`0.6914`, F1=`0.7517`, PR-AUC=`0.8700`, FN=`12`, FP=`25`; Best-F1 threshold=`0.3455` with F1=`0.8189`)
3. **Weighted Random Forest** — `F2 = 0.7831` at threshold `0.3000` (Recall=`0.7647`, Precision=`0.8667`, F1=`0.8125`, PR-AUC=`0.8323`, FN=`16`, FP=`8`; Best-F1 threshold=`0.3000` with F1=`0.8125`)

---

## 5. Generated Plots (`ml/reports/phase_3d_plots/`)

- `01_precision_recall_vs_threshold.png`
- `02_f1_f2_vs_threshold.png`
- `03_unweighted_vs_weighted_comparison.png`
- `04_fp_fn_tradeoff_default_vs_tuned.png`
- `05_pr_curves_eight_models.png`
