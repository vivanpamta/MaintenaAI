# Exploratory Data Analysis (EDA) Report — UCI AI4I 2020 Dataset

**Source File:** `ml/data/raw/ai4i2020.csv` (read-only, unmodified)  
**Dataset Shape:** 10,000 rows × 14 columns

---

## 1. Executive Summary

- The dataset is **clean with zero missing values** and **zero duplicate rows or identifiers** (`UID` and `Product ID` each have 10,000 unique values).
- **`Machine failure` is strongly imbalanced:** only **339 failures (3.39%)** versus **9,661 healthy records (96.61%)** (~28.5:1 healthy-to-failure ratio).
- **Accuracy alone would be misleading** in modeling (predicting "no failure" for every machine achieves 96.61% accuracy while catching 0% of failures). Phase 3 must prioritize **Recall, Precision, F1-score, and PR-AUC**.
- **Failure-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) must be strictly excluded** from input features because they reveal failure outcomes directly (target leakage).

---

## 2. Schema, Data Types & Integrity Check

- **Total rows:** 10,000
- **Total columns:** 14
- **Missing values across all columns:** 0
- **Exact duplicate rows:** 0
- **Unique `UID`:** 10,000
- **Unique `Product ID`:** 10,000

| Column | Dtype | Missing | Unique Values | ML Role |
| --- | --- | --- | --- | --- |
| `UID` | `int64` | 0 | 10000 | Identifier (Exclude) |
| `Product ID` | `object` | 0 | 10000 | Identifier (Exclude) |
| `Type` | `object` | 0 | 3 | Model Input Feature |
| `Air temperature` | `float64` | 0 | 93 | Model Input Feature |
| `Process temperature` | `float64` | 0 | 82 | Model Input Feature |
| `Rotational speed` | `int64` | 0 | 941 | Model Input Feature |
| `Torque` | `float64` | 0 | 577 | Model Input Feature |
| `Tool wear` | `int64` | 0 | 246 | Model Input Feature |
| `Machine failure` | `int64` | 0 | 2 | Target |
| `TWF` | `int64` | 0 | 2 | Failure-Mode Flag (Exclude: Leakage) |
| `HDF` | `int64` | 0 | 2 | Failure-Mode Flag (Exclude: Leakage) |
| `PWF` | `int64` | 0 | 2 | Failure-Mode Flag (Exclude: Leakage) |
| `OSF` | `int64` | 0 | 2 | Failure-Mode Flag (Exclude: Leakage) |
| `RNF` | `int64` | 0 | 2 | Failure-Mode Flag (Exclude: Leakage) |

---

## 3. Descriptive Statistics (Numeric Sensor Features)

| Index | count | mean | std | min | 25% | 50% | 75% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Air temperature | 10000.000 | 300.005 | 2.000 | 295.300 | 298.300 | 300.100 | 301.500 | 304.500 |
| Process temperature | 10000.000 | 310.006 | 1.484 | 305.700 | 308.800 | 310.100 | 311.100 | 313.800 |
| Rotational speed | 10000.000 | 1538.776 | 179.284 | 1168.000 | 1423.000 | 1503.000 | 1612.000 | 2886.000 |
| Torque | 10000.000 | 39.987 | 9.969 | 3.800 | 33.200 | 40.100 | 46.800 | 76.600 |
| Tool wear | 10000.000 | 107.951 | 63.654 | 0.000 | 53.000 | 108.000 | 162.000 | 253.000 |

---

## 4. Target Distribution & Class Imbalance (`Machine failure`)

| Class | Label | Count | Percentage |
| --- | --- | --- | --- |
| Healthy | `0` | 9,661 | 96.61% |
| Failure | `1` | 339 | 3.39% |

- **Healthy-to-Failure Imbalance Ratio:** **28.50 : 1**
- **Implication:** Stratified train/validation/test splitting, imbalance-aware training (`class_weight` / sample weighting), and validation-derived probability thresholds are essential.

---

## 5. Machine Type Breakdown (`Type`: L, M, H)

| Type | Total Records | Share (%) | Failures | Failure Rate (%) |
| --- | --- | --- | --- | --- |
| L | 6000.000 | 60.000 | 235.000 | 3.917 |
| M | 2997.000 | 29.970 | 83.000 | 2.769 |
| H | 1003.000 | 10.030 | 21.000 | 2.094 |

- **Observation:** Low-quality variants (`L`) account for 60% of machines and show the highest failure rate (3.92%), followed by Medium (`M`, 2.77%) and High (`H`, 2.09%).

---

## 6. Sensor Features vs. `Machine failure`

| Sensor Feature | Healthy Mean | Failure Mean | Mean Diff (Fail - Healthy) | Healthy Median | Failure Median |
| --- | --- | --- | --- | --- | --- |
| `Air temperature` | 299.97 | 300.89 | +0.91 | 300.00 | 301.60 |
| `Process temperature` | 310.00 | 310.29 | +0.29 | 310.00 | 310.40 |
| `Rotational speed` | 1540.26 | 1496.49 | -43.77 | 1507.00 | 1365.00 |
| `Torque` | 39.63 | 50.17 | +10.54 | 39.90 | 53.70 |
| `Tool wear` | 106.69 | 143.78 | +37.09 | 107.00 | 165.00 |

**Key patterns observed (descriptive, not causal proof):**
- **Higher `Torque` and lower `Rotational speed`:** Failing records show higher average torque and lower average rotational speed, consistent with mechanical overstrain and power-related failures.
- **Higher `Tool wear`:** Failing records show noticeably higher average and median tool wear, reflecting wear-out and overstrain risk at high wear levels.
- **Narrower temperature spread:** `Air temperature` and `Process temperature` are strongly correlated with each other (`r = 0.876`), and failures show slightly higher average `Air temperature`.

---

## 7. Correlation Analysis (Numeric Sensors & Target)

| Index | Air temperature | Process temperature | Rotational speed | Torque | Tool wear | Machine failure |
| --- | --- | --- | --- | --- | --- | --- |
| Air temperature | 1.000 | 0.876 | 0.023 | -0.014 | 0.014 | 0.083 |
| Process temperature | 0.876 | 1.000 | 0.019 | -0.014 | 0.013 | 0.036 |
| Rotational speed | 0.023 | 0.019 | 1.000 | -0.875 | 0.000 | -0.044 |
| Torque | -0.014 | -0.014 | -0.875 | 1.000 | -0.003 | 0.191 |
| Tool wear | 0.014 | 0.013 | 0.000 | -0.003 | 1.000 | 0.105 |
| Machine failure | 0.083 | 0.036 | -0.044 | 0.191 | 0.105 | 1.000 |

> **Note:** Correlation measures linear association only—it does not imply causation, and non-linear threshold effects (such as sharp failure boundaries) may have moderate linear correlation while still being strongly predictive.

---

## 8. Failure-Mode Labels (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) & Data Quality Nuances

| Failure Mode | Positive Count | Share of Dataset (%) |
| --- | --- | --- |
| `TWF` | 46 | 0.46% |
| `HDF` | 115 | 1.15% |
| `PWF` | 95 | 0.95% |
| `OSF` | 98 | 0.98% |
| `RNF` | 19 | 0.19% |

**Active failure modes per record (overlap count):**
- **0 active mode(s):** 9,652 rows
- **1 active mode(s):** 324 rows
- **2 active mode(s):** 23 rows
- **3 active mode(s):** 1 rows

**Important dataset behavior discovered:**
- **`RNF` (Random Failure) vs. `Machine failure`:** There are **18** records where `RNF == 1` yet `Machine failure == 0`.
- **Unattributed failures:** There are **9** records where `Machine failure == 1` yet all five sub-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) equal `0`.
- **Multi-mode overlaps:** Some failing records trigger 2 or 3 failure modes simultaneously, meaning the sum of individual mode counts exceeds the count of unique failing machines.

---

## 9. Limitations & Data Leakage Risks

1. **Synthetic Benchmark Dataset:** UCI AI4I 2020 is a synthetic dataset designed to mirror real industrial milling processes. Thresholds and patterns reflect simulated physics rather than noisy multi-year factory telemetry.
2. **Row-Independent Records (No Time-Series Sequence Guaranteed):** Although `UID` increments sequentially and `Tool wear` resets across runs, `Machine failure` is modeled from instantaneous operating state rather than lagging temporal windows.
3. **Critical Target Leakage Risk (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`):** These five columns represent specific failure diagnoses recorded when failure occurs. Including any of them as model inputs would leak the target and inflate metrics artificially.
4. **Identifier Leakage Risk (`UID`, `Product ID`):** `Product ID` embeds the `L/M/H` prefix already captured by `Type`, and unique identifiers must be dropped so models cannot memorize row order.
5. **Feature Engineering Neutrality:** While domain relationships exist (e.g., temperature difference or mechanical power), whether engineered features actually improve predictive performance must be tested empirically in Phase 3 without assuming gains ahead of validation.

---

## 10. Generated Visualizations (`ml/reports/eda_plots/`)

- `01_failure_class_distribution.png`
- `02_machine_type_distribution.png`
- `03_sensor_feature_distributions.png`
- `04_sensors_by_failure_class.png`
- `05_correlation_heatmap.png`
- `06_failure_mode_distribution.png`
