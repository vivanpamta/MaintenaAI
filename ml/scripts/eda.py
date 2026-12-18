"""Exploratory Data Analysis (EDA) for the UCI AI4I 2020 dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = REPO_ROOT / "ml" / "data" / "raw" / "ai4i2020.csv"
DEFAULT_REPORT_PATH = REPO_ROOT / "ml" / "reports" / "eda_report.md"
DEFAULT_PLOTS_DIR = REPO_ROOT / "ml" / "reports" / "eda_plots"

ID_COLUMNS = ["UID", "Product ID"]
TARGET_COLUMN = "Machine failure"
FAILURE_MODE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
NUMERIC_SENSOR_COLUMNS = [
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
]
CATEGORICAL_FEATURE = "Type"

sns.set_theme(style="whitegrid", context="notebook")


def load_dataset(data_path: Path) -> pd.DataFrame:
    """Load the raw dataset read-only."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    return pd.read_csv(data_path)


def compute_eda_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute all EDA tables and summary metrics without modifying df."""
    missing_per_col = df.isna().sum().to_dict()
    duplicate_rows = int(df.duplicated().sum())
    unique_uid = int(df["UID"].nunique())
    unique_product_id = int(df["Product ID"].nunique())

    target_counts = df[TARGET_COLUMN].value_counts().sort_index()
    healthy_count = int(target_counts.get(0, 0))
    failure_count = int(target_counts.get(1, 0))
    total_rows = len(df)
    healthy_pct = healthy_count / total_rows * 100.0
    failure_pct = failure_count / total_rows * 100.0
    imbalance_ratio = healthy_count / failure_count if failure_count else float("inf")

    # Machine type breakdown
    type_summary = (
        df.groupby(CATEGORICAL_FEATURE)[TARGET_COLUMN]
        .agg(total="count", failures="sum", failure_rate="mean")
        .reindex(["L", "M", "H"])
    )
    type_summary["share_pct"] = type_summary["total"] / total_rows * 100.0
    type_summary["failure_pct"] = type_summary["failure_rate"] * 100.0

    # Sensor stats overall & by failure class
    numeric_desc = df[NUMERIC_SENSOR_COLUMNS].describe().T
    sensor_by_failure = df.groupby(TARGET_COLUMN)[NUMERIC_SENSOR_COLUMNS].agg(
        ["mean", "median", "std", "min", "max"]
    )

    # Failure modes & overlaps
    mode_counts = df[FAILURE_MODE_COLUMNS].sum().astype(int).to_dict()
    mode_sum_per_row = df[FAILURE_MODE_COLUMNS].sum(axis=1)
    overlap_counts = mode_sum_per_row.value_counts().sort_index().to_dict()

    # Cross-check Machine failure vs 5 failure modes
    any_mode = (mode_sum_per_row > 0).astype(int)
    discrepancy_ct = pd.crosstab(df[TARGET_COLUMN], any_mode, rownames=["Machine failure"], colnames=["Any failure mode"])
    rnf_only_no_failure = int(
        ((df["RNF"] == 1) & (df[TARGET_COLUMN] == 0)).sum()
    )
    failure_with_no_submode = int(
        ((df[TARGET_COLUMN] == 1) & (mode_sum_per_row == 0)).sum()
    )

    # Co-occurrence matrix among the 5 failure modes
    mode_cooccurrence = df[FAILURE_MODE_COLUMNS].T.dot(df[FAILURE_MODE_COLUMNS])

    # Correlations with Machine failure (numeric features only)
    corr_cols = NUMERIC_SENSOR_COLUMNS + [TARGET_COLUMN]
    corr_matrix = df[corr_cols].corr(numeric_only=True)

    return {
        "total_rows": total_rows,
        "total_cols": df.shape[1],
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_per_col": {k: int(v) for k, v in missing_per_col.items()},
        "duplicate_rows": duplicate_rows,
        "unique_uid": unique_uid,
        "unique_product_id": unique_product_id,
        "healthy_count": healthy_count,
        "failure_count": failure_count,
        "healthy_pct": healthy_pct,
        "failure_pct": failure_pct,
        "imbalance_ratio": imbalance_ratio,
        "type_summary": type_summary,
        "numeric_desc": numeric_desc,
        "sensor_by_failure": sensor_by_failure,
        "mode_counts": mode_counts,
        "overlap_counts": {int(k): int(v) for k, v in overlap_counts.items()},
        "discrepancy_ct": discrepancy_ct,
        "rnf_only_no_failure": rnf_only_no_failure,
        "failure_with_no_submode": failure_with_no_submode,
        "mode_cooccurrence": mode_cooccurrence,
        "corr_matrix": corr_matrix,
    }


def plot_failure_class_distribution(df: pd.DataFrame, plots_dir: Path) -> Path:
    """Plot Machine failure class imbalance."""
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    labels = ["Healthy (0)", "Failure (1)"]
    colors = ["#10b981", "#ef4444"]

    fig, ax = plt.subplots(figsize=(7, 4.8))
    bars = ax.bar(labels, [counts[0], counts[1]], color=colors, width=0.52, edgecolor="#1e293b", linewidth=0.6)
    total = len(df)
    for bar, count in zip(bars, [counts[0], counts[1]]):
        pct = count / total * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.015,
            f"{count:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Machine Failure Class Distribution (n = 10,000)", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Record Count")
    ax.set_ylim(0, max(counts) * 1.15)
    fig.tight_layout()

    out_path = plots_dir / "01_failure_class_distribution.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_machine_type_distribution(type_summary: pd.DataFrame, plots_dir: Path) -> Path:
    """Plot record counts and failure rates across machine types L, M, H."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    types = type_summary.index.tolist()
    palette = ["#3b82f6", "#6366f1", "#0f766e"]

    bars1 = axes[0].bar(types, type_summary["total"], color=palette, width=0.5, edgecolor="#1e293b", linewidth=0.6)
    for bar, val, pct in zip(bars1, type_summary["total"], type_summary["share_pct"]):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 120,
            f"{int(val):,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )
    axes[0].set_title("Machine Type Count (L / M / H)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Total Records")
    axes[0].set_ylim(0, type_summary["total"].max() * 1.18)

    bars2 = axes[1].bar(types, type_summary["failure_pct"], color="#f59e0b", width=0.5, edgecolor="#1e293b", linewidth=0.6)
    for bar, rate, fails in zip(bars2, type_summary["failure_pct"], type_summary["failures"]):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.12,
            f"{rate:.2f}%\n({int(fails)} fails)",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )
    axes[1].set_title("Failure Rate by Machine Type", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Failure Rate (%)")
    axes[1].set_ylim(0, type_summary["failure_pct"].max() * 1.25)

    fig.suptitle("Machine Type Distribution & Failure Rates", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()

    out_path = plots_dir / "02_machine_type_distribution.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_sensor_distributions(df: pd.DataFrame, plots_dir: Path) -> Path:
    """Plot histograms with KDE for the five numeric sensor features."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    flat_axes = axes.flatten()

    units = {
        "Air temperature": "K",
        "Process temperature": "K",
        "Rotational speed": "rpm",
        "Torque": "Nm",
        "Tool wear": "min",
    }

    for idx, col in enumerate(NUMERIC_SENSOR_COLUMNS):
        ax = flat_axes[idx]
        sns.histplot(df[col], bins=30, kde=True, ax=ax, color="#4f46e5", edgecolor="white")
        ax.set_title(f"{col} ({units[col]})", fontsize=11, fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Frequency")

    flat_axes[-1].axis("off")
    fig.suptitle("Sensor Feature Distributions", fontsize=14, fontweight="bold")
    fig.tight_layout()

    out_path = plots_dir / "03_sensor_feature_distributions.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_sensors_by_failure(df: pd.DataFrame, plots_dir: Path) -> Path:
    """Plot boxplots comparing sensor distributions by Machine failure class."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.2))
    flat_axes = axes.flatten()
    plot_df = df.copy()
    plot_df["Status"] = plot_df[TARGET_COLUMN].map({0: "Healthy (0)", 1: "Failure (1)"})
    palette = {"Healthy (0)": "#10b981", "Failure (1)": "#ef4444"}

    for idx, col in enumerate(NUMERIC_SENSOR_COLUMNS):
        ax = flat_axes[idx]
        sns.boxplot(
            data=plot_df,
            x="Status",
            y=col,
            hue="Status",
            palette=palette,
            legend=False,
            ax=ax,
            width=0.5,
        )
        ax.set_title(f"{col} by Failure Status", fontsize=11, fontweight="bold")
        ax.set_xlabel("")

    # Use 6th subplot for Type vs Machine failure stacked proportions
    ax_type = flat_axes[-1]
    ct = pd.crosstab(df["Type"], df[TARGET_COLUMN], normalize="index").reindex(["L", "M", "H"]) * 100
    ct.plot(kind="bar", stacked=True, color=["#10b981", "#ef4444"], ax=ax_type, width=0.5)
    ax_type.set_title("Failure Share by Machine Type (%)", fontsize=11, fontweight="bold")
    ax_type.set_ylabel("Percentage (%)")
    ax_type.set_xlabel("Machine Type")
    ax_type.legend(["Healthy (0)", "Failure (1)"], loc="lower right", fontsize=8.5)
    ax_type.tick_params(axis="x", rotation=0)

    fig.suptitle("Input Features vs. Machine Failure", fontsize=14, fontweight="bold")
    fig.tight_layout()

    out_path = plots_dir / "04_sensors_by_failure_class.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_correlation_heatmap(corr_matrix: pd.DataFrame, plots_dir: Path) -> Path:
    """Plot Pearson correlation heatmap for numeric sensors and Machine failure."""
    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".3f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Correlation Heatmap (Numeric Sensors & Machine failure)", fontsize=12.5, fontweight="bold", pad=12)
    fig.tight_layout()

    out_path = plots_dir / "05_correlation_heatmap.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_failure_modes(metrics: dict[str, Any], plots_dir: Path) -> Path:
    """Plot failure-mode counts and multi-mode overlap distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    mode_counts = metrics["mode_counts"]
    modes = list(mode_counts.keys())
    values = list(mode_counts.values())
    bars = axes[0].bar(modes, values, color="#6366f1", width=0.52, edgecolor="#1e293b", linewidth=0.6)
    for bar, val in zip(bars, values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            f"{val}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    axes[0].set_title("Individual Failure Mode Counts (Out of 10,000)", fontsize=11.5, fontweight="bold")
    axes[0].set_ylabel("Positive Record Count")
    axes[0].set_ylim(0, max(values) * 1.18)

    # Overlap counts among rows that have >=1 failure mode flag
    overlap_nonzero = {k: v for k, v in metrics["overlap_counts"].items() if k > 0}
    ov_labels = [f"{k} mode(s)" for k in overlap_nonzero.keys()]
    ov_vals = list(overlap_nonzero.values())
    bars2 = axes[1].bar(ov_labels, ov_vals, color="#ec4899", width=0.48, edgecolor="#1e293b", linewidth=0.6)
    for bar, val in zip(bars2, ov_vals):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 4,
            f"{val}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    axes[1].set_title("Active Failure Modes per Flagged Row (Overlap)", fontsize=11.5, fontweight="bold")
    axes[1].set_ylabel("Row Count")
    axes[1].set_ylim(0, max(ov_vals) * 1.18)

    fig.suptitle("Failure-Mode Distribution & Overlaps (Target-Leakage Columns)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()

    out_path = plots_dir / "06_failure_mode_distribution.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def df_to_markdown_table(df: pd.DataFrame) -> str:
    """Format a DataFrame cleanly as a GitHub-flavored Markdown table."""
    headers = [str(df.index.name or "Index")] + [str(col) for col in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for idx, row in df.iterrows():
        formatted = []
        for val in row:
            if isinstance(val, (float, np.floating)):
                formatted.append(f"{val:.3f}")
            else:
                formatted.append(str(val))
        lines.append("| " + " | ".join([str(idx)] + formatted) + " |")
    return "\n".join(lines)


def write_eda_report(
    df: pd.DataFrame,
    metrics: dict[str, Any],
    plot_paths: list[Path],
    report_path: Path,
) -> None:
    """Write a comprehensive, accessible Markdown EDA report."""
    report_path.parent.mkdir(parents=True, exist_ok=True)

    schema_rows = []
    for col in df.columns:
        role = (
            "Identifier (Exclude)"
            if col in ID_COLUMNS
            else "Target"
            if col == TARGET_COLUMN
            else "Failure-Mode Flag (Exclude: Leakage)"
            if col in FAILURE_MODE_COLUMNS
            else "Model Input Feature"
        )
        schema_rows.append(
            f"| `{col}` | `{metrics['dtypes'][col]}` | {metrics['missing_per_col'][col]} | {df[col].nunique()} | {role} |"
        )
    schema_table = "\n".join(
        ["| Column | Dtype | Missing | Unique Values | ML Role |", "| --- | --- | --- | --- | --- |"]
        + schema_rows
    )

    desc_table = df_to_markdown_table(
        metrics["numeric_desc"][["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
    )

    type_df = metrics["type_summary"][["total", "share_pct", "failures", "failure_pct"]].copy()
    type_df.columns = ["Total Records", "Share (%)", "Failures", "Failure Rate (%)"]
    type_df["Total Records"] = type_df["Total Records"].astype(int)
    type_df["Failures"] = type_df["Failures"].astype(int)
    type_table = df_to_markdown_table(type_df)

    # Sensor mean/median comparison table by Machine failure
    comp_rows = []
    sbf = metrics["sensor_by_failure"]
    for col in NUMERIC_SENSOR_COLUMNS:
        h_mean = sbf.loc[0, (col, "mean")]
        f_mean = sbf.loc[1, (col, "mean")]
        h_med = sbf.loc[0, (col, "median")]
        f_med = sbf.loc[1, (col, "median")]
        diff = f_mean - h_mean
        comp_rows.append(
            f"| `{col}` | {h_mean:.2f} | {f_mean:.2f} | {diff:+.2f} | {h_med:.2f} | {f_med:.2f} |"
        )
    sensor_comp_table = "\n".join(
        [
            "| Sensor Feature | Healthy Mean | Failure Mean | Mean Diff (Fail - Healthy) | Healthy Median | Failure Median |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        + comp_rows
    )

    mode_rows = []
    for mode in FAILURE_MODE_COLUMNS:
        cnt = metrics["mode_counts"][mode]
        pct = cnt / metrics["total_rows"] * 100.0
        mode_rows.append(f"| `{mode}` | {cnt} | {pct:.2f}% |")
    mode_table = "\n".join(
        ["| Failure Mode | Positive Count | Share of Dataset (%) |", "| --- | --- | --- |"]
        + mode_rows
    )

    overlap_lines = [
        f"- **{k} active mode(s):** {v:,} rows"
        for k, v in sorted(metrics["overlap_counts"].items())
    ]

    corr_table = df_to_markdown_table(metrics["corr_matrix"])
    plot_links = "\n".join(f"- `{p.name}`" for p in plot_paths)

    content = f"""# Exploratory Data Analysis (EDA) Report — UCI AI4I 2020 Dataset

**Source File:** `ml/data/raw/ai4i2020.csv` (read-only, unmodified)  
**Dataset Shape:** {metrics['total_rows']:,} rows × {metrics['total_cols']} columns

---

## 1. Executive Summary

- The dataset is **clean with zero missing values** and **zero duplicate rows or identifiers** (`UID` and `Product ID` each have 10,000 unique values).
- **`Machine failure` is strongly imbalanced:** only **{metrics['failure_count']:,} failures ({metrics['failure_pct']:.2f}%)** versus **{metrics['healthy_count']:,} healthy records ({metrics['healthy_pct']:.2f}%)** (~{metrics['imbalance_ratio']:.1f}:1 healthy-to-failure ratio).
- **Accuracy alone would be misleading** in modeling (predicting "no failure" for every machine achieves {metrics['healthy_pct']:.2f}% accuracy while catching 0% of failures). Phase 3 must prioritize **Recall, Precision, F1-score, and PR-AUC**.
- **Failure-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) must be strictly excluded** from input features because they reveal failure outcomes directly (target leakage).

---

## 2. Schema, Data Types & Integrity Check

- **Total rows:** {metrics['total_rows']:,}
- **Total columns:** {metrics['total_cols']}
- **Missing values across all columns:** {sum(metrics['missing_per_col'].values())}
- **Exact duplicate rows:** {metrics['duplicate_rows']}
- **Unique `UID`:** {metrics['unique_uid']:,}
- **Unique `Product ID`:** {metrics['unique_product_id']:,}

{schema_table}

---

## 3. Descriptive Statistics (Numeric Sensor Features)

{desc_table}

---

## 4. Target Distribution & Class Imbalance (`Machine failure`)

| Class | Label | Count | Percentage |
| --- | --- | --- | --- |
| Healthy | `0` | {metrics['healthy_count']:,} | {metrics['healthy_pct']:.2f}% |
| Failure | `1` | {metrics['failure_count']:,} | {metrics['failure_pct']:.2f}% |

- **Healthy-to-Failure Imbalance Ratio:** **{metrics['imbalance_ratio']:.2f} : 1**
- **Implication:** Stratified train/validation/test splitting, imbalance-aware training (`class_weight` / sample weighting), and validation-derived probability thresholds are essential.

---

## 5. Machine Type Breakdown (`Type`: L, M, H)

{type_table}

- **Observation:** Low-quality variants (`L`) account for 60% of machines and show the highest failure rate ({type_df.loc['L', 'Failure Rate (%)']:.2f}%), followed by Medium (`M`, {type_df.loc['M', 'Failure Rate (%)']:.2f}%) and High (`H`, {type_df.loc['H', 'Failure Rate (%)']:.2f}%).

---

## 6. Sensor Features vs. `Machine failure`

{sensor_comp_table}

**Key patterns observed (descriptive, not causal proof):**
- **Higher `Torque` and lower `Rotational speed`:** Failing records show higher average torque and lower average rotational speed, consistent with mechanical overstrain and power-related failures.
- **Higher `Tool wear`:** Failing records show noticeably higher average and median tool wear, reflecting wear-out and overstrain risk at high wear levels.
- **Narrower temperature spread:** `Air temperature` and `Process temperature` are strongly correlated with each other (`r = {metrics['corr_matrix'].loc['Air temperature', 'Process temperature']:.3f}`), and failures show slightly higher average `Air temperature`.

---

## 7. Correlation Analysis (Numeric Sensors & Target)

{corr_table}

> **Note:** Correlation measures linear association only—it does not imply causation, and non-linear threshold effects (such as sharp failure boundaries) may have moderate linear correlation while still being strongly predictive.

---

## 8. Failure-Mode Labels (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) & Data Quality Nuances

{mode_table}

**Active failure modes per record (overlap count):**
{chr(10).join(overlap_lines)}

**Important dataset behavior discovered:**
- **`RNF` (Random Failure) vs. `Machine failure`:** There are **{metrics['rnf_only_no_failure']}** records where `RNF == 1` yet `Machine failure == 0`.
- **Unattributed failures:** There are **{metrics['failure_with_no_submode']}** records where `Machine failure == 1` yet all five sub-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) equal `0`.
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

{plot_links}
"""
    report_path.write_text(content, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Run Phase 2B EDA on UCI AI4I 2020.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--plots-dir", type=Path, default=DEFAULT_PLOTS_DIR)
    return parser.parse_args()


def main() -> None:
    """Execute read-only EDA, save plots, and generate Markdown report."""
    args = parse_args()
    args.plots_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(args.data)
    metrics = compute_eda_metrics(df)

    plot_paths = [
        plot_failure_class_distribution(df, args.plots_dir),
        plot_machine_type_distribution(metrics["type_summary"], args.plots_dir),
        plot_sensor_distributions(df, args.plots_dir),
        plot_sensors_by_failure(df, args.plots_dir),
        plot_correlation_heatmap(metrics["corr_matrix"], args.plots_dir),
        plot_failure_modes(metrics, args.plots_dir),
    ]

    write_eda_report(df, metrics, plot_paths, args.report)

    print("=== Phase 2B EDA Completed ===")
    print(f"Dataset:        {args.data} ({metrics['total_rows']}x{metrics['total_cols']})")
    print(f"Healthy (0):    {metrics['healthy_count']} ({metrics['healthy_pct']:.2f}%)")
    print(f"Failure (1):    {metrics['failure_count']} ({metrics['failure_pct']:.2f}%)")
    print(f"RNF=1 & MF=0:   {metrics['rnf_only_no_failure']}")
    print(f"MF=1 & no mode: {metrics['failure_with_no_submode']}")
    print(f"Report saved:   {args.report}")
    print(f"Plots saved:    {args.plots_dir} ({len(plot_paths)} files)")


if __name__ == "__main__":
    main()
