"""Phase 3C: Feature engineering experiments (6 original vs 6 original + 2 derived)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.scripts.download_data import compute_sha256
from ml.scripts.prepare_data import (
    CATEGORICAL_FEATURES,
    DEFAULT_DATA_PATH,
    EXCLUDED_COLUMNS,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    RANDOM_SEED,
    TARGET_COLUMN,
    create_stratified_splits,
    extract_features_and_target,
    load_raw_dataset,
)
from ml.scripts.train_models import (
    build_model_pipeline,
    evaluate_model_on_validation,
    get_baseline_models,
)

DEFAULT_METRICS_JSON = REPO_ROOT / "ml" / "reports" / "feature_experiments.json"
DEFAULT_REPORT_MD = REPO_ROOT / "ml" / "reports" / "feature_experiments.md"
DEFAULT_PLOTS_DIR = REPO_ROOT / "ml" / "reports" / "phase_3c_plots"

ENGINEERED_FEATURES = ["temp_diff_k", "power_proxy_w"]
ENGINEERED_FORMULAS = {
    "temp_diff_k": "Process temperature - Air temperature",
    "power_proxy_w": "Torque * Rotational speed",
}

sns.set_theme(style="whitegrid", context="notebook")


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add experimental derived features without altering the 6 original inputs."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "DomainFeatureEngineer":
        """Validate expected input columns; stateless fit."""
        missing = [col for col in FEATURE_COLUMNS if col not in X.columns]
        if missing:
            raise ValueError(f"Missing required input columns: {missing}")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Compute temp_diff_k and power_proxy_w consistently from raw inputs."""
        df_out = X[FEATURE_COLUMNS].copy()
        df_out["temp_diff_k"] = df_out["Process temperature"] - df_out["Air temperature"]
        df_out["power_proxy_w"] = df_out["Torque"] * df_out["Rotational speed"]
        return df_out

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return output column names in order."""
        return np.asarray(FEATURE_COLUMNS + ENGINEERED_FEATURES, dtype=object)


def build_engineered_preprocessor() -> ColumnTransformer:
    """Build preprocessor for the 6 original features plus 2 engineered numeric features."""
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
            ("num", numeric_pipeline, NUMERIC_FEATURES + ENGINEERED_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_engineered_model_pipeline(estimator: Any) -> Pipeline:
    """Combine feature engineering, preprocessing, and classifier in one Pipeline."""
    return Pipeline(
        steps=[
            ("feature_engineer", DomainFeatureEngineer()),
            ("preprocessor", build_engineered_preprocessor()),
            ("classifier", estimator),
        ]
    )


def run_feature_experiments(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    random_state: int = RANDOM_SEED,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, np.ndarray]]]:
    """Run all 4 baseline models on Experiment A and Experiment B using train/val only."""
    if list(X_train.columns) != FEATURE_COLUMNS or list(X_val.columns) != FEATURE_COLUMNS:
        raise ValueError(f"Expected strictly the 6 original features: {FEATURE_COLUMNS}")

    experiments = [
        ("A", "Original (6 features)", build_model_pipeline, FEATURE_COLUMNS),
        (
            "B",
            "Engineered (6 + 2 features)",
            build_engineered_model_pipeline,
            FEATURE_COLUMNS + ENGINEERED_FEATURES,
        ),
    ]

    runs: list[dict[str, Any]] = []
    curves_map: dict[tuple[str, str], dict[str, np.ndarray]] = {}

    for exp_id, exp_label, pipeline_builder, active_features in experiments:
        for model_name, estimator in get_baseline_models(random_state=random_state).items():
            pipeline = pipeline_builder(estimator)
            pipeline.fit(X_train, y_train)

            preprocessor = pipeline.named_steps["preprocessor"]
            scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]
            fitted_samples = int(np.asarray(scaler.n_samples_seen_).ravel()[0])
            if fitted_samples != len(X_train):
                raise AssertionError(
                    f"{exp_id}/{model_name} fitted on {fitted_samples} rows instead of {len(X_train)}."
                )

            metrics, curves = evaluate_model_on_validation(pipeline, X_val, y_val)
            curves_map[(exp_id, model_name)] = curves
            transformed_names = [str(n) for n in preprocessor.get_feature_names_out()]

            runs.append(
                {
                    "experiment": exp_id,
                    "experiment_label": exp_label,
                    "model_name": model_name,
                    "estimator_class": estimator.__class__.__name__,
                    "input_feature_count": len(active_features),
                    "transformed_feature_count": len(transformed_names),
                    "hyperparameters": estimator.get_params(),
                    "metrics": metrics,
                }
            )

    return runs, curves_map


def build_per_model_comparison(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pair Experiment A and Experiment B results per model and compute exact deltas."""
    by_key = {(r["experiment"], r["model_name"]): r for r in runs}
    model_names = [r["model_name"] for r in runs if r["experiment"] == "A"]
    comparisons: list[dict[str, Any]] = []

    for model_name in model_names:
        m_a = by_key[("A", model_name)]["metrics"]
        m_b = by_key[("B", model_name)]["metrics"]
        comparisons.append(
            {
                "model_name": model_name,
                "A": m_a,
                "B": m_b,
                "deltas_b_minus_a": {
                    "accuracy": round(m_b["accuracy"] - m_a["accuracy"], 4),
                    "precision": round(m_b["precision"] - m_a["precision"], 4),
                    "recall": round(m_b["recall"] - m_a["recall"], 4),
                    "f1": round(m_b["f1"] - m_a["f1"], 4),
                    "roc_auc": round(m_b["roc_auc"] - m_a["roc_auc"], 4),
                    "pr_auc": round(m_b["pr_auc"] - m_a["pr_auc"], 4),
                    "false_negatives": int(m_b["false_negatives"] - m_a["false_negatives"]),
                    "false_positives": int(m_b["false_positives"] - m_a["false_positives"]),
                },
            }
        )
    return comparisons


def plot_pr_auc_comparison(comparisons: list[dict[str, Any]], plots_dir: Path) -> Path:
    """Plot PR-AUC across all 8 runs (Experiment A vs Experiment B)."""
    models = [c["model_name"] for c in comparisons]
    vals_a = [c["A"]["pr_auc"] for c in comparisons]
    vals_b = [c["B"]["pr_auc"] for c in comparisons]
    x = np.arange(len(models))
    width = 0.34

    fig, ax = plt.subplots(figsize=(10, 5.2))
    bars_a = ax.bar(x - width / 2, vals_a, width, label="Exp A: Original (6)", color="#64748b", edgecolor="#1e293b", linewidth=0.5)
    bars_b = ax.bar(x + width / 2, vals_b, width, label="Exp B: Engineered (6 + 2)", color="#4f46e5", edgecolor="#1e293b", linewidth=0.5)

    for bar, val in list(zip(bars_a, vals_a)) + list(zip(bars_b, vals_b)):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015, f"{val:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Validation PR-AUC")
    ax.set_title("Validation PR-AUC: Experiment A (Original) vs. Experiment B (Engineered)", fontsize=12.5, fontweight="bold")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()

    out_path = plots_dir / "01_pr_auc_comparison_a_vs_b.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_recall_f1_comparison(comparisons: list[dict[str, Any]], plots_dir: Path) -> Path:
    """Plot Recall and F1 comparison across Experiment A and Experiment B."""
    models = [c["model_name"] for c in comparisons]
    x = np.arange(len(models))
    width = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    panels = [("recall", "Validation Recall (Failure Detection)"), ("f1", "Validation F1-Score")]

    for ax, (metric_key, title) in zip(axes, panels):
        vals_a = [c["A"][metric_key] for c in comparisons]
        vals_b = [c["B"][metric_key] for c in comparisons]
        bars_a = ax.bar(x - width / 2, vals_a, width, label="Exp A: Original (6)", color="#94a3b8", edgecolor="#1e293b", linewidth=0.5)
        bars_b = ax.bar(x + width / 2, vals_b, width, label="Exp B: Engineered (6 + 2)", color="#10b981", edgecolor="#1e293b", linewidth=0.5)
        for bar, val in list(zip(bars_a, vals_a)) + list(zip(bars_b, vals_b)):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=12, fontsize=9.5, fontweight="bold")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.legend(loc="upper left", frameon=True, fontsize=8.5)

    fig.suptitle("Recall & F1-Score Comparison: Experiment A vs. Experiment B", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()

    out_path = plots_dir / "02_recall_f1_comparison_a_vs_b.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_pr_curves_comparison(
    comparisons: list[dict[str, Any]],
    curves_map: dict[tuple[str, str], dict[str, np.ndarray]],
    positive_rate: float,
    plots_dir: Path,
) -> Path:
    """Plot 2x2 PR curves comparing Experiment A vs Experiment B per model."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9))
    flat_axes = axes.flatten()

    for ax, comp in zip(flat_axes, comparisons):
        name = comp["model_name"]
        c_a = curves_map[("A", name)]
        c_b = curves_map[("B", name)]
        ax.plot(c_a["pr_recall"], c_a["pr_precision"], lw=2.0, linestyle="--", color="#64748b", label=f"Exp A (PR-AUC={comp['A']['pr_auc']:.4f})")
        ax.plot(c_b["pr_recall"], c_b["pr_precision"], lw=2.2, color="#4f46e5", label=f"Exp B (PR-AUC={comp['B']['pr_auc']:.4f})")
        ax.axhline(y=positive_rate, color="#cbd5e1", linestyle=":", lw=1.2)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.05)
        ax.set_title(name, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend(loc="lower left", fontsize=8.5, frameon=True)

    fig.suptitle("Validation Precision-Recall Curves: Experiment A vs. Experiment B", fontsize=13.5, fontweight="bold")
    fig.tight_layout()

    out_path = plots_dir / "03_pr_curves_a_vs_b.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_fp_fn_tradeoff(comparisons: list[dict[str, Any]], plots_dir: Path) -> Path:
    """Plot False Negatives and False Positives across Experiment A and Experiment B."""
    models = [c["model_name"] for c in comparisons]
    x = np.arange(len(models))
    width = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    panels = [
        ("false_negatives", "False Negatives (Missed Failures — Lower is Better)", "#ef4444"),
        ("false_positives", "False Positives (False Alarms — Lower is Better)", "#f59e0b"),
    ]

    for ax, (key, title, color_b) in zip(axes, panels):
        vals_a = [c["A"][key] for c in comparisons]
        vals_b = [c["B"][key] for c in comparisons]
        bars_a = ax.bar(x - width / 2, vals_a, width, label="Exp A: Original (6)", color="#94a3b8", edgecolor="#1e293b", linewidth=0.5)
        bars_b = ax.bar(x + width / 2, vals_b, width, label="Exp B: Engineered (6 + 2)", color=color_b, edgecolor="#1e293b", linewidth=0.5)
        for bar, val in list(zip(bars_a, vals_a)) + list(zip(bars_b, vals_b)):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6, f"{val}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=12, fontsize=9.5, fontweight="bold")
        ax.set_ylim(0, max(vals_a + vals_b) * 1.2 + 2)
        ax.set_ylabel("Count (out of 2,000 validation rows)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(loc="upper right", frameon=True, fontsize=8.5)

    fig.suptitle("False Negative & False Positive Trade-Offs (Threshold = 0.50)", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()

    out_path = plots_dir / "04_fp_fn_tradeoff_a_vs_b.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def write_experiments_markdown(
    payload: dict[str, Any],
    plot_paths: list[Path],
    report_path: Path,
) -> None:
    """Write a factual Markdown report comparing Experiment A vs Experiment B."""
    runs = payload["runs"]
    comparisons = payload["per_model_comparison"]
    best = payload["best_results"]

    all_rows = []
    for r in runs:
        m = r["metrics"]
        cm = m["confusion_matrix"]
        all_rows.append(
            f"| Exp {r['experiment']} | {r['model_name']} | {r['input_feature_count']} | "
            f"{m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | "
            f"{m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {cm['tp']} | {cm['tn']} | {cm['fp']} | {cm['fn']} |"
        )
    all_table = "\n".join(
        [
            "| Exp | Model | Features | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TP | TN | FP | FN |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        + all_rows
    )

    delta_rows = []
    for c in comparisons:
        d = c["deltas_b_minus_a"]
        delta_rows.append(
            f"| {c['model_name']} | {c['A']['pr_auc']:.4f} -> {c['B']['pr_auc']:.4f} ({d['pr_auc']:+.4f}) | "
            f"{c['A']['recall']:.4f} -> {c['B']['recall']:.4f} ({d['recall']:+.4f}) | "
            f"{c['A']['f1']:.4f} -> {c['B']['f1']:.4f} ({d['f1']:+.4f}) | "
            f"{c['A']['precision']:.4f} -> {c['B']['precision']:.4f} ({d['precision']:+.4f}) | "
            f"{d['false_negatives']:+d} | {d['false_positives']:+d} |"
        )
    delta_table = "\n".join(
        [
            "| Model | PR-AUC (A -> B, Δ) | Recall (A -> B, Δ) | F1 (A -> B, Δ) | Precision (A -> B, Δ) | Δ FN | Δ FP |",
            "| --- | --- | --- | --- | --- | ---: | ---: |",
        ]
        + delta_rows
    )

    pr_improved = [c["model_name"] for c in comparisons if c["deltas_b_minus_a"]["pr_auc"] > 0]
    rec_improved = [c["model_name"] for c in comparisons if c["deltas_b_minus_a"]["recall"] > 0]
    f1_improved = [c["model_name"] for c in comparisons if c["deltas_b_minus_a"]["f1"] > 0]
    fp_increased = [c["model_name"] for c in comparisons if c["deltas_b_minus_a"]["false_positives"] > 0]

    plot_lines = "\n".join(f"- `{p.name}`" for p in plot_paths)

    content = f"""# Phase 3C — Feature Engineering Experiments Report

**Split & Seed:** Exact Phase 3A stratified split (`6,000` train / `2,000` validation, `random_state = {payload['random_seed']}`).  
**Test Set Accessed:** `{payload['test_set_accessed']}` (untouched).  
**Threshold / Weighting:** Default `0.50` threshold, no SMOTE, no class/sample weights, no hyperparameter tuning.

---

## 1. Feature Sets Compared

- **Experiment A — Original (6 features):** `{", ".join(FEATURE_COLUMNS)}`
- **Experiment B — Engineered (6 + 2 features):** Same 6 original features plus two experimental derived features computed inside `DomainFeatureEngineer`:
  - `temp_diff_k = Process temperature - Air temperature`
  - `power_proxy_w = Torque * Rotational speed`

*(Note: These derived features represent experimental numerical combinations for predictive testing, not proven physical measurements or causal indicators.)*

---

## 2. All Eight Validation Runs (`n = 2,000`, Failures = `68`)

{all_table}

---

## 3. Per-Model Comparison: Experiment A vs. Experiment B (`Δ = B - A`)

{delta_table}

---

## 4. Analytical Interpretation

- **Did engineered features improve PR-AUC?**
  - Improved in **{len(pr_improved)}/4** models ({", ".join(pr_improved) if pr_improved else "none"}).
- **Did they improve Recall or F1?**
  - Recall improved in **{len(rec_improved)}/4** models ({", ".join(rec_improved) if rec_improved else "none"}).
  - F1 improved in **{len(f1_improved)}/4** models ({", ".join(f1_improved) if f1_improved else "none"}).
- **Did they increase False Positives?**
  - False positives increased in **{len(fp_increased)}/4** models ({", ".join(fp_increased) if fp_increased else "none"}).
- **Consistency across models:**
  - Improvements were **{"consistent across all four models" if len(pr_improved) == 4 and len(f1_improved) == 4 else "model-specific rather than universal"}**; see exact per-model deltas above.
- **Best Validation Results Observed:**
  - **Best PR-AUC:** **Exp {best['best_pr_auc']['experiment']} — {best['best_pr_auc']['model_name']}** (`PR-AUC = {best['best_pr_auc']['metrics']['pr_auc']:.4f}`, `F1 = {best['best_pr_auc']['metrics']['f1']:.4f}`, `Recall = {best['best_pr_auc']['metrics']['recall']:.4f}`)
  - **Best F1-Score:** **Exp {best['best_f1']['experiment']} — {best['best_f1']['model_name']}** (`F1 = {best['best_f1']['metrics']['f1']:.4f}`, `PR-AUC = {best['best_f1']['metrics']['pr_auc']:.4f}`)
  - **Best Recall:** **Exp {best['best_recall']['experiment']} — {best['best_recall']['model_name']}** (`Recall = {best['best_recall']['metrics']['recall']:.4f}`, `FN = {best['best_recall']['metrics']['false_negatives']}`, `FP = {best['best_recall']['metrics']['false_positives']}`)

---

## 5. Generated Plots (`ml/reports/phase_3c_plots/`)

{plot_lines}
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(content, encoding="utf-8")


def run_all_feature_experiments(
    data_path: Path = DEFAULT_DATA_PATH,
    metrics_json_path: Path = DEFAULT_METRICS_JSON,
    report_md_path: Path = DEFAULT_REPORT_MD,
    plots_dir: Path = DEFAULT_PLOTS_DIR,
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Orchestrate Phase 3C experiments strictly on train and validation splits."""
    df = load_raw_dataset(data_path)
    X, y = extract_features_and_target(df)
    splits = create_stratified_splits(X, y, random_state=random_state)

    # Strictly isolate train & validation; never access splits.X_test or splits.y_test
    X_train, y_train = splits.X_train, splits.y_train
    X_val, y_val = splits.X_val, splits.y_val

    runs, curves_map = run_feature_experiments(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        random_state=random_state,
    )
    comparisons = build_per_model_comparison(runs)

    best_pr_auc = max(runs, key=lambda r: (r["metrics"]["pr_auc"], r["metrics"]["f1"]))
    best_f1 = max(runs, key=lambda r: (r["metrics"]["f1"], r["metrics"]["pr_auc"]))
    best_recall = max(runs, key=lambda r: (r["metrics"]["recall"], r["metrics"]["f1"]))

    plots_dir.mkdir(parents=True, exist_ok=True)
    val_pos_rate = float(y_val.mean())
    plot_paths = [
        plot_pr_auc_comparison(comparisons, plots_dir),
        plot_recall_f1_comparison(comparisons, plots_dir),
        plot_pr_curves_comparison(comparisons, curves_map, val_pos_rate, plots_dir),
        plot_fp_fn_tradeoff(comparisons, plots_dir),
    ]

    payload: dict[str, Any] = {
        "phase": "3C",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(data_path.relative_to(REPO_ROOT).as_posix())
        if data_path.is_relative_to(REPO_ROOT)
        else str(data_path),
        "dataset_sha256": compute_sha256(data_path),
        "random_seed": random_state,
        "classification_threshold": 0.50,
        "target_column": TARGET_COLUMN,
        "excluded_columns": EXCLUDED_COLUMNS,
        "test_set_accessed": False,
        "experiments": {
            "A": {
                "name": "Original (6 features)",
                "feature_columns": FEATURE_COLUMNS,
                "engineered_features": [],
            },
            "B": {
                "name": "Engineered (6 + 2 features)",
                "feature_columns": FEATURE_COLUMNS + ENGINEERED_FEATURES,
                "engineered_features": ENGINEERED_FORMULAS,
            },
        },
        "splits": {
            "train_rows": int(len(X_train)),
            "train_failures": int((y_train == 1).sum()),
            "validation_rows": int(len(X_val)),
            "validation_failures": int((y_val == 1).sum()),
        },
        "environment": {
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "runs": runs,
        "per_model_comparison": comparisons,
        "best_results": {
            "best_pr_auc": {
                "experiment": best_pr_auc["experiment"],
                "model_name": best_pr_auc["model_name"],
                "metrics": best_pr_auc["metrics"],
            },
            "best_f1": {
                "experiment": best_f1["experiment"],
                "model_name": best_f1["model_name"],
                "metrics": best_f1["metrics"],
            },
            "best_recall": {
                "experiment": best_recall["experiment"],
                "model_name": best_recall["model_name"],
                "metrics": best_recall["metrics"],
            },
        },
        "plots": [p.name for p in plot_paths],
    }

    metrics_json_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_experiments_markdown(payload, plot_paths, report_md_path)
    return payload


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Run Phase 3C feature experiments.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--metrics-json", type=Path, default=DEFAULT_METRICS_JSON)
    parser.add_argument("--report-md", type=Path, default=DEFAULT_REPORT_MD)
    parser.add_argument("--plots-dir", type=Path, default=DEFAULT_PLOTS_DIR)
    return parser.parse_args()


def main() -> None:
    """Run Phase 3C experiments and print concise comparison summary."""
    args = parse_args()
    payload = run_all_feature_experiments(
        data_path=args.data,
        metrics_json_path=args.metrics_json,
        report_md_path=args.report_md,
        plots_dir=args.plots_dir,
    )
    print("=== Phase 3C Feature Experiments Completed ===")
    print(f"Test Set Accessed: {payload['test_set_accessed']}")
    for r in payload["runs"]:
        m = r["metrics"]
        print(
            f"  Exp {r['experiment']} | {r['model_name']:<20} | "
            f"P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} "
            f"PR-AUC={m['pr_auc']:.4f} ROC={m['roc_auc']:.4f} FN={m['false_negatives']} FP={m['false_positives']}"
        )
    print("Best PR-AUC:", payload["best_results"]["best_pr_auc"]["experiment"], payload["best_results"]["best_pr_auc"]["model_name"])
    print("Best F1:    ", payload["best_results"]["best_f1"]["experiment"], payload["best_results"]["best_f1"]["model_name"])
    print("Best Recall:", payload["best_results"]["best_recall"]["experiment"], payload["best_results"]["best_recall"]["model_name"])


if __name__ == "__main__":
    main()
