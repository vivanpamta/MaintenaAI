"""Phase 3B: Baseline model training and validation comparison (6 original features)."""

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
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.scripts.download_data import compute_sha256
from ml.scripts.prepare_data import (
    DEFAULT_DATA_PATH,
    EXCLUDED_COLUMNS,
    FEATURE_COLUMNS,
    RANDOM_SEED,
    TARGET_COLUMN,
    build_preprocessor,
    create_stratified_splits,
    extract_features_and_target,
    load_raw_dataset,
)

DEFAULT_METRICS_JSON = REPO_ROOT / "ml" / "reports" / "model_comparison.json"
DEFAULT_REPORT_MD = REPO_ROOT / "ml" / "reports" / "model_comparison.md"
DEFAULT_PLOTS_DIR = REPO_ROOT / "ml" / "reports" / "phase_3b_plots"

sns.set_theme(style="whitegrid", context="notebook")


def get_baseline_models(random_state: int = RANDOM_SEED) -> dict[str, Any]:
    """Return the four baseline classifiers with documented default/baseline hyperparameters."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            random_state=random_state,
        ),
    }


def build_model_pipeline(estimator: Any) -> Pipeline:
    """Combine the Phase 3A preprocessor and classifier into a single scikit-learn Pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", estimator),
        ]
    )


def evaluate_model_on_validation(
    pipeline: Pipeline,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compute validation metrics and curve coordinates using default 0.5 cutoff."""
    y_pred = pipeline.predict(X_val)
    y_prob = pipeline.predict_proba(X_val)[:, 1]

    cm = confusion_matrix(y_val, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    metrics = {
        "accuracy": round(float(accuracy_score(y_val, y_pred)), 4),
        "precision": round(float(precision_score(y_val, y_pred, pos_label=1, zero_division=0)), 4),
        "recall": round(float(recall_score(y_val, y_pred, pos_label=1, zero_division=0)), 4),
        "f1": round(float(f1_score(y_val, y_pred, pos_label=1, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_val, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_val, y_prob)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "false_negatives": fn,
        "false_positives": fp,
    }

    fpr, tpr, _ = roc_curve(y_val, y_prob)
    pr_prec, pr_rec, _ = precision_recall_curve(y_val, y_prob)
    curves = {
        "fpr": fpr,
        "tpr": tpr,
        "pr_precision": pr_prec,
        "pr_recall": pr_rec,
    }
    return metrics, curves


def run_validation_experiment(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    random_state: int = RANDOM_SEED,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    """Train all four baseline pipelines on X_train and evaluate strictly on X_val."""
    if list(X_train.columns) != FEATURE_COLUMNS or list(X_val.columns) != FEATURE_COLUMNS:
        raise ValueError(f"Expected strictly the 6 original features: {FEATURE_COLUMNS}")

    results: list[dict[str, Any]] = []
    all_curves: dict[str, dict[str, np.ndarray]] = {}

    for model_name, estimator in get_baseline_models(random_state=random_state).items():
        pipeline = build_model_pipeline(estimator)
        pipeline.fit(X_train, y_train)

        scaler = pipeline.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"]
        fitted_samples = int(np.asarray(scaler.n_samples_seen_).ravel()[0])
        if fitted_samples != len(X_train):
            raise AssertionError(
                f"{model_name} preprocessor fitted on {fitted_samples} rows instead of {len(X_train)}."
            )

        metrics, curves = evaluate_model_on_validation(pipeline, X_val, y_val)
        all_curves[model_name] = curves

        results.append(
            {
                "model_name": model_name,
                "estimator_class": estimator.__class__.__name__,
                "hyperparameters": estimator.get_params(),
                "metrics": metrics,
            }
        )

    return results, all_curves


def select_strongest_candidate(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Rank models by PR-AUC first, then F1, then Recall (never accuracy alone)."""
    ranked = sorted(
        results,
        key=lambda item: (
            item["metrics"]["pr_auc"],
            item["metrics"]["f1"],
            item["metrics"]["recall"],
        ),
        reverse=True,
    )
    winner = ranked[0]
    return {
        "candidate_model": winner["model_name"],
        "selection_criterion": "Primary: Validation PR-AUC; Tie-breakers: Validation F1, Validation Recall",
        "validation_metrics": winner["metrics"],
        "status": "Candidate for Phase 3C experiments (NOT final production model)",
    }


def plot_metrics_comparison(results: list[dict[str, Any]], plots_dir: Path) -> Path:
    """Plot grouped bar chart comparing Precision, Recall, F1, and PR-AUC."""
    names = [r["model_name"] for r in results]
    metric_keys = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-Score"), ("pr_auc", "PR-AUC")]
    x = np.arange(len(names))
    width = 0.19
    colors = ["#3b82f6", "#ef4444", "#10b981", "#8b5cf6"]

    fig, ax = plt.subplots(figsize=(11, 5.4))
    for i, ((key, label), color) in enumerate(zip(metric_keys, colors)):
        vals = [r["metrics"][key] for r in results]
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=label, color=color, edgecolor="#1e293b", linewidth=0.5)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=0,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Validation Score")
    ax.set_title("Validation Performance Comparison (Precision, Recall, F1, PR-AUC)", fontsize=13, fontweight="bold")
    ax.legend(loc="upper left", ncol=4, frameon=True)
    fig.tight_layout()

    out_path = plots_dir / "01_validation_metrics_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_pr_curves(
    results: list[dict[str, Any]],
    all_curves: dict[str, dict[str, np.ndarray]],
    positive_rate: float,
    plots_dir: Path,
) -> Path:
    """Plot Precision-Recall curves for all four models on validation data."""
    fig, ax = plt.subplots(figsize=(8, 6))
    palette = ["#64748b", "#f59e0b", "#10b981", "#4f46e5"]

    for item, color in zip(results, palette):
        name = item["model_name"]
        pr_auc = item["metrics"]["pr_auc"]
        curves = all_curves[name]
        ax.plot(curves["pr_recall"], curves["pr_precision"], lw=2.2, color=color, label=f"{name} (PR-AUC = {pr_auc:.4f})")

    ax.axhline(
        y=positive_rate,
        color="#94a3b8",
        linestyle="--",
        lw=1.4,
        label=f"No-Skill Baseline ({positive_rate:.4f})",
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Recall (Failure Class)")
    ax.set_ylabel("Precision (Failure Class)")
    ax.set_title("Validation Precision-Recall Curves (6 Original Features)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout()

    out_path = plots_dir / "02_validation_pr_curves.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_roc_curves(
    results: list[dict[str, Any]],
    all_curves: dict[str, dict[str, np.ndarray]],
    plots_dir: Path,
) -> Path:
    """Plot ROC curves for all four models on validation data."""
    fig, ax = plt.subplots(figsize=(8, 6))
    palette = ["#64748b", "#f59e0b", "#10b981", "#4f46e5"]

    for item, color in zip(results, palette):
        name = item["model_name"]
        roc_auc = item["metrics"]["roc_auc"]
        curves = all_curves[name]
        ax.plot(curves["fpr"], curves["tpr"], lw=2.2, color=color, label=f"{name} (ROC-AUC = {roc_auc:.4f})")

    ax.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", lw=1.4, label="Random Chance (0.5000)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("Validation ROC Curves (6 Original Features)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()

    out_path = plots_dir / "03_validation_roc_curves.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_confusion_matrices(results: list[dict[str, Any]], plots_dir: Path) -> Path:
    """Plot 2x2 grid of validation confusion matrices for all four models."""
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.8))
    flat_axes = axes.flatten()
    labels = ["Healthy (0)", "Failure (1)"]

    for ax, item in zip(flat_axes, results):
        cm_dict = item["metrics"]["confusion_matrix"]
        matrix = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=labels,
            yticklabels=labels,
            linewidths=0.6,
            linecolor="#cbd5e1",
            ax=ax,
            annot_kws={"size": 12, "weight": "bold"},
        )
        ax.set_title(
            f"{item['model_name']}\n(FN={cm_dict['fn']}, FP={cm_dict['fp']}, F1={item['metrics']['f1']:.3f})",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")

    fig.suptitle("Validation Confusion Matrices (n = 2,000; Failures = 68)", fontsize=13.5, fontweight="bold")
    fig.tight_layout()

    out_path = plots_dir / "04_validation_confusion_matrices.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def write_comparison_markdown(
    payload: dict[str, Any],
    plot_paths: list[Path],
    report_path: Path,
) -> None:
    """Write a readable Markdown comparison report for Phase 3B."""
    results = payload["models"]
    candidate = payload["strongest_candidate"]

    best_recall = max(results, key=lambda r: r["metrics"]["recall"])
    best_precision = max(results, key=lambda r: r["metrics"]["precision"])
    best_f1 = max(results, key=lambda r: r["metrics"]["f1"])
    best_pr_auc = max(results, key=lambda r: r["metrics"]["pr_auc"])

    table_rows = []
    for item in results:
        m = item["metrics"]
        cm = m["confusion_matrix"]
        table_rows.append(
            f"| {item['model_name']} | {m['accuracy']:.4f} | {m['precision']:.4f} | "
            f"{m['recall']:.4f} | {m['f1']:.4f} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | "
            f"{cm['tp']} | {cm['fn']} | {cm['fp']} | {cm['tn']} |"
        )
    comparison_table = "\n".join(
        [
            "| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | TP | FN | FP | TN |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        + table_rows
    )

    hp_lines = []
    for item in results:
        hp_lines.append(f"- **{item['model_name']} (`{item['estimator_class']}`):** `{item['hyperparameters']}`")

    plot_lines = "\n".join(f"- `{p.name}`" for p in plot_paths)

    content = f"""# Phase 3B — Baseline Model Training & Validation Comparison

**Experiment Scope:** 6 original input features (`{", ".join(FEATURE_COLUMNS)}`), no engineered features, no resampling/class weighting, no hyperparameter search, no threshold tuning.  
**Training Set:** {payload['splits']['train_rows']:,} rows ({payload['splits']['train_failures']} failures)  
**Validation Set:** {payload['splits']['validation_rows']:,} rows ({payload['splits']['validation_failures']} failures, {payload['splits']['validation_failure_pct']:.2f}%)  
**Test Set Status:** **Untouched (never loaded into model training or validation evaluation)**

---

## 1. Why Accuracy Alone Is Insufficient

Machine failures account for only **3.39%** of the dataset ({payload['splits']['validation_failure_pct']:.2f}% in validation). A trivial classifier that predicts `0` (Healthy) for every machine achieves **~96.60% accuracy** while missing **100% of actual failures (Recall = 0.00)**. Therefore, validation evaluation prioritizes **PR-AUC, Recall, Precision, F1-score, and False Negatives vs. False Positives**.

---

## 2. Baseline Models & Hyperparameters (`random_state = {payload['random_seed']}`)

{chr(10).join(hp_lines)}

---

## 3. Validation Comparison Table (`n = 2,000`, Positive Class = `1`)

{comparison_table}

---

## 4. Key Analytical Findings

- **Most Failures Detected (Highest Recall):** **{best_recall['model_name']}** (`Recall = {best_recall['metrics']['recall']:.4f}`, `TP = {best_recall['metrics']['confusion_matrix']['tp']}/68`, `FN = {best_recall['metrics']['false_negatives']}`).
- **Highest Precision:** **{best_precision['model_name']}** (`Precision = {best_precision['metrics']['precision']:.4f}`, `FP = {best_precision['metrics']['false_positives']}`).
- **Best F1-Score:** **{best_f1['model_name']}** (`F1 = {best_f1['metrics']['f1']:.4f}`).
- **Best PR-AUC (Average Precision):** **{best_pr_auc['model_name']}** (`PR-AUC = {best_pr_auc['metrics']['pr_auc']:.4f}`).
- **False Negatives vs. False Positives Trade-Off:**
  - Missing a real machine failure (**False Negative**) risks unplanned downtime, equipment damage, or safety hazards.
  - Raising a false alarm (**False Positive**) adds inspection overhead.
  - Tree-based ensembles (`Random Forest` and `Gradient Boosting`) achieve substantially higher PR-AUC and recall than linear `Logistic Regression` because failure boundaries in AI4I 2020 are non-linear (e.g., high torque + low speed or high torque × tool wear).

---

## 5. Strongest Candidate for Further Experiments

- **Strongest Candidate:** **{candidate['candidate_model']}**
- **Status:** {candidate['status']}
- **Selection Criterion:** {candidate['selection_criterion']}
- **Rationale:** **{candidate['candidate_model']}** leads on **PR-AUC (`{candidate['validation_metrics']['pr_auc']:.4f}`)** and balances failure detection (**Recall = `{candidate['validation_metrics']['recall']:.4f}`**, **F1 = `{candidate['validation_metrics']['f1']:.4f}`**) with controlled false positives (`FP = {candidate['validation_metrics']['false_positives']}`). Subsequent Phase 3C experiments (engineered features, imbalance handling, and validation threshold tuning) will test whether performance—especially failure recall—can be improved further across candidates before selecting a final model.

---

## 6. Generated Plots (`ml/reports/phase_3b_plots/`)

{plot_lines}
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(content, encoding="utf-8")


def train_and_compare(
    data_path: Path = DEFAULT_DATA_PATH,
    metrics_json_path: Path = DEFAULT_METRICS_JSON,
    report_md_path: Path = DEFAULT_REPORT_MD,
    plots_dir: Path = DEFAULT_PLOTS_DIR,
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Orchestrate Phase 3B training and validation comparison without touching test data."""
    df = load_raw_dataset(data_path)
    X, y = extract_features_and_target(df)
    splits = create_stratified_splits(X, y, random_state=random_state)

    # Strictly isolate train and validation; never access splits.X_test or splits.y_test
    X_train, y_train = splits.X_train, splits.y_train
    X_val, y_val = splits.X_val, splits.y_val

    results, all_curves = run_validation_experiment(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        random_state=random_state,
    )
    strongest = select_strongest_candidate(results)

    plots_dir.mkdir(parents=True, exist_ok=True)
    val_pos_rate = float(y_val.mean())
    plot_paths = [
        plot_metrics_comparison(results, plots_dir),
        plot_pr_curves(results, all_curves, val_pos_rate, plots_dir),
        plot_roc_curves(results, all_curves, plots_dir),
        plot_confusion_matrices(results, plots_dir),
    ]

    payload: dict[str, Any] = {
        "phase": "3B",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(data_path.relative_to(REPO_ROOT).as_posix())
        if data_path.is_relative_to(REPO_ROOT)
        else str(data_path),
        "dataset_sha256": compute_sha256(data_path),
        "random_seed": random_state,
        "target_column": TARGET_COLUMN,
        "feature_columns": FEATURE_COLUMNS,
        "excluded_columns": EXCLUDED_COLUMNS,
        "test_set_accessed": False,
        "splits": {
            "train_rows": int(len(X_train)),
            "train_failures": int((y_train == 1).sum()),
            "validation_rows": int(len(X_val)),
            "validation_failures": int((y_val == 1).sum()),
            "validation_failure_pct": round(val_pos_rate * 100.0, 2),
        },
        "environment": {
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "models": results,
        "strongest_candidate": strongest,
        "plots": [p.name for p in plot_paths],
    }

    metrics_json_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_comparison_markdown(payload, plot_paths, report_md_path)
    return payload


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Run Phase 3B baseline model comparison.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--metrics-json", type=Path, default=DEFAULT_METRICS_JSON)
    parser.add_argument("--report-md", type=Path, default=DEFAULT_REPORT_MD)
    parser.add_argument("--plots-dir", type=Path, default=DEFAULT_PLOTS_DIR)
    return parser.parse_args()


def main() -> None:
    """Run Phase 3B training and print concise validation summary."""
    args = parse_args()
    payload = train_and_compare(
        data_path=args.data,
        metrics_json_path=args.metrics_json,
        report_md_path=args.report_md,
        plots_dir=args.plots_dir,
    )
    print("=== Phase 3B Validation Comparison Completed ===")
    print(f"Test Set Accessed:   {payload['test_set_accessed']}")
    for item in payload["models"]:
        m = item["metrics"]
        print(
            f"  {item['model_name']:<20} | Acc={m['accuracy']:.4f} | P={m['precision']:.4f} | "
            f"R={m['recall']:.4f} | F1={m['f1']:.4f} | ROC={m['roc_auc']:.4f} | "
            f"PR-AUC={m['pr_auc']:.4f} | FN={m['false_negatives']} FP={m['false_positives']}"
        )
    print(f"Strongest Candidate: {payload['strongest_candidate']['candidate_model']}")
    print(f"Metrics JSON:        {args.metrics_json}")
    print(f"Report MD:           {args.report_md}")
    print(f"Plots Dir:           {args.plots_dir} ({len(payload['plots'])} files)")


if __name__ == "__main__":
    main()
