"""Phase 3E: Final model selection (validation-only), untouched test evaluation, and artifact export."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.scripts.download_data import compute_sha256
from ml.scripts.feature_experiments import (
    ENGINEERED_FEATURES,
    ENGINEERED_FORMULAS,
    build_engineered_model_pipeline,
)
from ml.scripts.prepare_data import (
    DEFAULT_DATA_PATH,
    EXCLUDED_COLUMNS,
    FEATURE_COLUMNS,
    RANDOM_SEED,
    TARGET_COLUMN,
    create_stratified_splits,
    extract_features_and_target,
    load_raw_dataset,
)
from ml.scripts.threshold_tuning import evaluate_at_threshold
from ml.scripts.train_models import get_baseline_models

DEFAULT_TUNING_JSON = REPO_ROOT / "ml" / "reports" / "threshold_tuning.json"
DEFAULT_ARTIFACT_PATH = REPO_ROOT / "backend" / "artifacts" / "best_model.joblib"
DEFAULT_METADATA_JSON = REPO_ROOT / "backend" / "artifacts" / "model_metadata.json"
DEFAULT_EVAL_JSON = REPO_ROOT / "ml" / "reports" / "final_model_evaluation.json"
DEFAULT_EVAL_MD = REPO_ROOT / "ml" / "reports" / "final_model_evaluation.md"
DEFAULT_PLOTS_DIR = REPO_ROOT / "ml" / "reports" / "phase_3e_plots"

sns.set_theme(style="whitegrid", context="notebook")


def select_winning_candidate(tuning_json_path: Path = DEFAULT_TUNING_JSON) -> dict[str, Any]:
    """Select the final candidate strictly from Phase 3D validation results."""
    if not tuning_json_path.exists():
        raise FileNotFoundError(f"Phase 3D tuning report not found: {tuning_json_path}")

    tuning_data = json.loads(tuning_json_path.read_text(encoding="utf-8"))
    if tuning_data.get("test_set_accessed") is not False:
        raise ValueError("Phase 3D tuning report must confirm test_set_accessed == False.")

    runs = tuning_data.get("runs", [])
    if len(runs) != 8:
        raise ValueError(f"Expected 8 Phase 3D candidates, found {len(runs)}")

    ranked = sorted(
        runs,
        key=lambda r: (
            r["best_f2"]["f2"],
            r["ranking_metrics"]["pr_auc"],
            r["best_f2"]["precision"],
        ),
        reverse=True,
    )
    winner = ranked[0]
    runner_up = ranked[1]

    return {
        "winner": winner,
        "runner_up": runner_up,
        "selection_rule": [
            "1. Higher validation F2-score (primary)",
            "2. Higher validation PR-AUC (tie-breaker 1)",
            "3. Higher validation precision (tie-breaker 2)",
        ],
    }


def train_selected_pipeline(
    model_name: str,
    strategy: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_SEED,
) -> Pipeline:
    """Train the selected complete pipeline strictly on the 6,000 training rows."""
    models = get_baseline_models(random_state=random_state)
    if model_name not in models:
        raise ValueError(f"Unknown model name: {model_name}")

    pipeline = build_engineered_model_pipeline(models[model_name])
    if strategy == "weighted":
        sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)
        pipeline.fit(X_train, y_train, classifier__sample_weight=sample_weights)
    elif strategy == "unweighted":
        pipeline.fit(X_train, y_train)
    else:
        raise ValueError(f"Unsupported weighting strategy: {strategy}")

    scaler = pipeline.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"]
    fitted_samples = int(np.asarray(scaler.n_samples_seen_).ravel()[0])
    if fitted_samples != len(X_train):
        raise AssertionError(f"Expected {len(X_train)} train rows fitted, got {fitted_samples}")

    return pipeline


def extract_feature_importances(pipeline: Pipeline) -> list[dict[str, Any]]:
    """Extract normalized feature importances from the trained classifier when available."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    names = [str(n) for n in preprocessor.get_feature_names_out()]

    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
    elif hasattr(classifier, "coef_"):
        raw_coef = np.abs(classifier.coef_[0])
        total = float(raw_coef.sum())
        importances = raw_coef / total if total > 0 else raw_coef
    else:
        return []

    paired = [
        {"feature": name, "importance": round(float(val), 6)}
        for name, val in zip(names, importances)
    ]
    return sorted(paired, key=lambda item: item["importance"], reverse=True)


def evaluate_once_on_test(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float,
) -> tuple[dict[str, Any], dict[str, np.ndarray], np.ndarray]:
    """Evaluate the finalized pipeline once on the untouched test set."""
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    threshold_metrics = evaluate_at_threshold(y_test, y_prob, threshold)
    pr_auc = round(float(average_precision_score(y_test, y_prob)), 4)
    roc_auc = round(float(roc_auc_score(y_test, y_prob)), 4)

    metrics = {
        **threshold_metrics,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }
    pr_prec, pr_rec, _ = precision_recall_curve(y_test, y_prob)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    curves = {
        "pr_precision": pr_prec,
        "pr_recall": pr_rec,
        "fpr": fpr,
        "tpr": tpr,
    }
    return metrics, curves, y_prob


def plot_test_confusion_matrix(test_metrics: dict[str, Any], model_label: str, plots_dir: Path) -> Path:
    """Plot final held-out test confusion matrix."""
    cm = test_metrics["confusion_matrix"]
    matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    labels = ["Healthy (0)", "Failure (1)"]

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.8,
        linecolor="#cbd5e1",
        ax=ax,
        annot_kws={"size": 14, "weight": "bold"},
    )
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("Actual Label", fontsize=11)
    ax.set_title(
        f"Final Test Confusion Matrix — {model_label}\n"
        f"(n=2,000, threshold={test_metrics['threshold']:.4f}, F2={test_metrics['f2']:.4f}, FN={cm['fn']}, FP={cm['fp']})",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    fig.tight_layout()
    out_path = plots_dir / "01_test_confusion_matrix.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_test_pr_curve(
    test_metrics: dict[str, Any],
    curves: dict[str, np.ndarray],
    positive_rate: float,
    model_label: str,
    plots_dir: Path,
) -> Path:
    """Plot held-out test Precision-Recall curve with selected operating point."""
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(
        curves["pr_recall"],
        curves["pr_precision"],
        color="#4f46e5",
        lw=2.4,
        label=f"{model_label} (Test PR-AUC = {test_metrics['pr_auc']:.4f})",
    )
    ax.scatter(
        [test_metrics["recall"]],
        [test_metrics["precision"]],
        color="#ef4444",
        s=75,
        zorder=5,
        label=f"Selected Threshold ({test_metrics['threshold']:.4f}): R={test_metrics['recall']:.3f}, P={test_metrics['precision']:.3f}",
    )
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
    ax.set_title("Final Held-Out Test Precision-Recall Curve", fontsize=13, fontweight="bold")
    ax.legend(loc="lower left", frameon=True, fontsize=9)
    fig.tight_layout()
    out_path = plots_dir / "02_test_pr_curve.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_test_roc_curve(
    test_metrics: dict[str, Any],
    curves: dict[str, np.ndarray],
    model_label: str,
    plots_dir: Path,
) -> Path:
    """Plot held-out test ROC curve with selected operating point."""
    cm = test_metrics["confusion_matrix"]
    test_fpr = cm["fp"] / (cm["fp"] + cm["tn"])
    test_tpr = test_metrics["recall"]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(
        curves["fpr"],
        curves["tpr"],
        color="#10b981",
        lw=2.4,
        label=f"{model_label} (Test ROC-AUC = {test_metrics['roc_auc']:.4f})",
    )
    ax.scatter(
        [test_fpr],
        [test_tpr],
        color="#ef4444",
        s=75,
        zorder=5,
        label=f"Selected Threshold ({test_metrics['threshold']:.4f}): TPR={test_tpr:.3f}, FPR={test_fpr:.4f}",
    )
    ax.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", lw=1.4, label="Random Chance (0.5000)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("Final Held-Out Test ROC Curve", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    fig.tight_layout()
    out_path = plots_dir / "03_test_roc_curve.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_validation_vs_test_comparison(
    val_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
    model_label: str,
    plots_dir: Path,
) -> Path:
    """Plot side-by-side comparison of Validation vs Held-Out Test metrics."""
    metric_keys = [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1-Score"),
        ("f2", "F2-Score"),
        ("roc_auc", "ROC-AUC"),
        ("pr_auc", "PR-AUC"),
    ]
    labels = [label for _, label in metric_keys]
    val_vals = [val_metrics[k] for k, _ in metric_keys]
    test_vals = [test_metrics[k] for k, _ in metric_keys]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    b1 = ax.bar(x - width / 2, val_vals, width, label="Validation (n=2,000)", color="#64748b", edgecolor="#1e293b", linewidth=0.5)
    b2 = ax.bar(x + width / 2, test_vals, width, label="Untouched Test (n=2,000)", color="#4f46e5", edgecolor="#1e293b", linewidth=0.5)

    for bar, val in list(zip(b1, val_vals)) + list(zip(b2, test_vals)):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.014, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylim(0.0, 1.20)
    ax.set_ylabel("Score")
    ax.set_title(f"Validation vs. Final Test Metrics — {model_label} (Threshold = {test_metrics['threshold']:.4f})", fontsize=12.5, fontweight="bold")
    ax.legend(loc="upper center", ncol=2, frameon=True)
    fig.tight_layout()
    out_path = plots_dir / "04_validation_vs_test_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def write_final_evaluation_markdown(
    eval_payload: dict[str, Any],
    plot_paths: list[Path],
    report_path: Path,
) -> None:
    """Write the Phase 3E final model evaluation Markdown report."""
    val_m = eval_payload["validation_metrics"]
    test_m = eval_payload["final_test_metrics"]
    v_cm = val_m["confusion_matrix"]
    t_cm = test_m["confusion_matrix"]
    sel = eval_payload["selection_summary"]

    metric_rows = []
    for key, label in [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1-Score"),
        ("f2", "F2-Score"),
        ("roc_auc", "ROC-AUC"),
        ("pr_auc", "PR-AUC"),
    ]:
        diff = test_m[key] - val_m[key]
        metric_rows.append(f"| {label} | {val_m[key]:.4f} | {test_m[key]:.4f} | {diff:+.4f} |")

    comp_table = "\n".join(
        ["| Metric | Validation (n=2,000) | Untouched Test (n=2,000) | Test - Val |", "| --- | ---: | ---: | ---: |"]
        + metric_rows
    )

    fi_rows = "\n".join(
        f"| `{item['feature']}` | {item['importance']:.4f} |"
        for item in eval_payload["feature_importances"]
    )
    plot_lines = "\n".join(f"- `{p.name}`" for p in plot_paths)

    f2_delta = test_m["f2"] - val_m["f2"]
    gen_note = (
        "slightly higher than"
        if f2_delta > 0.005
        else "slightly lower than"
        if f2_delta < -0.005
        else "closely aligned with"
    )

    content = f"""# Phase 3E — Final Model Selection & Untouched Test Evaluation

**Evaluation Date (UTC):** `{eval_payload['evaluation_date_utc']}`  
**Dataset SHA-256:** `{eval_payload['dataset_sha256']}`  
**Random Seed:** `{eval_payload['random_seed']}`

---

## 1. Validation-Based Model Selection (Zero Test Leakage)

All eight Phase 3D candidates (4 classifiers × unweighted/balanced-weighted on the 8-feature set) were ranked strictly using Phase 3D validation metrics:
1. Higher validation **F2-score** (primary)
2. Higher validation **PR-AUC** (tie-breaker 1)
3. Higher validation **Precision** (tie-breaker 2)

- **Selected Classifier:** **{sel['selected_model_name']}** (`{sel['estimator_class']}`)
- **Training Strategy:** **{sel['class_weighting_strategy']}**
- **Input Features (6 raw + 2 pipeline-engineered):** `{", ".join(eval_payload['features']['raw_input_features'])}` + `{", ".join(eval_payload['features']['engineered_features'])}`
- **Selected Validation Threshold:** **`{sel['classification_threshold']:.4f}`**
- **Why Selected:** Achieved the highest validation **F2-score (`{val_m['f2']:.4f}`)** across all 8 Phase 3D experiments—edging out the runner-up (`{sel['runner_up']['strategy'].title()} {sel['runner_up']['model_name']}`, `F2 = {sel['runner_up']['f2']:.4f}`) while delivering strong **Precision (`{val_m['precision']:.4f}`)**, **PR-AUC (`{val_m['pr_auc']:.4f}`)**, and low false alarms (`FP = {v_cm['fp']}`).

---

## 2. Validation vs. Untouched Test Evaluation

The selected pipeline was fitted strictly on the **6,000 training rows** and evaluated **once** on the untouched **2,000 held-out test rows** (`68` failures, `3.40%`) using the fixed validation threshold (`{sel['classification_threshold']:.4f}`).

{comp_table}

### Confusion Matrix Counts (`n = 2,000` each, `68` Failures)
- **Validation:** `TP = {v_cm['tp']}`, `FN = {v_cm['fn']}`, `FP = {v_cm['fp']}`, `TN = {v_cm['tn']}`
- **Untouched Test:** `TP = {t_cm['tp']}`, `FN = {t_cm['fn']}`, `FP = {t_cm['fp']}`, `TN = {t_cm['tn']}`

### Interpretation of Validation vs. Test Differences
- Overall test **F2-score (`{test_m['f2']:.4f}`)** is **{gen_note}** validation **F2 (`{val_m['f2']:.4f}`, `Δ = {f2_delta:+.4f}`)**, and test **PR-AUC (`{test_m['pr_auc']:.4f}`)** vs. validation **PR-AUC (`{val_m['pr_auc']:.4f}`, `Δ = {test_m['pr_auc'] - val_m['pr_auc']:+.4f}`)** reflects natural sample variance across `68` positive failure cases per split without overfitting to the validation threshold.

---

## 3. Global Feature Importances (Training-Fitted Model)

| Transformed Feature | Importance |
| --- | ---: |
{fi_rows}

---

## 4. Saved Production Artifacts & Plots

- **Joblib Pipeline:** `backend/artifacts/best_model.joblib` (`{eval_payload['artifact']['artifact_size_bytes']:,}` bytes, SHA-256: `{eval_payload['artifact']['artifact_sha256']}`)
- **Model Metadata:** `backend/artifacts/model_metadata.json`
- **Plots (`ml/reports/phase_3e_plots/`):**
{plot_lines}
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(content, encoding="utf-8")


def finalize_and_evaluate(
    data_path: Path = DEFAULT_DATA_PATH,
    tuning_json_path: Path = DEFAULT_TUNING_JSON,
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
    metadata_json_path: Path = DEFAULT_METADATA_JSON,
    eval_json_path: Path = DEFAULT_EVAL_JSON,
    eval_md_path: Path = DEFAULT_EVAL_MD,
    plots_dir: Path = DEFAULT_PLOTS_DIR,
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Select best Phase 3D candidate, train on train split, evaluate once on test, and export."""
    selection = select_winning_candidate(tuning_json_path)
    winner = selection["winner"]
    runner_up = selection["runner_up"]

    model_name = str(winner["model_name"])
    strategy = str(winner["strategy"])
    threshold = float(winner["best_f2"]["threshold"])

    df = load_raw_dataset(data_path)
    X, y = extract_features_and_target(df)
    splits = create_stratified_splits(X, y, random_state=random_state)

    training_date_utc = datetime.now(timezone.utc).isoformat()
    pipeline = train_selected_pipeline(
        model_name=model_name,
        strategy=strategy,
        X_train=splits.X_train,
        y_train=splits.y_train,
        random_state=random_state,
    )

    # Validation metrics recorded from Phase 3D
    val_metrics = {
        **winner["best_f2"],
        "roc_auc": winner["ranking_metrics"]["roc_auc"],
        "pr_auc": winner["ranking_metrics"]["pr_auc"],
    }

    # Evaluate exactly once on untouched test split using fixed validation threshold
    evaluation_date_utc = datetime.now(timezone.utc).isoformat()
    test_metrics, test_curves, _ = evaluate_once_on_test(
        pipeline=pipeline,
        X_test=splits.X_test,
        y_test=splits.y_test,
        threshold=threshold,
    )

    # Save complete scikit-learn Pipeline via Joblib
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, artifact_path)

    artifact_sha256 = compute_sha256(artifact_path)
    artifact_size = artifact_path.stat().st_size

    transformed_names = [
        str(n) for n in pipeline.named_steps["preprocessor"].get_feature_names_out()
    ]
    feature_importances = extract_feature_importances(pipeline)
    model_label = f"{strategy.title()} {model_name}"

    plots_dir.mkdir(parents=True, exist_ok=True)
    test_pos_rate = float(splits.y_test.mean())
    plot_paths = [
        plot_test_confusion_matrix(test_metrics, model_label, plots_dir),
        plot_test_pr_curve(test_metrics, test_curves, test_pos_rate, model_label, plots_dir),
        plot_test_roc_curve(test_metrics, test_curves, model_label, plots_dir),
        plot_validation_vs_test_comparison(val_metrics, test_metrics, model_label, plots_dir),
    ]

    metadata_payload: dict[str, Any] = {
        "phase": "3E",
        "model_name": model_name,
        "estimator_class": winner["estimator_class"],
        "hyperparameters": pipeline.named_steps["classifier"].get_params(),
        "class_weighting_strategy": strategy,
        "classification_threshold": threshold,
        "threshold_selection_rule": selection["selection_rule"],
        "target_column": TARGET_COLUMN,
        "excluded_columns": EXCLUDED_COLUMNS,
        "features": {
            "raw_input_features": FEATURE_COLUMNS,
            "engineered_features": ENGINEERED_FEATURES,
            "feature_formulas": ENGINEERED_FORMULAS,
            "all_model_features": FEATURE_COLUMNS + ENGINEERED_FEATURES,
            "transformed_feature_names": transformed_names,
        },
        "feature_importances": feature_importances,
        "dataset_path": str(data_path.relative_to(REPO_ROOT).as_posix())
        if data_path.is_relative_to(REPO_ROOT)
        else str(data_path),
        "dataset_sha256": compute_sha256(data_path),
        "random_seed": random_state,
        "split_counts": {
            "train_rows": int(len(splits.X_train)),
            "train_failures": int((splits.y_train == 1).sum()),
            "validation_rows": int(len(splits.X_val)),
            "validation_failures": int((splits.y_val == 1).sum()),
            "test_rows": int(len(splits.X_test)),
            "test_failures": int((splits.y_test == 1).sum()),
        },
        "validation_metrics": val_metrics,
        "final_test_metrics": test_metrics,
        "training_date_utc": training_date_utc,
        "evaluation_date_utc": evaluation_date_utc,
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "library_versions": {
                "scikit-learn": sklearn.__version__,
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "joblib": joblib.__version__,
            },
        },
        "artifact": {
            "artifact_path": str(artifact_path.relative_to(REPO_ROOT).as_posix())
            if artifact_path.is_relative_to(REPO_ROOT)
            else str(artifact_path),
            "artifact_sha256": artifact_sha256,
            "artifact_size_bytes": artifact_size,
        },
    }

    eval_payload: dict[str, Any] = {
        **metadata_payload,
        "selection_summary": {
            "selected_model_name": model_name,
            "estimator_class": winner["estimator_class"],
            "class_weighting_strategy": strategy,
            "classification_threshold": threshold,
            "selection_rule": selection["selection_rule"],
            "runner_up": {
                "strategy": runner_up["strategy"],
                "model_name": runner_up["model_name"],
                "f2": runner_up["best_f2"]["f2"],
                "pr_auc": runner_up["ranking_metrics"]["pr_auc"],
                "threshold": runner_up["best_f2"]["threshold"],
            },
        },
        "plots": [p.name for p in plot_paths],
    }

    metadata_json_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_json_path.write_text(json.dumps(metadata_payload, indent=2) + "\n", encoding="utf-8")

    eval_json_path.parent.mkdir(parents=True, exist_ok=True)
    eval_json_path.write_text(json.dumps(eval_payload, indent=2) + "\n", encoding="utf-8")

    write_final_evaluation_markdown(eval_payload, plot_paths, eval_md_path)
    return eval_payload


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Run Phase 3E final model selection and test evaluation.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--tuning-json", type=Path, default=DEFAULT_TUNING_JSON)
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT_PATH)
    parser.add_argument("--metadata-json", type=Path, default=DEFAULT_METADATA_JSON)
    parser.add_argument("--eval-json", type=Path, default=DEFAULT_EVAL_JSON)
    parser.add_argument("--eval-md", type=Path, default=DEFAULT_EVAL_MD)
    parser.add_argument("--plots-dir", type=Path, default=DEFAULT_PLOTS_DIR)
    return parser.parse_args()


def main() -> None:
    """Run Phase 3E finalization and print summary."""
    args = parse_args()
    payload = finalize_and_evaluate(
        data_path=args.data,
        tuning_json_path=args.tuning_json,
        artifact_path=args.artifact,
        metadata_json_path=args.metadata_json,
        eval_json_path=args.eval_json,
        eval_md_path=args.eval_md,
        plots_dir=args.plots_dir,
    )
    vm = payload["validation_metrics"]
    tm = payload["final_test_metrics"]
    print("=== Phase 3E Final Model Selection & Test Evaluation Completed ===")
    print(f"Selected Model:    {payload['class_weighting_strategy']} {payload['model_name']}")
    print(f"Threshold:         {payload['classification_threshold']:.4f}")
    print(f"Validation:        P={vm['precision']:.4f} R={vm['recall']:.4f} F1={vm['f1']:.4f} F2={vm['f2']:.4f} PR-AUC={vm['pr_auc']:.4f} ROC={vm['roc_auc']:.4f}")
    print(f"Untouched Test:    P={tm['precision']:.4f} R={tm['recall']:.4f} F1={tm['f1']:.4f} F2={tm['f2']:.4f} PR-AUC={tm['pr_auc']:.4f} ROC={tm['roc_auc']:.4f}")
    print(f"Test CM:           {tm['confusion_matrix']}")
    print(f"Artifact saved:    {args.artifact} ({payload['artifact']['artifact_size_bytes']} bytes)")


if __name__ == "__main__":
    main()
