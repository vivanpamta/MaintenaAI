"""Phase 3D: Class imbalance handling (sample weighting) and validation threshold tuning."""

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
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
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
from ml.scripts.train_models import get_baseline_models

DEFAULT_METRICS_JSON = REPO_ROOT / "ml" / "reports" / "threshold_tuning.json"
DEFAULT_REPORT_MD = REPO_ROOT / "ml" / "reports" / "threshold_tuning.md"
DEFAULT_PLOTS_DIR = REPO_ROOT / "ml" / "reports" / "phase_3d_plots"

DEFAULT_THRESHOLD = 0.50
GRID_THRESHOLDS = np.round(np.linspace(0.05, 0.95, 19), 4)

sns.set_theme(style="whitegrid", context="notebook")


def evaluate_at_threshold(
    y_true: pd.Series,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Evaluate classification metrics at a specific probability cutoff."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    return {
        "threshold": round(float(threshold), 6),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f2": round(float(fbeta_score(y_true, y_pred, beta=2.0, pos_label=1, zero_division=0)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "false_negatives": fn,
        "false_positives": fp,
    }


def collect_candidate_thresholds(y_true: pd.Series, y_prob: np.ndarray) -> list[float]:
    """Combine grid thresholds, 0.50 default, and validation PR-curve thresholds."""
    _, _, pr_thresholds = precision_recall_curve(y_true, y_prob)
    valid_pr = pr_thresholds[(pr_thresholds > 0.0) & (pr_thresholds < 1.0)]
    combined = np.concatenate([GRID_THRESHOLDS, np.array([DEFAULT_THRESHOLD]), valid_pr])
    unique_sorted = np.unique(np.round(combined.astype(float), 6))
    return [float(t) for t in unique_sorted]


def tune_thresholds_on_validation(
    y_val: pd.Series,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    """Find best validation F2 and F1 thresholds plus grid curve metrics."""
    candidates = collect_candidate_thresholds(y_val, y_prob)
    evaluated = [evaluate_at_threshold(y_val, y_prob, t) for t in candidates]

    best_f2 = max(
        evaluated,
        key=lambda m: (m["f2"], m["f1"], m["recall"], -abs(m["threshold"] - DEFAULT_THRESHOLD)),
    )
    best_f1 = max(
        evaluated,
        key=lambda m: (m["f1"], m["f2"], m["recall"], -abs(m["threshold"] - DEFAULT_THRESHOLD)),
    )
    default_metrics = evaluate_at_threshold(y_val, y_prob, DEFAULT_THRESHOLD)
    grid_curve = [evaluate_at_threshold(y_val, y_prob, float(t)) for t in GRID_THRESHOLDS]

    return {
        "default_050": default_metrics,
        "best_f2": best_f2,
        "best_f1": best_f1,
        "candidate_threshold_count": len(candidates),
        "grid_curve": grid_curve,
    }


def run_imbalance_and_threshold_experiments(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    random_state: int = RANDOM_SEED,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, np.ndarray]], dict[str, float]]:
    """Train unweighted and balanced-weighted variants of all 4 models and tune on val."""
    if list(X_train.columns) != FEATURE_COLUMNS or list(X_val.columns) != FEATURE_COLUMNS:
        raise ValueError(f"Expected strictly the 6 raw columns: {FEATURE_COLUMNS}")

    # Compute sample weights strictly from training labels
    train_sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)
    weight_summary = {
        "healthy_0_weight": round(float(train_sample_weights[y_train == 0][0]), 6),
        "failure_1_weight": round(float(train_sample_weights[y_train == 1][0]), 6),
        "computed_on_rows": int(len(y_train)),
    }

    strategies = [
        ("unweighted", "Unweighted (Phase 3C Exp B)", False),
        ("weighted", "Balanced Sample-Weighted", True),
    ]

    runs: list[dict[str, Any]] = []
    pr_curves: dict[tuple[str, str], dict[str, np.ndarray]] = {}

    for strategy_id, strategy_label, use_weights in strategies:
        for model_name, estimator in get_baseline_models(random_state=random_state).items():
            pipeline = build_engineered_model_pipeline(estimator)
            if use_weights:
                pipeline.fit(X_train, y_train, classifier__sample_weight=train_sample_weights)
            else:
                pipeline.fit(X_train, y_train)

            scaler = pipeline.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"]
            fitted_samples = int(np.asarray(scaler.n_samples_seen_).ravel()[0])
            if fitted_samples != len(X_train):
                raise AssertionError(
                    f"{strategy_id}/{model_name} fitted on {fitted_samples} rows instead of {len(X_train)}."
                )

            y_prob = pipeline.predict_proba(X_val)[:, 1]
            pr_auc = round(float(average_precision_score(y_val, y_prob)), 4)
            roc_auc = round(float(roc_auc_score(y_val, y_prob)), 4)
            pr_prec, pr_rec, _ = precision_recall_curve(y_val, y_prob)
            pr_curves[(strategy_id, model_name)] = {
                "pr_precision": pr_prec,
                "pr_recall": pr_rec,
            }

            tuning_summary = tune_thresholds_on_validation(y_val, y_prob)
            runs.append(
                {
                    "strategy": strategy_id,
                    "strategy_label": strategy_label,
                    "model_name": model_name,
                    "estimator_class": estimator.__class__.__name__,
                    "hyperparameters": estimator.get_params(),
                    "ranking_metrics": {
                        "pr_auc": pr_auc,
                        "roc_auc": roc_auc,
                    },
                    "default_050": tuning_summary["default_050"],
                    "best_f2": tuning_summary["best_f2"],
                    "best_f1": tuning_summary["best_f1"],
                    "candidate_threshold_count": tuning_summary["candidate_threshold_count"],
                    "grid_curve": tuning_summary["grid_curve"],
                }
            )

    return runs, pr_curves, weight_summary


def build_strategy_comparison(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare unweighted vs weighted per model at default and tuned F2 thresholds."""
    by_key = {(r["strategy"], r["model_name"]): r for r in runs}
    model_names = [r["model_name"] for r in runs if r["strategy"] == "unweighted"]
    comparisons: list[dict[str, Any]] = []

    for name in model_names:
        unw = by_key[("unweighted", name)]
        wgt = by_key[("weighted", name)]
        comparisons.append(
            {
                "model_name": name,
                "unweighted_pr_auc": unw["ranking_metrics"]["pr_auc"],
                "weighted_pr_auc": wgt["ranking_metrics"]["pr_auc"],
                "delta_pr_auc": round(wgt["ranking_metrics"]["pr_auc"] - unw["ranking_metrics"]["pr_auc"], 4),
                "unweighted_default": unw["default_050"],
                "weighted_default": wgt["default_050"],
                "unweighted_best_f2": unw["best_f2"],
                "weighted_best_f2": wgt["best_f2"],
                "unweighted_best_f1": unw["best_f1"],
                "weighted_best_f1": wgt["best_f1"],
            }
        )
    return comparisons


def identify_top_candidates(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank all 8 experiments by validation F2 at tuned threshold, then PR-AUC and Recall."""
    ranked = sorted(
        runs,
        key=lambda r: (
            r["best_f2"]["f2"],
            r["ranking_metrics"]["pr_auc"],
            r["best_f2"]["recall"],
            r["best_f2"]["f1"],
        ),
        reverse=True,
    )
    top_list = []
    for rank_idx, item in enumerate(ranked[:3], start=1):
        top_list.append(
            {
                "rank": rank_idx,
                "strategy": item["strategy"],
                "model_name": item["model_name"],
                "pr_auc": item["ranking_metrics"]["pr_auc"],
                "roc_auc": item["ranking_metrics"]["roc_auc"],
                "selected_f2_threshold": item["best_f2"]["threshold"],
                "metrics_at_f2_threshold": item["best_f2"],
                "selected_f1_threshold": item["best_f1"]["threshold"],
                "metrics_at_f1_threshold": item["best_f1"],
            }
        )
    return top_list


def plot_precision_recall_vs_threshold(runs: list[dict[str, Any]], plots_dir: Path) -> Path:
    """Plot Precision and Recall across thresholds (unweighted vs weighted) per model."""
    by_key = {(r["strategy"], r["model_name"]): r for r in runs}
    model_names = [r["model_name"] for r in runs if r["strategy"] == "unweighted"]

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9))
    for ax, name in zip(axes.flatten(), model_names):
        for strat, ls, alpha in [("unweighted", "--", 0.75), ("weighted", "-", 1.0)]:
            curve = by_key[(strat, name)]["grid_curve"]
            ts = [p["threshold"] for p in curve]
            prec = [p["precision"] for p in curve]
            rec = [p["recall"] for p in curve]
            ax.plot(ts, prec, linestyle=ls, lw=2.0, alpha=alpha, color="#2563eb", label=f"Precision ({strat})")
            ax.plot(ts, rec, linestyle=ls, lw=2.0, alpha=alpha, color="#dc2626", label=f"Recall ({strat})")

        ax.axvline(DEFAULT_THRESHOLD, color="#64748b", linestyle=":", lw=1.2, label="Default 0.50")
        ax.set_title(name, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Classification Threshold")
        ax.set_ylabel("Score")
        ax.set_xlim(0.05, 0.95)
        ax.set_ylim(0.0, 1.05)
        ax.legend(loc="lower left", fontsize=7.5, ncol=2, frameon=True)

    fig.suptitle("Precision & Recall vs. Classification Threshold (Validation Set)", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    out_path = plots_dir / "01_precision_recall_vs_threshold.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_f1_f2_vs_threshold(runs: list[dict[str, Any]], plots_dir: Path) -> Path:
    """Plot F1 and F2 across thresholds for unweighted and weighted variants."""
    by_key = {(r["strategy"], r["model_name"]): r for r in runs}
    model_names = [r["model_name"] for r in runs if r["strategy"] == "unweighted"]

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9))
    for ax, name in zip(axes.flatten(), model_names):
        for strat, ls in [("unweighted", "--"), ("weighted", "-")]:
            run = by_key[(strat, name)]
            curve = run["grid_curve"]
            ts = [p["threshold"] for p in curve]
            f1s = [p["f1"] for p in curve]
            f2s = [p["f2"] for p in curve]
            ax.plot(ts, f1s, linestyle=ls, lw=1.9, color="#10b981", label=f"F1 ({strat})")
            ax.plot(ts, f2s, linestyle=ls, lw=2.1, color="#7c3aed", label=f"F2 ({strat})")

            bf2 = run["best_f2"]
            ax.scatter([bf2["threshold"]], [bf2["f2"]], color="#7c3aed", s=45, zorder=5)

        ax.axvline(DEFAULT_THRESHOLD, color="#64748b", linestyle=":", lw=1.2)
        ax.set_title(name, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Classification Threshold")
        ax.set_ylabel("F-Score")
        ax.set_xlim(0.05, 0.95)
        ax.set_ylim(0.0, 1.05)
        ax.legend(loc="lower left", fontsize=7.5, ncol=2, frameon=True)

    fig.suptitle("F1 & F2 Scores vs. Classification Threshold (Dots = Best-F2)", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    out_path = plots_dir / "02_f1_f2_vs_threshold.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_unweighted_vs_weighted(comparisons: list[dict[str, Any]], plots_dir: Path) -> Path:
    """Compare Unweighted vs Balanced-Weighted models on PR-AUC, Best F2, and Recall@BestF2."""
    models = [c["model_name"] for c in comparisons]
    x = np.arange(len(models))
    width = 0.34

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.0))
    panels = [
        (
            "Validation PR-AUC",
            [c["unweighted_pr_auc"] for c in comparisons],
            [c["weighted_pr_auc"] for c in comparisons],
        ),
        (
            "Best Validation F2-Score",
            [c["unweighted_best_f2"]["f2"] for c in comparisons],
            [c["weighted_best_f2"]["f2"] for c in comparisons],
        ),
        (
            "Recall at Best-F2 Threshold",
            [c["unweighted_best_f2"]["recall"] for c in comparisons],
            [c["weighted_best_f2"]["recall"] for c in comparisons],
        ),
    ]

    for ax, (title, vals_u, vals_w) in zip(axes, panels):
        b1 = ax.bar(x - width / 2, vals_u, width, label="Unweighted", color="#64748b", edgecolor="#1e293b", linewidth=0.5)
        b2 = ax.bar(x + width / 2, vals_w, width, label="Balanced Weighted", color="#4f46e5", edgecolor="#1e293b", linewidth=0.5)
        for bar, val in list(zip(b1, vals_u)) + list(zip(b2, vals_w)):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15, fontsize=9, fontweight="bold")
        ax.set_ylim(0, 1.08)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(loc="upper left", fontsize=8)

    fig.suptitle("Unweighted vs. Balanced Sample-Weighted Training", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path = plots_dir / "03_unweighted_vs_weighted_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fp_fn_tradeoff(runs: list[dict[str, Any]], plots_dir: Path) -> Path:
    """Compare False Negatives and False Positives at Default 0.50 vs Best-F2 Threshold."""
    labels = [f"{r['model_name']}\n({r['strategy'][:3].title()})" for r in runs]
    x = np.arange(len(runs))
    width = 0.36

    fn_def = [r["default_050"]["false_negatives"] for r in runs]
    fn_f2 = [r["best_f2"]["false_negatives"] for r in runs]
    fp_def = [r["default_050"]["false_positives"] for r in runs]
    fp_f2 = [r["best_f2"]["false_positives"] for r in runs]

    fig, axes = plt.subplots(2, 1, figsize=(13, 8.5))
    panels = [
        (axes[0], "False Negatives (Missed Failures — Lower is Better)", fn_def, fn_f2, "#94a3b8", "#ef4444"),
        (axes[1], "False Positives (False Alarms — Lower is Better)", fp_def, fp_f2, "#94a3b8", "#f59e0b"),
    ]
    for ax, title, v_def, v_tun, c1, c2 in panels:
        b1 = ax.bar(x - width / 2, v_def, width, label="Default Threshold (0.50)", color=c1, edgecolor="#1e293b", linewidth=0.5)
        b2 = ax.bar(x + width / 2, v_tun, width, label="Best-F2 Tuned Threshold", color=c2, edgecolor="#1e293b", linewidth=0.5)
        for bar, val in list(zip(b1, v_def)) + list(zip(b2, v_tun)):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{val}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5, fontweight="bold")
        ax.set_ylim(0, max(v_def + v_tun) * 1.18 + 4)
        ax.set_ylabel("Count (out of 2,000)")
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("False Negative & False Positive Trade-Off: Default 0.50 vs. Best-F2 Threshold", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    out_path = plots_dir / "04_fp_fn_tradeoff_default_vs_tuned.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_eight_pr_curves(
    runs: list[dict[str, Any]],
    pr_curves: dict[tuple[str, str], dict[str, np.ndarray]],
    positive_rate: float,
    plots_dir: Path,
) -> Path:
    """Plot Precision-Recall curves for all eight trained models."""
    fig, ax = plt.subplots(figsize=(9.5, 6.8))
    colors = {
        "Logistic Regression": "#64748b",
        "Decision Tree": "#f59e0b",
        "Random Forest": "#10b981",
        "Gradient Boosting": "#4f46e5",
    }

    for run in runs:
        strat = run["strategy"]
        name = run["model_name"]
        c = pr_curves[(strat, name)]
        ls = "--" if strat == "unweighted" else "-"
        lw = 1.8 if strat == "unweighted" else 2.2
        ax.plot(
            c["pr_recall"],
            c["pr_precision"],
            linestyle=ls,
            lw=lw,
            color=colors[name],
            label=f"{name} [{strat}] (PR-AUC={run['ranking_metrics']['pr_auc']:.4f})",
        )

    ax.axhline(y=positive_rate, color="#cbd5e1", linestyle=":", lw=1.4, label=f"No-Skill ({positive_rate:.4f})")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Recall (Failure Class)")
    ax.set_ylabel("Precision (Failure Class)")
    ax.set_title("Validation Precision-Recall Curves Across All 8 Models", fontsize=13, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8, frameon=True)
    fig.tight_layout()
    out_path = plots_dir / "05_pr_curves_eight_models.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def write_tuning_markdown(
    payload: dict[str, Any],
    plot_paths: list[Path],
    report_path: Path,
) -> None:
    """Write Phase 3D Markdown comparison and threshold tuning report."""
    runs = payload["runs"]
    comps = payload["strategy_comparison"]
    top = payload["top_candidates"]
    ws = payload["sample_weight_summary"]

    run_rows = []
    for r in runs:
        d = r["default_050"]
        f2 = r["best_f2"]
        f1 = r["best_f1"]
        run_rows.append(
            f"| {r['strategy']} | {r['model_name']} | {r['ranking_metrics']['pr_auc']:.4f} | "
            f"{d['precision']:.4f}/{d['recall']:.4f}/{d['f1']:.4f}/{d['f2']:.4f} (FN={d['false_negatives']}, FP={d['false_positives']}) | "
            f"**{f2['threshold']:.4f}** (P={f2['precision']:.4f}, R={f2['recall']:.4f}, F1={f2['f1']:.4f}, **F2={f2['f2']:.4f}**, FN={f2['false_negatives']}, FP={f2['false_positives']}) | "
            f"{f1['threshold']:.4f} (F1={f1['f1']:.4f}, F2={f1['f2']:.4f}, FN={f1['false_negatives']}, FP={f1['false_positives']}) |"
        )
    runs_table = "\n".join(
        [
            "| Strategy | Model | PR-AUC | Default 0.50 (P/R/F1/F2, Errors) | Best-F2 Threshold & Metrics | Best-F1 Threshold & Metrics |",
            "| --- | --- | ---: | --- | --- | --- |",
        ]
        + run_rows
    )

    comp_rows = []
    for c in comps:
        u = c["unweighted_best_f2"]
        w = c["weighted_best_f2"]
        comp_rows.append(
            f"| {c['model_name']} | {c['unweighted_pr_auc']:.4f} -> {c['weighted_pr_auc']:.4f} ({c['delta_pr_auc']:+.4f}) | "
            f"{u['f2']:.4f} (t={u['threshold']:.4f}) | {w['f2']:.4f} (t={w['threshold']:.4f}) | "
            f"Unw FN={u['false_negatives']}/FP={u['false_positives']} vs. Wgt FN={w['false_negatives']}/FP={w['false_positives']} |"
        )
    comp_table = "\n".join(
        [
            "| Model | PR-AUC (Unw -> Wgt, Δ) | Unweighted Best-F2 | Weighted Best-F2 | Error Trade-off at Best-F2 |",
            "| --- | --- | --- | --- | --- |",
        ]
        + comp_rows
    )

    top_lines = []
    for cand in top:
        m = cand["metrics_at_f2_threshold"]
        top_lines.append(
            f"{cand['rank']}. **{cand['strategy'].title()} {cand['model_name']}** — "
            f"`F2 = {m['f2']:.4f}` at threshold `{cand['selected_f2_threshold']:.4f}` "
            f"(Recall=`{m['recall']:.4f}`, Precision=`{m['precision']:.4f}`, F1=`{m['f1']:.4f}`, "
            f"PR-AUC=`{cand['pr_auc']:.4f}`, FN=`{m['false_negatives']}`, FP=`{m['false_positives']}`; "
            f"Best-F1 threshold=`{cand['selected_f1_threshold']:.4f}` with F1=`{cand['metrics_at_f1_threshold']['f1']:.4f}`)"
        )

    plot_lines = "\n".join(f"- `{p.name}`" for p in plot_paths)

    content = f"""# Phase 3D — Class Imbalance Handling & Validation Threshold Tuning

**Feature Set:** Phase 3C Experiment B (`6` original features + `temp_diff_k`, `power_proxy_w`) inside scikit-learn `Pipeline`.  
**Training Set:** `6,000` rows (`203` failures); **Validation Set:** `2,000` rows (`68` failures, `3.40%`).  
**Test Set Accessed:** `{payload['test_set_accessed']}` (strictly untouched).  
**Sample Weights (`compute_sample_weight("balanced", y=y_train)`):** Healthy (`0`) = `{ws['healthy_0_weight']}`, Failure (`1`) = `{ws['failure_1_weight']}`.

---

## 1. Key Principles Applied

- **PR-AUC measures probability ranking** across all thresholds and is unchanged by threshold selection.
- **Threshold tuning changes classification decisions** (`p >= threshold`), shifting the precision/recall and FP/FN balance using validation data only.
- **F2-score (`beta = 2`)** is the primary threshold-selection metric because missing a real machine failure (False Negative) is weighted more heavily than a false inspection alert (False Positive).
- *Note:* Optimal validation thresholds are candidates for final evaluation on the held-out test set and do **not** guarantee identical metrics on unseen data.

---

## 2. All Eight Experiments: Default `0.50` vs. Tuned Thresholds

{runs_table}

---

## 3. Unweighted vs. Balanced Sample-Weighted Summary

{comp_table}

---

## 4. Top Model & Threshold Candidates (For Phase 3E Final Evaluation — NOT Final Production Model)

{chr(10).join(top_lines)}

---

## 5. Generated Plots (`ml/reports/phase_3d_plots/`)

{plot_lines}
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(content, encoding="utf-8")


def run_phase_3d(
    data_path: Path = DEFAULT_DATA_PATH,
    metrics_json_path: Path = DEFAULT_METRICS_JSON,
    report_md_path: Path = DEFAULT_REPORT_MD,
    plots_dir: Path = DEFAULT_PLOTS_DIR,
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Execute Phase 3D imbalance and validation-only threshold tuning experiments."""
    df = load_raw_dataset(data_path)
    X, y = extract_features_and_target(df)
    splits = create_stratified_splits(X, y, random_state=random_state)

    # Strictly isolate train & validation; never touch splits.X_test or splits.y_test
    X_train, y_train = splits.X_train, splits.y_train
    X_val, y_val = splits.X_val, splits.y_val

    runs, pr_curves, weight_summary = run_imbalance_and_threshold_experiments(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        random_state=random_state,
    )
    comparisons = build_strategy_comparison(runs)
    top_candidates = identify_top_candidates(runs)

    plots_dir.mkdir(parents=True, exist_ok=True)
    val_pos_rate = float(y_val.mean())
    plot_paths = [
        plot_precision_recall_vs_threshold(runs, plots_dir),
        plot_f1_f2_vs_threshold(runs, plots_dir),
        plot_unweighted_vs_weighted(comparisons, plots_dir),
        plot_fp_fn_tradeoff(runs, plots_dir),
        plot_eight_pr_curves(runs, pr_curves, val_pos_rate, plots_dir),
    ]

    payload: dict[str, Any] = {
        "phase": "3D",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(data_path.relative_to(REPO_ROOT).as_posix())
        if data_path.is_relative_to(REPO_ROOT)
        else str(data_path),
        "dataset_sha256": compute_sha256(data_path),
        "random_seed": random_state,
        "target_column": TARGET_COLUMN,
        "feature_set": {
            "original_features": FEATURE_COLUMNS,
            "engineered_features": ENGINEERED_FEATURES,
            "formulas": ENGINEERED_FORMULAS,
            "total_input_features": len(FEATURE_COLUMNS) + len(ENGINEERED_FEATURES),
        },
        "excluded_columns": EXCLUDED_COLUMNS,
        "test_set_accessed": False,
        "class_weight_method": "compute_sample_weight(class_weight='balanced', y=y_train)",
        "sample_weight_summary": weight_summary,
        "threshold_selection_method": {
            "primary_criterion": "Validation F2-score (beta=2.0)",
            "secondary_reported": "Validation F1-score",
            "default_reference": DEFAULT_THRESHOLD,
            "candidate_pool": "19-point grid [0.05..0.95] + default 0.50 + validation PR-curve thresholds",
            "tie_breakers": ["f2", "f1", "recall", "closest_to_0.50"],
        },
        "splits": {
            "train_rows": int(len(X_train)),
            "train_failures": int((y_train == 1).sum()),
            "validation_rows": int(len(X_val)),
            "validation_failures": int((y_val == 1).sum()),
        },
        "environment": {
            "python_version": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "runs": runs,
        "strategy_comparison": comparisons,
        "top_candidates": top_candidates,
        "plots": [p.name for p in plot_paths],
    }

    metrics_json_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_tuning_markdown(payload, plot_paths, report_md_path)
    return payload


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Run Phase 3D imbalance and threshold tuning.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--metrics-json", type=Path, default=DEFAULT_METRICS_JSON)
    parser.add_argument("--report-md", type=Path, default=DEFAULT_REPORT_MD)
    parser.add_argument("--plots-dir", type=Path, default=DEFAULT_PLOTS_DIR)
    return parser.parse_args()


def main() -> None:
    """Run Phase 3D experiments and print concise summary."""
    args = parse_args()
    payload = run_phase_3d(
        data_path=args.data,
        metrics_json_path=args.metrics_json,
        report_md_path=args.report_md,
        plots_dir=args.plots_dir,
    )
    print("=== Phase 3D Imbalance & Threshold Tuning Completed ===")
    print(f"Test Set Accessed: {payload['test_set_accessed']}")
    print(f"Sample Weights:    {payload['sample_weight_summary']}")
    for r in payload["runs"]:
        d = r["default_050"]
        f2 = r["best_f2"]
        print(
            f"  {r['strategy']:<10} | {r['model_name']:<20} | PR-AUC={r['ranking_metrics']['pr_auc']:.4f} | "
            f"@0.50 F2={d['f2']:.4f} (FN={d['false_negatives']},FP={d['false_positives']}) | "
            f"BestF2={f2['f2']:.4f} @t={f2['threshold']:.4f} (R={f2['recall']:.4f},P={f2['precision']:.4f},FN={f2['false_negatives']},FP={f2['false_positives']})"
        )
    print("Top Candidate:", payload["top_candidates"][0]["strategy"], payload["top_candidates"][0]["model_name"], "@t=", payload["top_candidates"][0]["selected_f2_threshold"])


if __name__ == "__main__":
    main()
