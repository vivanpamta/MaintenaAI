"""Focused tests for Phase 3D class imbalance handling and threshold tuning."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ml.scripts.feature_experiments import run_feature_experiments
from ml.scripts.prepare_data import (
    DEFAULT_DATA_PATH,
    RANDOM_SEED,
    create_stratified_splits,
    extract_features_and_target,
    load_raw_dataset,
)
from ml.scripts.threshold_tuning import (
    evaluate_at_threshold,
    run_imbalance_and_threshold_experiments,
    run_phase_3d,
    tune_thresholds_on_validation,
)


def test_evaluate_at_threshold_and_tuning_invariants():
    y_true = np.array([0, 0, 0, 1, 1])
    y_prob = np.array([0.1, 0.3, 0.6, 0.4, 0.9])

    m_def = evaluate_at_threshold(y_true, y_prob, 0.5)
    assert m_def["confusion_matrix"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 1}

    tuned = tune_thresholds_on_validation(y_true, y_prob)
    assert tuned["best_f2"]["f2"] >= tuned["default_050"]["f2"]
    assert tuned["best_f1"]["f1"] >= tuned["default_050"]["f1"]


def test_imbalance_experiments_match_3c_unweighted_and_train_weights():
    df = load_raw_dataset(DEFAULT_DATA_PATH)
    X, y = extract_features_and_target(df)
    splits = create_stratified_splits(X, y, random_state=RANDOM_SEED)

    runs_3c, _ = run_feature_experiments(
        X_train=splits.X_train,
        y_train=splits.y_train,
        X_val=splits.X_val,
        y_val=splits.y_val,
        random_state=RANDOM_SEED,
    )
    exp_b_3c = {r["model_name"]: r["metrics"] for r in runs_3c if r["experiment"] == "B"}

    runs, pr_curves, weight_summary = run_imbalance_and_threshold_experiments(
        X_train=splits.X_train,
        y_train=splits.y_train,
        X_val=splits.X_val,
        y_val=splits.y_val,
        random_state=RANDOM_SEED,
    )

    assert len(runs) == 8
    assert len(pr_curves) == 8
    assert weight_summary["computed_on_rows"] == 6000
    assert weight_summary["failure_1_weight"] > weight_summary["healthy_0_weight"]

    for r in runs:
        if r["strategy"] == "unweighted":
            ref = exp_b_3c[r["model_name"]]
            # Probability-ranking metrics must match Phase 3C identically
            assert r["ranking_metrics"]["pr_auc"] == ref["pr_auc"]
            assert r["ranking_metrics"]["roc_auc"] == ref["roc_auc"]

            cm_3d = r["default_050"]["confusion_matrix"]
            cm_3c = ref["confusion_matrix"]
            if r["model_name"] == "Random Forest":
                # Phase 3D uses (p >= 0.50), whereas Phase 3C's pipeline.predict() breaks
                # an exact 0.50 tie (1 positive RF validation row) as class 0 via argmax.
                assert cm_3d["tp"] == cm_3c["tp"] + 1
                assert cm_3d["fn"] == cm_3c["fn"] - 1
                assert cm_3d["fp"] == cm_3c["fp"]
                assert cm_3d["tn"] == cm_3c["tn"]
            else:
                assert r["default_050"]["f1"] == ref["f1"]
                assert r["default_050"]["recall"] == ref["recall"]

        for key in ("default_050", "best_f2", "best_f1"):
            cm = r[key]["confusion_matrix"]
            assert cm["tp"] + cm["fn"] == 68
            assert cm["tn"] + cm["fp"] == 1932

        assert r["best_f2"]["f2"] >= r["default_050"]["f2"]
        assert r["best_f1"]["f1"] >= r["default_050"]["f1"]


def test_run_phase_3d_outputs_and_no_test_access(tmp_path: Path):
    metrics_json = tmp_path / "threshold_tuning.json"
    report_md = tmp_path / "threshold_tuning.md"
    plots_dir = tmp_path / "phase_3d_plots"

    payload = run_phase_3d(
        data_path=DEFAULT_DATA_PATH,
        metrics_json_path=metrics_json,
        report_md_path=report_md,
        plots_dir=plots_dir,
        random_state=RANDOM_SEED,
    )

    assert payload["test_set_accessed"] is False
    assert metrics_json.exists()
    assert report_md.exists()

    loaded = json.loads(metrics_json.read_text(encoding="utf-8"))
    assert len(loaded["runs"]) == 8
    assert len(loaded["strategy_comparison"]) == 4
    assert len(loaded["top_candidates"]) == 3
    assert len(loaded["plots"]) == 5
    for plot_name in loaded["plots"]:
        assert (plots_dir / plot_name).exists()
        assert (plots_dir / plot_name).stat().st_size > 0
