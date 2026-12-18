"""Focused tests for Phase 3B baseline model training and validation comparison."""

from __future__ import annotations

import json
from pathlib import Path

from ml.scripts.prepare_data import (
    DEFAULT_DATA_PATH,
    FEATURE_COLUMNS,
    RANDOM_SEED,
    create_stratified_splits,
    extract_features_and_target,
    load_raw_dataset,
)
from ml.scripts.train_models import (
    build_model_pipeline,
    get_baseline_models,
    run_validation_experiment,
    select_strongest_candidate,
    train_and_compare,
)


def test_baseline_pipelines_and_validation_metrics():
    df = load_raw_dataset(DEFAULT_DATA_PATH)
    X, y = extract_features_and_target(df)
    splits = create_stratified_splits(X, y, random_state=RANDOM_SEED)

    results, curves = run_validation_experiment(
        X_train=splits.X_train,
        y_train=splits.y_train,
        X_val=splits.X_val,
        y_val=splits.y_val,
        random_state=RANDOM_SEED,
    )

    expected_names = [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting",
    ]
    assert [r["model_name"] for r in results] == expected_names
    assert set(curves.keys()) == set(expected_names)

    for item in results:
        m = item["metrics"]
        cm = m["confusion_matrix"]
        assert cm["tp"] + cm["fn"] == 68
        assert cm["tn"] + cm["fp"] == 1932
        assert m["false_negatives"] == cm["fn"]
        assert m["false_positives"] == cm["fp"]
        for score_key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"):
            assert 0.0 <= m[score_key] <= 1.0

    candidate = select_strongest_candidate(results)
    assert candidate["candidate_model"] in expected_names
    assert "NOT final" in candidate["status"]


def test_pipeline_structure_uses_six_features():
    models = get_baseline_models(random_state=RANDOM_SEED)
    for estimator in models.values():
        pipe = build_model_pipeline(estimator)
        assert list(pipe.named_steps.keys()) == ["preprocessor", "classifier"]
        assert pipe.named_steps["preprocessor"].transformers[0][2] == ["Type"]
        assert pipe.named_steps["preprocessor"].transformers[1][2] == FEATURE_COLUMNS[1:]


def test_train_and_compare_outputs_and_no_test_access(tmp_path: Path):
    metrics_json = tmp_path / "model_comparison.json"
    report_md = tmp_path / "model_comparison.md"
    plots_dir = tmp_path / "phase_3b_plots"

    payload = train_and_compare(
        data_path=DEFAULT_DATA_PATH,
        metrics_json_path=metrics_json,
        report_md_path=report_md,
        plots_dir=plots_dir,
        random_state=RANDOM_SEED,
    )

    assert payload["test_set_accessed"] is False
    assert payload["feature_columns"] == FEATURE_COLUMNS
    assert metrics_json.exists()
    assert report_md.exists()

    loaded = json.loads(metrics_json.read_text(encoding="utf-8"))
    assert len(loaded["models"]) == 4
    assert len(loaded["plots"]) == 4
    for plot_name in loaded["plots"]:
        assert (plots_dir / plot_name).exists()
        assert (plots_dir / plot_name).stat().st_size > 0
