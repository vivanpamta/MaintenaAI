"""Focused tests for Phase 3C feature engineering experiments."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.scripts.feature_experiments import (
    DomainFeatureEngineer,
    ENGINEERED_FEATURES,
    build_engineered_model_pipeline,
    run_all_feature_experiments,
    run_feature_experiments,
)
from ml.scripts.prepare_data import (
    DEFAULT_DATA_PATH,
    FEATURE_COLUMNS,
    RANDOM_SEED,
    create_stratified_splits,
    extract_features_and_target,
    load_raw_dataset,
)
from ml.scripts.train_models import get_baseline_models, run_validation_experiment


def test_domain_feature_engineer_formulas_and_preservation():
    sample = pd.DataFrame(
        {
            "Type": ["M", "L"],
            "Air temperature": [300.0, 298.5],
            "Process temperature": [310.5, 308.0],
            "Rotational speed": [1500, 1400],
            "Torque": [40.0, 50.0],
            "Tool wear": [10, 120],
        }
    )
    engineer = DomainFeatureEngineer()
    transformed = engineer.fit_transform(sample)

    assert list(transformed.columns) == FEATURE_COLUMNS + ENGINEERED_FEATURES
    np.testing.assert_allclose(transformed["temp_diff_k"], [10.5, 9.5])
    np.testing.assert_allclose(transformed["power_proxy_w"], [60000.0, 70000.0])


def test_experiment_a_matches_phase_3b_and_b_adds_features():
    df = load_raw_dataset(DEFAULT_DATA_PATH)
    X, y = extract_features_and_target(df)
    splits = create_stratified_splits(X, y, random_state=RANDOM_SEED)

    baseline_results, _ = run_validation_experiment(
        X_train=splits.X_train,
        y_train=splits.y_train,
        X_val=splits.X_val,
        y_val=splits.y_val,
        random_state=RANDOM_SEED,
    )
    runs, curves = run_feature_experiments(
        X_train=splits.X_train,
        y_train=splits.y_train,
        X_val=splits.X_val,
        y_val=splits.y_val,
        random_state=RANDOM_SEED,
    )

    assert len(runs) == 8
    assert len(curves) == 8

    runs_a = [r for r in runs if r["experiment"] == "A"]
    runs_b = [r for r in runs if r["experiment"] == "B"]
    assert len(runs_a) == 4
    assert len(runs_b) == 4

    for base_r, exp_a_r in zip(baseline_results, runs_a):
        assert base_r["model_name"] == exp_a_r["model_name"]
        assert base_r["metrics"] == exp_a_r["metrics"]
        assert exp_a_r["input_feature_count"] == 6
        assert exp_a_r["transformed_feature_count"] == 8

    for exp_b_r in runs_b:
        assert exp_b_r["input_feature_count"] == 8
        assert exp_b_r["transformed_feature_count"] == 10


def test_engineered_pipeline_structure():
    estimator = get_baseline_models(random_state=RANDOM_SEED)["Random Forest"]
    pipe = build_engineered_model_pipeline(estimator)
    assert list(pipe.named_steps.keys()) == ["feature_engineer", "preprocessor", "classifier"]


def test_run_all_feature_experiments_outputs_and_isolation(tmp_path: Path):
    metrics_json = tmp_path / "feature_experiments.json"
    report_md = tmp_path / "feature_experiments.md"
    plots_dir = tmp_path / "phase_3c_plots"

    payload = run_all_feature_experiments(
        data_path=DEFAULT_DATA_PATH,
        metrics_json_path=metrics_json,
        report_md_path=report_md,
        plots_dir=plots_dir,
        random_state=RANDOM_SEED,
    )

    assert payload["test_set_accessed"] is False
    assert payload["classification_threshold"] == 0.50
    assert metrics_json.exists()
    assert report_md.exists()

    loaded = json.loads(metrics_json.read_text(encoding="utf-8"))
    assert len(loaded["runs"]) == 8
    assert len(loaded["per_model_comparison"]) == 4
    assert len(loaded["plots"]) == 4
    for plot_name in loaded["plots"]:
        assert (plots_dir / plot_name).exists()
        assert (plots_dir / plot_name).stat().st_size > 0
