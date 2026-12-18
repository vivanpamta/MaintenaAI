"""Focused tests for Phase 3E final model selection, evaluation, and Joblib reload."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from ml.scripts.finalize_model import (
    DEFAULT_TUNING_JSON,
    REPO_ROOT,
    finalize_and_evaluate,
    select_winning_candidate,
    train_selected_pipeline,
)
from ml.scripts.prepare_data import (
    DEFAULT_DATA_PATH,
    FEATURE_COLUMNS,
    RANDOM_SEED,
    create_stratified_splits,
    extract_features_and_target,
    load_raw_dataset,
)


def test_selection_rule_picks_highest_validation_f2_with_tie_breakers(tmp_path: Path):
    selection = select_winning_candidate(DEFAULT_TUNING_JSON)
    winner = selection["winner"]
    assert winner["model_name"] == "Random Forest"
    assert winner["strategy"] == "unweighted"
    assert winner["best_f2"]["f2"] == 0.7958

    # Synthetic tie-break check: equal F2 -> higher PR-AUC wins; equal F2+PR-AUC -> higher precision wins
    fake_runs = [
        {"model_name": "M1", "strategy": "unweighted", "ranking_metrics": {"pr_auc": 0.80}, "best_f2": {"f2": 0.75, "precision": 0.90}},
        {"model_name": "M2", "strategy": "unweighted", "ranking_metrics": {"pr_auc": 0.85}, "best_f2": {"f2": 0.75, "precision": 0.70}},
        {"model_name": "M3", "strategy": "weighted", "ranking_metrics": {"pr_auc": 0.85}, "best_f2": {"f2": 0.75, "precision": 0.80}},
    ] + [
        {"model_name": f"D{i}", "strategy": "unweighted", "ranking_metrics": {"pr_auc": 0.1}, "best_f2": {"f2": 0.1, "precision": 0.1}}
        for i in range(5)
    ]
    fake_file = tmp_path / "tuning.json"
    fake_file.write_text(json.dumps({"test_set_accessed": False, "runs": fake_runs}), encoding="utf-8")
    tie_winner = select_winning_candidate(fake_file)["winner"]
    assert tie_winner["model_name"] == "M3"


def test_finalize_artifact_fresh_process_reload_and_feature_enforcement(tmp_path: Path):
    artifact_path = tmp_path / "best_model.joblib"
    metadata_json = tmp_path / "model_metadata.json"
    eval_json = tmp_path / "final_model_evaluation.json"
    eval_md = tmp_path / "final_model_evaluation.md"
    plots_dir = tmp_path / "phase_3e_plots"

    payload = finalize_and_evaluate(
        data_path=DEFAULT_DATA_PATH,
        tuning_json_path=DEFAULT_TUNING_JSON,
        artifact_path=artifact_path,
        metadata_json_path=metadata_json,
        eval_json_path=eval_json,
        eval_md_path=eval_md,
        plots_dir=plots_dir,
        random_state=RANDOM_SEED,
    )

    assert artifact_path.exists()
    assert metadata_json.exists()
    assert eval_json.exists()
    assert eval_md.exists()
    assert len(payload["plots"]) == 4
    for plot_name in payload["plots"]:
        assert (plots_dir / plot_name).exists()

    tm = payload["final_test_metrics"]
    cm = tm["confusion_matrix"]
    assert cm["tp"] + cm["fn"] == 68
    assert cm["tn"] + cm["fp"] == 1932
    assert tm["threshold"] == payload["classification_threshold"]

    # Reload and verify predictions match before/after saving and in a fresh Python process
    df = load_raw_dataset(DEFAULT_DATA_PATH)
    X, y = extract_features_and_target(df)
    splits = create_stratified_splits(X, y, random_state=RANDOM_SEED)
    sample_X = splits.X_test.iloc[:5].copy()

    in_memory_pipeline = train_selected_pipeline(
        model_name=payload["model_name"],
        strategy=payload["class_weighting_strategy"],
        X_train=splits.X_train,
        y_train=splits.y_train,
        random_state=RANDOM_SEED,
    )
    in_memory_probs = in_memory_pipeline.predict_proba(sample_X)[:, 1].tolist()

    loaded_local = joblib.load(artifact_path)
    expected_probs = loaded_local.predict_proba(sample_X)[:, 1].tolist()
    np.testing.assert_allclose(expected_probs, in_memory_probs, rtol=0, atol=0)

    # Verify missing required feature is rejected cleanly
    with pytest.raises(KeyError):
        loaded_local.predict_proba(sample_X.drop(columns=["Torque"]))

    # Verify reordered DataFrame with the 6 features gives identical probabilities
    reordered_probs = loaded_local.predict_proba(sample_X[list(reversed(FEATURE_COLUMNS))])[:, 1].tolist()
    np.testing.assert_allclose(reordered_probs, expected_probs, rtol=0, atol=0)

    # Fresh subprocess reload check
    sample_json = sample_X.to_json(orient="records")
    script = (
        "import json, joblib, pandas as pd; "
        f"m = joblib.load(r'{artifact_path}'); "
        f"df = pd.DataFrame(json.loads({sample_json!r})); "
        "print(json.dumps(m.predict_proba(df)[:, 1].tolist()))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    fresh_probs = json.loads(proc.stdout.strip())
    np.testing.assert_allclose(fresh_probs, expected_probs, rtol=0, atol=0)
