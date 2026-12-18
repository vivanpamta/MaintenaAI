"""Focused tests for Phase 3A data preparation, splitting, and preprocessing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.pipeline import Pipeline

from ml.scripts.prepare_data import (
    DEFAULT_DATA_PATH,
    EXCLUDED_COLUMNS,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    RANDOM_SEED,
    TARGET_COLUMN,
    build_preprocessor,
    create_stratified_splits,
    extract_features_and_target,
    load_raw_dataset,
    prepare_and_record,
)

EXPECTED_SHA256 = "ffc3c28f35b1a1636eacd2bf46aca0ff5e795b4a8eb934309c5819079e9b5a18"


@pytest.fixture(scope="module")
def raw_df():
    return load_raw_dataset(DEFAULT_DATA_PATH)


def test_feature_selection_and_no_leakage(raw_df):
    X, y = extract_features_and_target(raw_df)

    assert list(X.columns) == FEATURE_COLUMNS
    assert len(X.columns) == 6
    assert y.name == TARGET_COLUMN
    assert X.isna().sum().sum() == 0
    assert y.isna().sum() == 0

    for forbidden in EXCLUDED_COLUMNS + [TARGET_COLUMN]:
        assert forbidden not in X.columns


def test_stratified_split_sizes_overlap_and_class_balance(raw_df):
    X, y = extract_features_and_target(raw_df)
    splits = create_stratified_splits(X, y, random_state=RANDOM_SEED)

    assert len(splits.X_train) == 6000
    assert len(splits.X_val) == 2000
    assert len(splits.X_test) == 2000

    train_idx = set(splits.X_train.index)
    val_idx = set(splits.X_val.index)
    test_idx = set(splits.X_test.index)

    assert train_idx.isdisjoint(val_idx)
    assert train_idx.isdisjoint(test_idx)
    assert val_idx.isdisjoint(test_idx)
    assert len(train_idx | val_idx | test_idx) == 10000

    overall_rate = y.mean()
    for y_part in (splits.y_train, splits.y_val, splits.y_test):
        assert abs(y_part.mean() - overall_rate) < 0.001


def test_split_is_deterministic_with_seed_42(raw_df):
    X, y = extract_features_and_target(raw_df)
    first = create_stratified_splits(X, y, random_state=RANDOM_SEED)
    second = create_stratified_splits(X, y, random_state=RANDOM_SEED)

    assert first.X_train.index.equals(second.X_train.index)
    assert first.X_val.index.equals(second.X_val.index)
    assert first.X_test.index.equals(second.X_test.index)


def test_preprocessor_fits_only_on_training_data_and_pipeline_compatible(raw_df):
    X, y = extract_features_and_target(raw_df)
    splits = create_stratified_splits(X, y, random_state=RANDOM_SEED)

    pipe = Pipeline(steps=[("preprocessor", build_preprocessor())])
    X_train_t = pipe.fit_transform(splits.X_train)
    X_val_t = pipe.transform(splits.X_val)

    assert X_train_t.shape == (6000, 8)
    assert X_val_t.shape == (2000, 8)
    assert np.isfinite(X_train_t).all()
    assert np.isfinite(X_val_t).all()

    scaler = pipe.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"]
    assert int(np.asarray(scaler.n_samples_seen_).ravel()[0]) == 6000
    np.testing.assert_allclose(
        scaler.mean_,
        splits.X_train[NUMERIC_FEATURES].mean().to_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )


def test_prepare_and_record_metadata(tmp_path: Path):
    meta_file = tmp_path / "data_preparation.json"
    metadata = prepare_and_record(data_path=DEFAULT_DATA_PATH, metadata_path=meta_file)

    assert meta_file.exists()
    loaded = json.loads(meta_file.read_text(encoding="utf-8"))
    assert loaded["dataset_sha256"] == EXPECTED_SHA256
    assert loaded["random_seed"] == 42
    assert loaded["splits"]["train"]["row_count"] == 6000
    assert loaded["splits"]["validation"]["row_count"] == 2000
    assert loaded["splits"]["test"]["row_count"] == 2000
    assert loaded["preprocessing_config"]["fitted_sample_count"] == 6000
    assert all(loaded["checks"].values())
