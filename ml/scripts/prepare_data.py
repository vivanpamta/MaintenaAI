"""Phase 3A: Data preparation, stratified splitting, and preprocessing pipeline."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.scripts.download_data import EXPECTED_COLUMNS, compute_sha256

DEFAULT_DATA_PATH = REPO_ROOT / "ml" / "data" / "raw" / "ai4i2020.csv"
DEFAULT_METADATA_PATH = REPO_ROOT / "ml" / "reports" / "data_preparation.json"

RANDOM_SEED = 42
TRAIN_RATIO = 0.60
VAL_RATIO = 0.20
TEST_RATIO = 0.20

TARGET_COLUMN = "Machine failure"
CATEGORICAL_FEATURES = ["Type"]
NUMERIC_FEATURES = [
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES

EXCLUDED_IDENTIFIER_COLUMNS = ["UID", "Product ID"]
EXCLUDED_LEAKAGE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
EXCLUDED_COLUMNS = EXCLUDED_IDENTIFIER_COLUMNS + EXCLUDED_LEAKAGE_COLUMNS


@dataclass(frozen=True)
class DataSplits:
    """Container for separated feature/target stratified splits."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def load_raw_dataset(data_path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the raw dataset and verify expected schema and completeness."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    df = pd.read_csv(data_path)
    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(
            f"Unexpected dataset columns.\nExpected: {EXPECTED_COLUMNS}\nActual: {list(df.columns)}"
        )
    if df.isna().any().any():
        raise ValueError("Dataset contains unexpected missing values.")
    return df


def extract_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate the 6 original input features (X) and binary target (y)."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()

    forbidden = set(EXCLUDED_COLUMNS + [TARGET_COLUMN])
    leaked = forbidden.intersection(X.columns)
    if leaked:
        raise ValueError(f"Forbidden columns found in feature matrix X: {sorted(leaked)}")
    if list(X.columns) != FEATURE_COLUMNS:
        raise ValueError(f"Expected features {FEATURE_COLUMNS}, got {list(X.columns)}")
    if X.isna().any().any() or y.isna().any():
        raise ValueError("Missing values found in X or y.")

    return X, y


def create_stratified_splits(
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int = RANDOM_SEED,
) -> DataSplits:
    """Create reproducible 60/20/20 stratified train/validation/test splits."""
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=TEST_RATIO,
        stratify=y,
        random_state=random_state,
    )

    val_fraction_of_remaining = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_fraction_of_remaining,
        stratify=y_train_val,
        random_state=random_state,
    )

    validate_splits(X, y, DataSplits(X_train, X_val, X_test, y_train, y_val, y_test))
    return DataSplits(X_train, X_val, X_test, y_train, y_val, y_test)


def validate_splits(X: pd.DataFrame, y: pd.Series, splits: DataSplits) -> None:
    """Verify split sizes, zero index overlap, and stratified class representation."""
    train_idx = set(splits.X_train.index)
    val_idx = set(splits.X_val.index)
    test_idx = set(splits.X_test.index)

    if train_idx & val_idx or train_idx & test_idx or val_idx & test_idx:
        raise AssertionError("Row overlap detected across train/validation/test splits.")

    total_split_rows = len(train_idx) + len(val_idx) + len(test_idx)
    if total_split_rows != len(X):
        raise AssertionError(f"Split rows ({total_split_rows}) != total rows ({len(X)}).")

    if not (
        splits.X_train.index.equals(splits.y_train.index)
        and splits.X_val.index.equals(splits.y_val.index)
        and splits.X_test.index.equals(splits.y_test.index)
    ):
        raise AssertionError("Feature/target index mismatch in one or more splits.")

    overall_rate = float(y.mean())
    for name, y_part in [
        ("train", splits.y_train),
        ("validation", splits.y_val),
        ("test", splits.y_test),
    ]:
        part_rate = float(y_part.mean())
        if abs(part_rate - overall_rate) > 0.002:
            raise AssertionError(
                f"Stratification drift in {name}: {part_rate:.4f} vs overall {overall_rate:.4f}"
            )


def build_preprocessor() -> ColumnTransformer:
    """Build reusable scikit-learn ColumnTransformer for the 6 original features."""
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
            ("num", numeric_pipeline, NUMERIC_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def summarize_target_split(y_part: pd.Series, total_rows: int) -> dict[str, Any]:
    """Compute row and class-distribution summary for a target Series."""
    n_rows = int(len(y_part))
    failures = int((y_part == 1).sum())
    healthy = int((y_part == 0).sum())
    return {
        "row_count": n_rows,
        "dataset_share_pct": round(n_rows / total_rows * 100.0, 2),
        "healthy_count": healthy,
        "failure_count": failures,
        "healthy_pct": round(healthy / n_rows * 100.0, 4),
        "failure_pct": round(failures / n_rows * 100.0, 4),
    }


def prepare_and_record(
    data_path: Path = DEFAULT_DATA_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Run data preparation, fit preprocessor on train only, validate, and save metadata."""
    df = load_raw_dataset(data_path)
    X, y = extract_features_and_target(df)
    splits = create_stratified_splits(X, y, random_state=random_state)

    # Verify determinism with the same seed without modifying raw data
    splits_repeat = create_stratified_splits(X, y, random_state=random_state)
    deterministic = (
        splits.X_train.index.equals(splits_repeat.X_train.index)
        and splits.X_val.index.equals(splits_repeat.X_val.index)
        and splits.X_test.index.equals(splits_repeat.X_test.index)
    )
    if not deterministic:
        raise AssertionError("Stratified split is not deterministic for seed 42.")

    # Fit preprocessing strictly on training data; keep test set untouched
    preprocessor = build_preprocessor()
    X_train_processed = preprocessor.fit_transform(splits.X_train)
    X_val_processed = preprocessor.transform(splits.X_val)

    scaler: StandardScaler = preprocessor.named_transformers_["num"].named_steps["scaler"]
    n_train = len(splits.X_train)
    fitted_samples = int(np.asarray(scaler.n_samples_seen_).ravel()[0])
    if fitted_samples != n_train:
        raise AssertionError(
            f"Preprocessor fitted on {fitted_samples} rows instead of train count {n_train}."
        )
    if not np.isfinite(X_train_processed).all() or not np.isfinite(X_val_processed).all():
        raise AssertionError("Non-finite values found after preprocessing.")

    transformed_names = [str(name) for name in preprocessor.get_feature_names_out()]
    total_rows = len(df)

    metadata: dict[str, Any] = {
        "phase": "3A",
        "dataset_path": str(data_path.relative_to(REPO_ROOT).as_posix()),
        "dataset_sha256": compute_sha256(data_path),
        "random_seed": random_state,
        "split_ratios": {
            "train": TRAIN_RATIO,
            "validation": VAL_RATIO,
            "test": TEST_RATIO,
        },
        "target_column": TARGET_COLUMN,
        "feature_columns": FEATURE_COLUMNS,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "excluded_identifier_columns": EXCLUDED_IDENTIFIER_COLUMNS,
        "excluded_leakage_columns": EXCLUDED_LEAKAGE_COLUMNS,
        "preprocessing_config": {
            "transformer": "ColumnTransformer",
            "categorical_steps": [
                "SimpleImputer(strategy='most_frequent')",
                "OneHotEncoder(handle_unknown='ignore', sparse_output=False)",
            ],
            "numeric_steps": [
                "SimpleImputer(strategy='median')",
                "StandardScaler()",
            ],
            "remainder": "drop",
            "fitted_on": "train_only",
            "fitted_sample_count": fitted_samples,
            "transformed_feature_count": len(transformed_names),
            "transformed_feature_names": transformed_names,
        },
        "splits": {
            "total": summarize_target_split(y, total_rows),
            "train": summarize_target_split(splits.y_train, total_rows),
            "validation": summarize_target_split(splits.y_val, total_rows),
            "test": summarize_target_split(splits.y_test, total_rows),
        },
        "checks": {
            "schema_valid": True,
            "no_missing_values": True,
            "no_excluded_columns_in_features": True,
            "no_row_overlap": True,
            "deterministic_split": deterministic,
            "fitted_on_train_only": fitted_samples == n_train,
            "test_set_untouched_during_fit": True,
        },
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
    }

    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def print_summary(metadata: dict[str, Any], metadata_path: Path) -> None:
    """Print Phase 3A verification summary."""
    print("=== Phase 3A Data Preparation Summary ===")
    print(f"Dataset SHA-256:  {metadata['dataset_sha256']}")
    print(f"Random Seed:      {metadata['random_seed']}")
    print(f"Target:           {metadata['target_column']}")
    print(f"Input Features:   {metadata['feature_columns']}")
    print(
        f"Excluded Cols:    {metadata['excluded_identifier_columns'] + metadata['excluded_leakage_columns']}"
    )
    print(
        f"Preprocessor:     fitted on {metadata['preprocessing_config']['fitted_sample_count']} train rows -> "
        f"{metadata['preprocessing_config']['transformed_feature_count']} output features"
    )
    for split_name in ["total", "train", "validation", "test"]:
        s = metadata["splits"][split_name]
        print(
            f"  {split_name:<10} rows={s['row_count']:>5} ({s['dataset_share_pct']:>5.1f}%) | "
            f"healthy={s['healthy_count']:>4} ({s['healthy_pct']:>6.2f}%) | "
            f"failure={s['failure_count']:>3} ({s['failure_pct']:>5.2f}%)"
        )
    print(f"Metadata saved:   {metadata_path}")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Prepare and validate Phase 3A data splits.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA_PATH)
    return parser.parse_args()


def main() -> None:
    """Run Phase 3A preparation and print summary."""
    args = parse_args()
    metadata = prepare_and_record(data_path=args.data, metadata_path=args.metadata)
    print_summary(metadata, args.metadata)


if __name__ == "__main__":
    main()
