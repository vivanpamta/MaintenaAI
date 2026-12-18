"""Download and verify the official UCI AI4I 2020 Predictive Maintenance Dataset."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

import certifi
import pandas as pd
import requests

UCI_DATASET_ID = 601
UCI_API_URL = f"https://archive.ics.uci.edu/api/dataset?id={UCI_DATASET_ID}"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_PATH = REPO_ROOT / "ml" / "data" / "raw" / "ai4i2020.csv"

EXPECTED_ROWS = 10_000
EXPECTED_COLUMNS = [
    "UID",
    "Product ID",
    "Type",
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]
VALID_MACHINE_TYPES = {"L", "M", "H"}
BINARY_COLUMNS = ["Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]


def fetch_uci_data_url(api_url: str = UCI_API_URL) -> str:
    """Fetch the official dataset CSV URL from the UCI ML Repository API."""
    response = requests.get(api_url, verify=certifi.where(), timeout=30)
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") != 200 or not payload.get("data", {}).get("data_url"):
        raise RuntimeError(f"UCI API did not return a valid data_url: {payload}")
    return str(payload["data"]["data_url"])


def download_raw_csv(data_url: str, destination: Path, force: bool = False) -> bool:
    """Download raw CSV bytes to destination unless already present and force is False."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0 and not force:
        return False

    response = requests.get(data_url, verify=certifi.where(), timeout=60)
    response.raise_for_status()
    if not response.content:
        raise RuntimeError(f"Downloaded empty response from {data_url}")

    destination.write_bytes(response.content)
    return True


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_dataset(file_path: Path) -> dict[str, Any]:
    """Validate file existence, schema, row count, integrity, and domain values."""
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    file_size = file_path.stat().st_size
    if file_size == 0:
        raise ValueError(f"Dataset file is empty: {file_path}")

    df = pd.read_csv(file_path)
    actual_columns = list(df.columns)
    if actual_columns != EXPECTED_COLUMNS:
        raise ValueError(
            f"Unexpected columns.\nExpected: {EXPECTED_COLUMNS}\nActual:   {actual_columns}"
        )

    row_count = len(df)
    if row_count != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} rows, found {row_count}")

    missing_total = int(df.isna().sum().sum())
    dup_uid = int(df["UID"].duplicated().sum())
    dup_product_id = int(df["Product ID"].duplicated().sum())

    if missing_total > 0:
        raise ValueError(f"Dataset contains {missing_total} missing values")
    if dup_uid > 0 or dup_product_id > 0:
        raise ValueError(
            f"Duplicate identifiers found: UID={dup_uid}, Product ID={dup_product_id}"
        )

    observed_types = sorted(df["Type"].unique().tolist())
    if not set(observed_types).issubset(VALID_MACHINE_TYPES):
        raise ValueError(f"Invalid machine types found: {observed_types}")

    binary_summary: dict[str, list[int]] = {}
    for col in BINARY_COLUMNS:
        unique_vals = sorted(int(v) for v in df[col].unique().tolist())
        if not set(unique_vals).issubset({0, 1}):
            raise ValueError(f"Column '{col}' contains non-binary values: {unique_vals}")
        binary_summary[col] = unique_vals

    return {
        "file_path": str(file_path),
        "file_size_bytes": file_size,
        "sha256": compute_sha256(file_path),
        "rows": row_count,
        "columns": len(actual_columns),
        "column_names": actual_columns,
        "missing_values": missing_total,
        "duplicate_uid": dup_uid,
        "duplicate_product_id": dup_product_id,
        "machine_types": observed_types,
        "binary_label_values": binary_summary,
    }


def print_verification_report(
    source_url: str, downloaded: bool, report: dict[str, Any]
) -> None:
    """Print a clean, human-readable verification report."""
    action = "Downloaded fresh copy" if downloaded else "Verified existing local file"
    print("=== UCI AI4I 2020 Dataset Verification Report ===")
    print(f"Action:                {action}")
    print(f"UCI API Endpoint:      {UCI_API_URL}")
    print(f"Resolved Source URL:   {source_url}")
    print(f"Local File Path:       {report['file_path']}")
    print(f"File Size (bytes):     {report['file_size_bytes']}")
    print(f"SHA-256 Checksum:      {report['sha256']}")
    print(f"Row Count:             {report['rows']} (expected {EXPECTED_ROWS})")
    print(f"Column Count:          {report['columns']} (expected {len(EXPECTED_COLUMNS)})")
    print(f"Missing Values:        {report['missing_values']}")
    print(f"Duplicate UID:         {report['duplicate_uid']}")
    print(f"Duplicate Product ID:  {report['duplicate_product_id']}")
    print(f"Machine Types:         {report['machine_types']}")
    print(f"Binary Label Domains:  {report['binary_label_values']}")
    print("Verification Status:   PASSED")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Download and verify the official UCI AI4I 2020 dataset."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination path for ai4i2020.csv",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download the CSV even if it already exists locally.",
    )
    return parser.parse_args()


def main() -> None:
    """Run dataset acquisition and verification."""
    args = parse_args()
    needs_download = (
        args.force or not args.output.exists() or args.output.stat().st_size == 0
    )
    if needs_download:
        source_url = fetch_uci_data_url()
        downloaded = download_raw_csv(source_url, args.output, force=args.force)
    else:
        source_url = "Local file (originally fetched from UCI ID 601)"
        downloaded = False
    report = verify_dataset(args.output)
    print_verification_report(source_url, downloaded, report)


if __name__ == "__main__":
    main()
