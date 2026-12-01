"""Download, validate and load the public IBM Telco Customer Churn dataset."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import sys

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PATH = RAW_DIR / "Telco-Customer-Churn.csv"
DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
EXPECTED_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges", "Churn",
]
EXPECTED_ROWS = 7043


def validate_dataset(path: str | Path) -> tuple[int, int]:
    """Validate required source fields, duplicate IDs and expected sample shape."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}. Run `python -m pipeline.ingestion`.")
    frame = pd.read_csv(path, dtype={"TotalCharges": "string"}, keep_default_na=False)
    missing_columns = sorted(set(EXPECTED_COLUMNS).difference(frame.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing expected source columns: {missing_columns}")
    if frame.empty:
        raise ValueError("Dataset contains no records.")
    if frame["customerID"].duplicated().any():
        raise ValueError("Dataset contains duplicate customerID values.")
    if len(frame.columns) != len(EXPECTED_COLUMNS):
        raise ValueError(
            f"Expected exactly {len(EXPECTED_COLUMNS)} original source columns; "
            f"found {len(frame.columns)}. Check that the raw CSV has not been preprocessed."
        )
    if len(frame) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} customer records; found {len(frame)}.")
    return len(frame), len(frame.columns)


def download_dataset(force: bool = False, timeout: int = 60) -> Path:
    """Download the original IBM CSV and validate it before accepting the file."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if DATA_PATH.exists() and not force:
        validate_dataset(DATA_PATH)
        return DATA_PATH

    response = requests.get(DATASET_URL, timeout=timeout)
    response.raise_for_status()
    if not response.content or len(response.content) < 100_000:
        raise ValueError("Dataset download was empty or unexpectedly small.")

    temporary_path = DATA_PATH.with_suffix(".csv.download")
    temporary_path.write_bytes(response.content)
    try:
        validate_dataset(temporary_path)
        temporary_path.replace(DATA_PATH)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return DATA_PATH


def load_dataset(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load original data without silently converting whitespace-only cells."""
    validate_dataset(path)
    return pd.read_csv(path, dtype={"TotalCharges": "string"}, keep_default_na=False)


def file_sha256(path: str | Path = DATA_PATH) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    try:
        path = download_dataset(force="--force" in sys.argv)
        rows, columns = validate_dataset(path)
        print(f"Dataset saved: {path}")
        print(f"Validated dimensions: {rows:,} rows × {columns} columns")
        print(f"SHA-256: {file_sha256(path)}")
    except Exception as exc:
        print(f"Dataset ingestion failed: {exc}", file=sys.stderr)
        raise
