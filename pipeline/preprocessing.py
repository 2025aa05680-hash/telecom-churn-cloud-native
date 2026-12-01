"""Auditable preprocessing for the IBM Telco Customer Churn dataset."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"
NUMERIC_CURRENCY_COLUMN = "TotalCharges"


@dataclass
class PreprocessingResult:
    cleaned: pd.DataFrame
    summary_statistics: pd.DataFrame
    missing_before: pd.DataFrame
    missing_after: pd.DataFrame
    source_data_types: pd.DataFrame
    processed_data_types: pd.DataFrame
    imputation_summary: pd.DataFrame
    tenure_binning_summary: pd.DataFrame
    normalized_numeric: pd.DataFrame
    encoded_features: pd.DataFrame
    numeric_columns: list[str]
    categorical_columns: list[str]
    source_row_count: int
    source_column_count: int
    dropped_target_rows: int


def _missing_profile(data: pd.DataFrame) -> pd.DataFrame:
    counts = data.isna().sum()
    return pd.DataFrame({
        "column": counts.index.astype(str),
        "missing_count": counts.to_numpy(dtype=int),
        "missing_percent": (counts.to_numpy(dtype=float) / max(len(data), 1) * 100).round(3),
    })


def _data_type_profile(data: pd.DataFrame) -> pd.DataFrame:
    return data.dtypes.astype(str).rename_axis("column").reset_index(name="data_type")


def preprocess_dataset(raw: pd.DataFrame) -> PreprocessingResult:
    """Clean source data, report imputation, and produce normalized/encoded predictors.

    Blank/whitespace-only strings are normalized to NA before missing-value counts.
    The 11 zero-tenure TotalCharges blanks in the IBM sample are interpreted as
    zero accumulated charges; any remaining numeric gaps use median imputation.
    """
    if raw.empty:
        raise ValueError("Cannot preprocess an empty dataset.")
    if TARGET_COLUMN not in raw.columns:
        raise ValueError(f"Required target column {TARGET_COLUMN!r} is absent.")
    if NUMERIC_CURRENCY_COLUMN not in raw.columns:
        raise ValueError(f"Required numeric field {NUMERIC_CURRENCY_COLUMN!r} is absent.")

    source_row_count, source_column_count = raw.shape
    source_data_types = _data_type_profile(raw)
    data = raw.copy()

    # Normalize leading/trailing whitespace and blank text consistently.
    text_columns = data.select_dtypes(include=["object", "string"]).columns.tolist()
    for column in text_columns:
        data[column] = data[column].astype("string").str.strip()
        data[column] = data[column].replace("", pd.NA)

    # Parse TotalCharges after whitespace normalization so blanks become real NA.
    data[NUMERIC_CURRENCY_COLUMN] = pd.to_numeric(data[NUMERIC_CURRENCY_COLUMN], errors="coerce").astype("float64")

    # Counts are deliberately captured after parsing, but before any imputation.
    missing_before = _missing_profile(data)
    summary_statistics = (
        data.describe(include="all")
        .transpose()
        .rename_axis("column")
        .reset_index()
    )

    # The target is not imputed: records with an absent target cannot be evaluated.
    target_missing = int(data[TARGET_COLUMN].isna().sum())
    if target_missing:
        data = data.loc[data[TARGET_COLUMN].notna()].copy()

    numeric_columns = [
        column for column in data.select_dtypes(include=["number"]).columns
        if column != TARGET_COLUMN
    ]
    categorical_columns = [
        column for column in data.select_dtypes(include=["object", "string", "category"]).columns
        if column not in {ID_COLUMN, TARGET_COLUMN}
    ]

    imputation_rows: list[dict] = []

    # Domain-aware rule for new accounts: zero tenure means no accumulated charges.
    total_missing = data[NUMERIC_CURRENCY_COLUMN].isna()
    zero_tenure_missing = total_missing & data["tenure"].eq(0)
    zero_filled = int(zero_tenure_missing.sum())
    if zero_filled:
        data.loc[zero_tenure_missing, NUMERIC_CURRENCY_COLUMN] = 0.0
        imputation_rows.append({
            "column": NUMERIC_CURRENCY_COLUMN,
            "missing_before": int(total_missing.sum()),
            "filled_count": zero_filled,
            "method": "Domain rule: 0.0 when tenure is 0 months",
        })

    # Median-impute remaining numeric columns, excluding TotalCharges already fixed.
    for column in numeric_columns:
        missing_count = int(data[column].isna().sum())
        if missing_count == 0:
            continue
        if column == NUMERIC_CURRENCY_COLUMN:
            median_value = data[column].median()
            if pd.isna(median_value):
                raise ValueError("TotalCharges is entirely missing; median imputation is impossible.")
            data[column] = data[column].fillna(median_value)
            method = f"Median ({median_value:.6g}) for remaining records"
        else:
            median_value = data[column].median()
            if pd.isna(median_value):
                raise ValueError(f"Numeric column {column!r} is entirely missing.")
            data[column] = data[column].fillna(median_value)
            method = f"Median ({median_value:.6g})"
        existing = next((row for row in imputation_rows if row["column"] == column), None)
        if existing:
            existing["filled_count"] += missing_count
            existing["method"] += "; " + method
        else:
            imputation_rows.append({
                "column": column,
                "missing_before": missing_count,
                "filled_count": missing_count,
                "method": method,
            })

    # Most-frequent imputation for missing categorical predictor values.
    for column in categorical_columns:
        missing_count = int(data[column].isna().sum())
        if missing_count == 0:
            continue
        modes = data[column].mode(dropna=True)
        if modes.empty:
            raise ValueError(f"Categorical column {column!r} is entirely missing.")
        data[column] = data[column].fillna(modes.iloc[0])
        imputation_rows.append({
            "column": column,
            "missing_before": missing_count,
            "filled_count": missing_count,
            "method": f"Most frequent ({modes.iloc[0]})",
        })

    # Engineer a tenure band for binning and segmented churn analysis.
    data["tenure_group"] = pd.cut(
        data["tenure"].astype(float),
        bins=[-0.001, 12, 24, 48, 72],
        labels=["0-12 months", "13-24 months", "25-48 months", "49-72 months"],
        include_lowest=True,
        right=True,
    ).astype("string")

    missing_after = _missing_profile(data)
    processed_data_types = _data_type_profile(data)
    imputation_summary = pd.DataFrame(
        imputation_rows,
        columns=["column", "missing_before", "filled_count", "method"],
    )

    tenure_binning_summary = (
        data.groupby("tenure_group", observed=False)
        .agg(
            customer_count=(ID_COLUMN, "count") if ID_COLUMN in data.columns else ("tenure", "size"),
            average_tenure_months=("tenure", "mean"),
            churned_customers=(TARGET_COLUMN, lambda values: values.eq("Yes").sum()),
        )
        .reset_index()
    )
    tenure_binning_summary["churn_rate_percent"] = (
        tenure_binning_summary["churned_customers"] /
        tenure_binning_summary["customer_count"].replace(0, np.nan) * 100
    ).round(2)

    normalized_numeric = data[numeric_columns].astype("float64").copy()
    if numeric_columns:
        scaler = MinMaxScaler()
        normalized_numeric.loc[:, numeric_columns] = scaler.fit_transform(normalized_numeric[numeric_columns])

    encode_columns = categorical_columns + ["tenure_group"]
    if encode_columns:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        matrix = encoder.fit_transform(data[encode_columns].astype("string"))
        names = encoder.get_feature_names_out(encode_columns)
        encoded_features = pd.DataFrame(matrix, columns=names, index=data.index)
    else:
        encoded_features = pd.DataFrame(index=data.index)

    return PreprocessingResult(
        cleaned=data,
        summary_statistics=summary_statistics,
        missing_before=missing_before,
        missing_after=missing_after,
        source_data_types=source_data_types,
        processed_data_types=processed_data_types,
        imputation_summary=imputation_summary,
        tenure_binning_summary=tenure_binning_summary,
        normalized_numeric=normalized_numeric,
        encoded_features=encoded_features,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        source_row_count=source_row_count,
        source_column_count=source_column_count,
        dropped_target_rows=target_missing,
    )


def save_preprocessing_outputs(result: PreprocessingResult, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "cleaned_data.csv": result.cleaned,
        "normalized_numeric.csv": result.normalized_numeric,
        "encoded_features.csv": result.encoded_features,
        "summary_statistics.csv": result.summary_statistics,
        "missing_values_before.csv": result.missing_before,
        "missing_values_after.csv": result.missing_after,
        "source_data_types.csv": result.source_data_types,
        "processed_data_types.csv": result.processed_data_types,
        "imputation_summary.csv": result.imputation_summary,
        "tenure_binning_summary.csv": result.tenure_binning_summary,
    }
    for filename, frame in outputs.items():
        frame.to_csv(output_dir / filename, index=False)
