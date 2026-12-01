"""Exploratory analysis metrics for numerical and categorical features."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency


def numeric_correlation_matrix(data: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlations, including a numeric encoding of the churn outcome."""
    numeric = data.select_dtypes(include="number").copy()
    if "Churn" in data.columns:
        numeric["ChurnFlag"] = data["Churn"].map({"No": 0, "Yes": 1}).astype("float64")
    return numeric.corr(method="pearson")


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Bias-corrected Cramér's V for association between categorical variables."""
    table = pd.crosstab(x, y)
    if table.empty or min(table.shape) < 2:
        return float("nan")
    chi2 = chi2_contingency(table, correction=False)[0]
    n = int(table.to_numpy().sum())
    if n <= 1:
        return float("nan")
    phi2 = chi2 / n
    r, k = table.shape
    phi2_corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    r_corr = r - ((r - 1) ** 2) / (n - 1)
    k_corr = k - ((k - 1) ** 2) / (n - 1)
    denominator = min(k_corr - 1, r_corr - 1)
    return float(np.sqrt(phi2_corr / denominator)) if denominator > 0 else float("nan")


def categorical_association_matrix(data: pd.DataFrame, max_columns: int = 30) -> pd.DataFrame:
    candidates = data.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    candidates = [column for column in candidates if column != "customerID"][:max_columns]
    matrix = pd.DataFrame(index=candidates, columns=candidates, dtype=float)
    for col_a in candidates:
        for col_b in candidates:
            matrix.loc[col_a, col_b] = 1.0 if col_a == col_b else cramers_v(data[col_a], data[col_b])
    return matrix


def run_eda(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return numeric_correlation_matrix(data), categorical_association_matrix(data)
