"""Build consistent Plotly figures and HTML reports for univariate and bivariate EDA."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px


def _axis_clean_matrix(matrix: pd.DataFrame) -> pd.DataFrame:
    """Return a copy without inherited CSV/index names used as axis titles."""
    clean = matrix.copy()
    clean.index.name = None
    clean.columns.name = None
    return clean


def build_univariate_numeric_figure(data: pd.DataFrame, feature: str):
    """Standalone numeric distribution; deliberately does not split by target."""
    if feature not in data.columns:
        raise KeyError(f"Unknown numerical feature: {feature}")
    fig = px.histogram(
        data,
        x=feature,
        title=f"Univariate distribution of {feature}",
        labels={feature: feature},
    )
    fig.update_layout(xaxis_title=feature, yaxis_title="Customer count", showlegend=False)
    return fig


def build_univariate_categorical_figure(data: pd.DataFrame, feature: str):
    """Standalone category frequency chart; deliberately does not split by target."""
    if feature not in data.columns:
        raise KeyError(f"Unknown categorical feature: {feature}")
    counts = (
        data[feature]
        .astype("string")
        .fillna("Missing")
        .value_counts(dropna=False)
        .rename_axis(feature)
        .reset_index(name="customers")
    )
    fig = px.bar(
        counts,
        x=feature,
        y="customers",
        title=f"Univariate distribution of {feature}",
        labels={feature: feature, "customers": "Customer count"},
    )
    fig.update_layout(xaxis_title=feature, yaxis_title="Customer count", showlegend=False)
    return fig


def build_bivariate_numeric_figure(data: pd.DataFrame, feature: str):
    """Numeric distribution compared across recorded churn classes."""
    if feature not in data.columns:
        raise KeyError(f"Unknown numerical feature: {feature}")
    if "Churn" not in data.columns:
        raise KeyError("Churn target column is required for bivariate analysis.")
    fig = px.histogram(
        data,
        x=feature,
        color="Churn",
        marginal="box",
        barmode="overlay",
        title=f"Distribution of {feature} by recorded churn",
        labels={feature: feature, "Churn": "Recorded churn"},
    )
    fig.update_layout(xaxis_title=feature, yaxis_title="Customer count")
    return fig


def build_bivariate_categorical_figure(data: pd.DataFrame, feature: str):
    """Category counts split by recorded churn class."""
    if feature not in data.columns:
        raise KeyError(f"Unknown categorical feature: {feature}")
    if "Churn" not in data.columns:
        raise KeyError("Churn target column is required for bivariate analysis.")
    chart_data = (
        data.groupby([feature, "Churn"], observed=False)
        .size()
        .reset_index(name="customers")
    )
    fig = px.bar(
        chart_data,
        x=feature,
        y="customers",
        color="Churn",
        barmode="group",
        title=f"Customer counts by {feature} and churn",
        labels={feature: feature, "customers": "Customer count", "Churn": "Recorded churn"},
    )
    fig.update_layout(xaxis_title=feature, yaxis_title="Customer count")
    return fig


def build_numeric_correlation_figure(matrix: pd.DataFrame):
    clean = _axis_clean_matrix(matrix)
    fig = px.imshow(
        clean,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Pearson correlation matrix (including churn flag)",
        labels={"x": "", "y": "", "color": "Pearson r"},
    )
    fig.update_xaxes(title_text="", tickangle=-30)
    fig.update_yaxes(title_text="")
    fig.update_layout(margin=dict(l=100, r=45, t=80, b=110))
    return fig


def build_categorical_association_figure(matrix: pd.DataFrame):
    clean = _axis_clean_matrix(matrix)
    fig = px.imshow(
        clean,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="Viridis",
        zmin=0,
        zmax=1,
        title="Categorical associations (bias-corrected Cramér's V)",
        labels={"x": "", "y": "", "color": "Cramér's V"},
    )
    fig.update_xaxes(title_text="", tickangle=-35)
    fig.update_yaxes(title_text="")
    fig.update_layout(margin=dict(l=155, r=45, t=80, b=145))
    return fig


def build_feature_importance_figure(importance: pd.DataFrame, top_n: int = 20):
    required = {"feature", "importance"}
    if not required.issubset(importance.columns):
        raise ValueError("Feature importance data must contain 'feature' and 'importance' columns.")
    top = importance.copy()
    top["feature"] = top["feature"].fillna("(unnamed feature)").astype(str).str.strip()
    top.loc[top["feature"].eq(""), "feature"] = "(unnamed feature)"
    top["importance"] = pd.to_numeric(top["importance"], errors="coerce")
    top = top.dropna(subset=["importance", "feature"])
    top = top.nlargest(top_n, "importance", keep="first").sort_values(
        "importance", ascending=True, kind="stable"
    )
    height = max(560, 34 * len(top) + 150)
    fig = px.bar(
        top,
        x="importance",
        y="feature",
        orientation="h",
        title=f"Top {len(top)} Random Forest feature importances",
        labels={"importance": "Importance", "feature": "Feature"},
        category_orders={"feature": top["feature"].tolist()},
    )
    fig.update_xaxes(title_text="Importance (mean decrease in impurity)")
    fig.update_yaxes(title_text="", automargin=True, tickfont=dict(size=11))
    fig.update_layout(
        height=height,
        margin=dict(l=270, r=45, t=85, b=75),
        showlegend=False,
    )
    return fig


def generate_eda_html(
    data: pd.DataFrame,
    numeric_corr: pd.DataFrame,
    categorical_assoc: pd.DataFrame,
    importance: pd.DataFrame,
    output_dir: str | Path,
) -> list[str]:
    """Write standalone HTML copies of all required univariate/bivariate EDA charts."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    def save(fig, filename: str) -> None:
        path = output_dir / filename
        fig.write_html(path, include_plotlyjs="cdn", full_html=True)
        generated.append(path.name)

    # True univariate charts: no target colouring or grouping.
    if "tenure" in data.columns:
        save(build_univariate_numeric_figure(data, "tenure"), "univariate_tenure_histogram.html")
    if "Contract" in data.columns:
        save(build_univariate_categorical_figure(data, "Contract"), "univariate_contract_distribution.html")

    # Bivariate charts: each explicitly compares a feature with recorded churn.
    if "tenure" in data.columns and "Churn" in data.columns:
        save(build_bivariate_numeric_figure(data, "tenure"), "bivariate_tenure_by_churn.html")
    if "Contract" in data.columns and "Churn" in data.columns:
        save(build_bivariate_categorical_figure(data, "Contract"), "bivariate_contract_by_churn.html")
    if {"tenure", "MonthlyCharges", "Churn"}.issubset(data.columns):
        scatter = px.scatter(
            data,
            x="tenure",
            y="MonthlyCharges",
            color="Churn",
            hover_data=[c for c in ["Contract", "InternetService"] if c in data.columns],
            title="Tenure versus monthly charges by recorded churn",
            labels={"Churn": "Recorded churn"},
        )
        save(scatter, "tenure_vs_monthly_charges.html")
    if {"tenure_group", "Churn"}.issubset(data.columns):
        tenure_churn = (
            data.groupby(["tenure_group", "Churn"], observed=False)
            .size()
            .reset_index(name="customers")
        )
        tenure_fig = px.bar(
            tenure_churn,
            x="tenure_group",
            y="customers",
            color="Churn",
            barmode="group",
            title="Customer counts by tenure band and recorded churn",
            labels={"tenure_group": "Tenure group", "customers": "Customer count", "Churn": "Recorded churn"},
        )
        save(tenure_fig, "churn_by_tenure_group.html")

    if not numeric_corr.empty:
        save(build_numeric_correlation_figure(numeric_corr), "numeric_correlation_heatmap.html")
    if not categorical_assoc.empty:
        save(build_categorical_association_figure(categorical_assoc), "categorical_association_heatmap.html")
    if not importance.empty:
        save(build_feature_importance_figure(importance), "random_forest_feature_importance.html")
    return generated
