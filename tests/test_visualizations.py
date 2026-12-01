from pathlib import Path

import pandas as pd

from pipeline.eda import categorical_association_matrix, numeric_correlation_matrix
from pipeline.preprocessing import preprocess_dataset
from pipeline.visualizations import (
    build_bivariate_categorical_figure,
    build_bivariate_numeric_figure,
    build_categorical_association_figure,
    build_feature_importance_figure,
    build_numeric_correlation_figure,
    build_univariate_categorical_figure,
    build_univariate_numeric_figure,
    generate_eda_html,
)
from tests.test_preprocessing import sample_data


def _clean_sample():
    return preprocess_dataset(sample_data()).cleaned


def test_univariate_figures_do_not_split_by_churn():
    data = _clean_sample()
    numeric = build_univariate_numeric_figure(data, "tenure")
    categorical = build_univariate_categorical_figure(data, "Contract")

    assert len(numeric.data) == 1
    assert len(categorical.data) == 1
    assert numeric.layout.showlegend is False
    assert categorical.layout.showlegend is False
    assert "Univariate" in numeric.layout.title.text
    assert "Univariate" in categorical.layout.title.text


def test_bivariate_figures_explicitly_include_churn_groups():
    data = _clean_sample()
    numeric = build_bivariate_numeric_figure(data, "tenure")
    categorical = build_bivariate_categorical_figure(data, "Contract")

    assert len(numeric.data) >= 2
    assert {trace.name for trace in numeric.data} >= {"No", "Yes"}
    assert {trace.name for trace in categorical.data} >= {"No", "Yes"}


def test_heatmaps_have_no_inherited_dataframe_axis_titles():
    data = _clean_sample()
    numeric = build_numeric_correlation_figure(numeric_correlation_matrix(data))
    categorical = build_categorical_association_figure(categorical_association_matrix(data))

    assert numeric.layout.xaxis.title.text == ""
    assert numeric.layout.yaxis.title.text == ""
    assert categorical.layout.xaxis.title.text == ""
    assert categorical.layout.yaxis.title.text == ""


def test_feature_importance_chart_has_space_for_all_twenty_labels():
    importance = pd.DataFrame({
        "feature": [f"categorical__customer_attribute_{index:02d}" for index in range(20)],
        "importance": [index / 100 for index in range(20)],
    })
    figure = build_feature_importance_figure(importance)
    plotted_labels = list(figure.data[0].y)

    assert len(plotted_labels) == 20
    assert all(str(label).strip() for label in plotted_labels)
    assert figure.layout.height >= 800
    assert figure.layout.margin.l >= 240


def test_html_reports_include_univariate_and_bivariate_outputs(tmp_path: Path):
    data = _clean_sample()
    numeric_corr = numeric_correlation_matrix(data)
    categorical_assoc = categorical_association_matrix(data)
    importance = pd.DataFrame({
        "feature": ["tenure", "MonthlyCharges", "TotalCharges"],
        "importance": [0.5, 0.3, 0.2],
    })

    generated = generate_eda_html(data, numeric_corr, categorical_assoc, importance, tmp_path)

    expected = {
        "univariate_tenure_histogram.html",
        "univariate_contract_distribution.html",
        "bivariate_tenure_by_churn.html",
        "bivariate_contract_by_churn.html",
        "tenure_vs_monthly_charges.html",
        "churn_by_tenure_group.html",
        "numeric_correlation_heatmap.html",
        "categorical_association_heatmap.html",
        "random_forest_feature_importance.html",
    }
    assert set(generated) == expected
    assert all((tmp_path / name).is_file() for name in expected)
