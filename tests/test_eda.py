from pipeline.eda import categorical_association_matrix, numeric_correlation_matrix
from tests.test_preprocessing import sample_data
from pipeline.preprocessing import preprocess_dataset


def test_numeric_correlation_includes_numeric_churn_flag():
    cleaned = preprocess_dataset(sample_data()).cleaned
    matrix = numeric_correlation_matrix(cleaned)
    assert "ChurnFlag" in matrix.columns
    assert matrix.shape[0] >= 5


def test_categorical_association_includes_churn_and_tenure_group():
    cleaned = preprocess_dataset(sample_data()).cleaned
    matrix = categorical_association_matrix(cleaned)
    assert "Churn" in matrix.columns
    assert "tenure_group" in matrix.columns
    assert matrix.loc["Churn", "Churn"] == 1.0
