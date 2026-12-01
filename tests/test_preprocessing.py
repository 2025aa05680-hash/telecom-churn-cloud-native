import pandas as pd

from pipeline.preprocessing import preprocess_dataset


def sample_data():
    return pd.DataFrame({
        "customerID": ["A", "B", "C", "D"],
        "gender": ["Female", "Male", "Female", "Male"],
        "SeniorCitizen": [0, 1, 0, 0],
        "Partner": ["Yes", "No", "Yes", "No"],
        "Dependents": ["No", "No", "Yes", "No"],
        "tenure": [1, 13, 36, 60],
        "PhoneService": ["Yes"] * 4,
        "MultipleLines": ["No", "Yes", "No", "Yes"],
        "InternetService": ["DSL", "Fiber optic", "DSL", "No"],
        "OnlineSecurity": ["No", "Yes", "Yes", "No internet service"],
        "OnlineBackup": ["No", "Yes", "No", "No internet service"],
        "DeviceProtection": ["No", "No", "Yes", "No internet service"],
        "TechSupport": ["No", "Yes", "No", "No internet service"],
        "StreamingTV": ["No", "Yes", "No", "No internet service"],
        "StreamingMovies": ["No", "Yes", "No", "No internet service"],
        "Contract": ["Month-to-month", "One year", "Two year", "Two year"],
        "PaperlessBilling": ["Yes", "No", "Yes", "No"],
        "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        "MonthlyCharges": [29.85, 56.95, 80.0, 20.0],
        "TotalCharges": ["29.85", "   ", "2880", "1200"],
        "Churn": ["Yes", "No", "No", "No"],
    })


def test_preprocess_detects_whitespace_missing_before_imputation():
    result = preprocess_dataset(sample_data())
    row = result.missing_before.set_index("column").loc["TotalCharges"]
    assert int(row["missing_count"]) == 1
    assert int(result.missing_after["missing_count"].sum()) == 0
    assert int(result.imputation_summary["filled_count"].sum()) == 1
    assert result.source_column_count == 21
    assert result.source_row_count == 4


def test_total_charges_zero_tenure_domain_rule():
    raw = sample_data()
    raw.loc[0, "tenure"] = 0
    raw.loc[0, "TotalCharges"] = " "
    result = preprocess_dataset(raw)
    assert result.cleaned.loc[0, "TotalCharges"] == 0.0
    row = result.imputation_summary.set_index("column").loc["TotalCharges"]
    assert "tenure is 0 months" in row["method"]


def test_normalization_encoding_and_binning():
    result = preprocess_dataset(sample_data())
    assert result.normalized_numeric.min().min() >= 0
    assert result.normalized_numeric.max().max() <= 1
    assert result.encoded_features.shape[0] == len(sample_data())
    assert "tenure_group" in result.cleaned.columns
    assert result.cleaned["tenure_group"].notna().all()
    assert set(result.tenure_binning_summary.columns) >= {
        "tenure_group", "customer_count", "churned_customers", "churn_rate_percent"
    }


def test_source_types_are_separated_from_processed_types():
    result = preprocess_dataset(sample_data())
    source_types = result.source_data_types.set_index("column")["data_type"]
    processed_types = result.processed_data_types.set_index("column")["data_type"]
    assert source_types["TotalCharges"] in {"object", "string", "str"}
    assert "float" in str(processed_types["TotalCharges"]).lower()
