"""Train an auditable baseline Random Forest and calculate feature importance."""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def calculate_feature_importance(data: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    if "Churn" not in data.columns:
        raise ValueError("Churn target column is required for feature importance.")
    frame = data.copy()
    y = frame["Churn"].map({"No": 0, "Yes": 1})
    valid = y.notna()
    frame, y = frame.loc[valid].copy(), y.loc[valid].astype(int)
    X = frame.drop(columns=["Churn", "customerID", "tenure_group"], errors="ignore")
    numeric_cols = X.select_dtypes(include="number").columns.tolist()
    categorical_cols = X.select_dtypes(exclude="number").columns.tolist()

    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    transformer = ColumnTransformer([
        ("numeric", numeric_pipe, numeric_cols),
        ("categorical", categorical_pipe, categorical_cols),
    ])
    model = Pipeline([
        ("preprocessor", transformer),
        ("classifier", RandomForestClassifier(
            n_estimators=250, random_state=42, class_weight="balanced",
            min_samples_leaf=2, n_jobs=-1,
        )),
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    try:
        auc = float(roc_auc_score(y_test, probabilities))
    except ValueError:
        auc = None

    names = model.named_steps["preprocessor"].get_feature_names_out()
    values = model.named_steps["classifier"].feature_importances_
    importance = pd.DataFrame({"feature": names, "importance": values})
    importance["feature"] = importance["feature"].str.replace(r"^(numeric|categorical)__", "", regex=True)
    importance = importance.sort_values("importance", ascending=False).reset_index(drop=True)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predicted)),
        "precision": float(precision_score(y_test, predicted, zero_division=0)),
        "recall": float(recall_score(y_test, predicted, zero_division=0)),
        "f1_score": float(f1_score(y_test, predicted, zero_division=0)),
        "roc_auc": auc,
        "test_records": int(len(y_test)),
        "train_records": int(len(y_train)),
        "random_state": 42,
        "model": "RandomForestClassifier",
        "note": "Exploratory baseline; feature importance is associative, not causal.",
    }
    return importance, metrics
