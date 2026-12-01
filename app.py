"""Streamlit dashboard for churn analytics, data quality and GCP monitoring."""
from __future__ import annotations

from pathlib import Path
import json
import os

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from dashboard.gcp_api import fetch_cloud_logging_entries, fetch_gcp_snapshot
from pipeline.ingestion import DATA_PATH, download_dataset, load_dataset
from pipeline.preprocessing import preprocess_dataset
from pipeline.runner import LOCAL_LOG, PROCESSED_DIR
from pipeline.storage import download_raw_dataset_from_gcs, restore_latest_artifacts_from_gcs
from pipeline.visualizations import (
    build_bivariate_categorical_figure,
    build_bivariate_numeric_figure,
    build_categorical_association_figure,
    build_feature_importance_figure,
    build_numeric_correlation_figure,
    build_univariate_categorical_figure,
    build_univariate_numeric_figure,
)

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

st.set_page_config(page_title="Telecom Churn | Cloud DataOps", page_icon="📡", layout="wide")


def _secret(name: str, default: str | None = None) -> str | None:
    try:
        value = st.secrets.get(name)
        if value:
            return str(value)
    except Exception:
        pass
    return os.getenv(name, default)


def _load_source() -> pd.DataFrame | None:
    if not DATA_PATH.exists():
        try:
            if not download_raw_dataset_from_gcs(DATA_PATH):
                download_dataset()
        except Exception:
            # The UI remains usable in offline/local mode; show the data prompt below.
            return None
    try:
        return load_dataset(DATA_PATH)
    except Exception:
        return None


def _load_processed() -> pd.DataFrame | None:
    path = PROCESSED_DIR / "cleaned_data.csv"
    if not path.exists():
        try:
            restore_latest_artifacts_from_gcs(PROJECT_ROOT)
        except Exception:
            pass
    if path.exists():
        return pd.read_csv(path)
    raw_frame = _load_source()
    return preprocess_dataset(raw_frame).cleaned if raw_frame is not None else None


def _load_csv(filename: str) -> pd.DataFrame | None:
    path = PROCESSED_DIR / filename
    return pd.read_csv(path) if path.exists() else None


def _load_json(filename: str) -> dict | None:
    path = PROCESSED_DIR / filename
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _missing_total(profile: pd.DataFrame | None) -> int:
    if profile is None or profile.empty or "missing_count" not in profile:
        return 0
    return int(profile["missing_count"].sum())


st.title("📡 Telecom Customer Churn Analytics")
st.caption("Cloud-native data pipeline · automated DataOps · exploratory analysis · Google Cloud API monitoring")

with st.sidebar:
    st.header("Project navigation")
    st.write("**Business objective**")
    st.write("Analyze customer churn patterns and surface customer attributes and service relationships associated with recorded churn.")
    st.divider()
    st.write("**Automation target**")
    st.metric("Required cadence", "Every 2 minutes")
    st.caption("Cloud Scheduler activation is a separate deployment step. A local Streamlit session does not prove that the cloud schedule is active.")
    st.write("**Cloud region**")
    st.code(_secret("GCP_REGION", "asia-south1"))

pages = [
    "Business overview",
    "Data quality & preprocessing",
    "Exploratory analysis",
    "Pipeline monitoring",
    "Google Cloud API details",
]
page = st.radio("View", pages, horizontal=True)
raw = _load_source()
cleaned = _load_processed()

if raw is None:
    st.warning("The raw IBM dataset is not available in data/raw yet.")
    if st.button("Download and validate IBM dataset", type="primary"):
        try:
            with st.spinner("Downloading the public source dataset..."):
                download_dataset()
            st.success("Dataset downloaded and validated.")
            st.rerun()
        except Exception as exc:
            st.error(f"Dataset download failed: {type(exc).__name__}: {exc}")

if page == "Business overview":
    st.subheader("Business understanding")
    st.markdown(
        "**Problem:** A telecommunications provider wants to understand which customer attributes and "
        "service relationships are associated with churn. The analysis supports evidence-based retention "
        "prioritization; it does not claim to identify certain future churn."
    )
    st.markdown(
        "**Dataset:** IBM Telco Customer Churn sample. The `Churn` label records whether a customer "
        "left within the last month."
    )
    if raw is not None:
        churned = int(raw["Churn"].eq("Yes").sum())
        retained = int(raw["Churn"].eq("No").sum())
        churn_rate = churned / len(raw) * 100 if len(raw) else 0.0
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Customer records", f"{len(raw):,}")
        c2.metric("Original source fields", f"{len(raw.columns):,}")
        c3.metric("Churned customers", f"{churned:,}")
        c4.metric("Recorded churn rate", f"{churn_rate:.2f}%")
        st.caption(f"Retained customers: {retained:,}. Engineered fields are reported separately from the original {len(raw.columns)} source columns.")
        st.write("**Original source dataset preview**")
        st.dataframe(raw.head(10), use_container_width=True)
        if cleaned is not None and "tenure_group" in cleaned.columns:
            st.write("**Derived analysis field**")
            st.metric("Engineered fields", "1", help="tenure_group: a four-band grouping derived from tenure")
    else:
        st.info("Download the source dataset to display verified customer counts and churn statistics.")

elif page == "Data quality & preprocessing":
    st.subheader("Data quality and preprocessing evidence")
    if raw is None:
        st.warning("Download the IBM source dataset first.")
    else:
        result = preprocess_dataset(raw)
        missing_before = result.missing_before
        missing_after = result.missing_after
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Original records", f"{result.source_row_count:,}")
        c2.metric("Original source fields", f"{result.source_column_count:,}")
        c3.metric("Missing values before", f"{_missing_total(missing_before):,}")
        c4.metric("Missing values after", f"{_missing_total(missing_after):,}")

        st.write("**Original source data types**")
        st.dataframe(result.source_data_types, use_container_width=True)
        st.write("**Missing values before imputation**")
        st.dataframe(missing_before, use_container_width=True)
        st.write("**Imputation methods applied**")
        if result.imputation_summary.empty:
            st.info("No missing values required imputation in this source file.")
        else:
            st.dataframe(result.imputation_summary, use_container_width=True)
        st.write("**Missing values after preprocessing**")
        st.dataframe(missing_after, use_container_width=True)
        st.write("**Summary statistics (after type correction, before imputation)**")
        st.dataframe(result.summary_statistics, use_container_width=True)
        st.write("**Processed data types**")
        st.dataframe(result.processed_data_types, use_container_width=True)
        st.write("**Normalized numerical features (preview)**")
        st.dataframe(result.normalized_numeric.head(10), use_container_width=True)
        st.caption("Min-Max normalization scales each numeric predictor to the [0, 1] range.")
        st.write("**One-hot encoded categorical feature matrix (preview)**")
        st.dataframe(result.encoded_features.head(10), use_container_width=True)
        st.caption(f"Encoded predictor matrix: {result.encoded_features.shape[0]:,} rows × {result.encoded_features.shape[1]:,} columns. Customer ID and target are excluded from predictor encoding.")
        st.write("**Tenure binning summary**")
        st.dataframe(result.tenure_binning_summary, use_container_width=True)

elif page == "Exploratory analysis":
    st.subheader("Exploratory data analysis")
    if cleaned is None:
        st.warning("Download the source dataset and run the pipeline first.")
    else:
        numeric_cols = [
            c for c in cleaned.select_dtypes(include="number").columns
            if c != "SeniorCitizen" or cleaned[c].nunique() > 1
        ]
        categorical_cols = [
            c for c in cleaned.select_dtypes(exclude="number").columns
            if c not in ["customerID", "Churn"]
        ]

        st.markdown("### Univariate analysis")
        st.caption("Each chart shows one feature's distribution without splitting or colouring by the churn target.")
        left, right = st.columns(2)
        with left:
            default_numeric = numeric_cols.index("tenure") if "tenure" in numeric_cols else 0
            feature = st.selectbox("Numerical feature", numeric_cols, index=default_numeric, key="univariate_numeric")
            st.plotly_chart(
                build_univariate_numeric_figure(cleaned, feature),
                use_container_width=True,
            )
        with right:
            default_category = categorical_cols.index("Contract") if "Contract" in categorical_cols else 0
            category = st.selectbox("Categorical feature", categorical_cols, index=default_category, key="univariate_categorical")
            st.plotly_chart(
                build_univariate_categorical_figure(cleaned, category),
                use_container_width=True,
            )

        st.markdown("### Bivariate analysis")
        st.caption("These charts compare selected features with the recorded Churn outcome.")
        left, right = st.columns(2)
        with left:
            bivariate_numeric = st.selectbox(
                "Numerical feature versus churn", numeric_cols,
                index=numeric_cols.index(feature) if feature in numeric_cols else 0,
                key="bivariate_numeric",
            )
            st.plotly_chart(
                build_bivariate_numeric_figure(cleaned, bivariate_numeric),
                use_container_width=True,
            )
        with right:
            bivariate_category = st.selectbox(
                "Categorical feature versus churn", categorical_cols,
                index=categorical_cols.index(category) if category in categorical_cols else 0,
                key="bivariate_categorical",
            )
            st.plotly_chart(
                build_bivariate_categorical_figure(cleaned, bivariate_category),
                use_container_width=True,
            )

        st.plotly_chart(
            px.scatter(cleaned, x="tenure", y="MonthlyCharges", color="Churn",
                       hover_data=[c for c in ["Contract", "InternetService"] if c in cleaned.columns],
                       title="Tenure versus monthly charges by recorded churn"),
            use_container_width=True,
        )

        numeric_corr = _load_csv("numeric_correlations.csv")
        if numeric_corr is None:
            from pipeline.eda import numeric_correlation_matrix
            numeric_corr = numeric_correlation_matrix(cleaned)
        else:
            numeric_corr = numeric_corr.set_index(numeric_corr.columns[0])
        st.plotly_chart(
            build_numeric_correlation_figure(numeric_corr),
            use_container_width=True,
        )

        categorical_assoc = _load_csv("categorical_associations.csv")
        if categorical_assoc is None:
            from pipeline.eda import categorical_association_matrix
            categorical_assoc = categorical_association_matrix(cleaned)
        else:
            categorical_assoc = categorical_assoc.set_index(categorical_assoc.columns[0])
        st.plotly_chart(
            build_categorical_association_figure(categorical_assoc),
            use_container_width=True,
        )

        tenure_summary = cleaned.groupby(["tenure_group", "Churn"], observed=False).size().reset_index(name="customers")
        st.plotly_chart(
            px.bar(tenure_summary, x="tenure_group", y="customers", color="Churn", barmode="group",
                   title="Customer counts by tenure band and recorded churn"),
            use_container_width=True,
        )
        importance = _load_csv("feature_importance.csv")
        if importance is not None and not importance.empty:
            st.plotly_chart(
                build_feature_importance_figure(importance),
                use_container_width=True,
            )
        metrics = _load_json("model_metrics.json")
        if metrics:
            st.write("**Baseline model evaluation**")
            metrics_cols = st.columns(5)
            for column, metric in zip(metrics_cols, ["accuracy", "precision", "recall", "f1_score", "roc_auc"]):
                value = metrics.get(metric)
                column.metric(metric.replace("_", " ").title(), f"{value:.3f}" if isinstance(value, (int, float)) else "N/A")
        st.caption("Pearson correlation and Cramér's V describe association, not causation. Random Forest importance is also not a causal effect.")

elif page == "Pipeline monitoring":
    st.subheader("Pipeline execution monitoring")
    manifest = _load_json("run_manifest.json")
    rows = []
    if LOCAL_LOG.exists():
        for line in LOCAL_LOG.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if rows:
        log_df = pd.DataFrame(rows).sort_values("started_at_utc", ascending=False)
        total = len(log_df)
        successful = int(log_df["status"].eq("COMPLETED").sum())
        failed = int(log_df["status"].eq("FAILED").sum())
        a, b, c = st.columns(3)
        a.metric("Recorded pipeline runs", total)
        b.metric("Successful", successful)
        c.metric("Failed", failed)
        st.dataframe(log_df, use_container_width=True)
    else:
        st.info("No local pipeline activity log has been generated yet.")
    if manifest:
        st.write("**Latest pipeline run manifest**")
        st.json(manifest)
    st.info("Local executions are manually initiated. The recurring two-minute schedule becomes active only after the Cloud Scheduler job is created and verified in Google Cloud.")
    project_id = _secret("GCP_PROJECT_ID", _secret("GOOGLE_CLOUD_PROJECT"))
    if project_id:
        st.write("**Cloud Logging — recent pipeline activity**")
        if st.button("Refresh cloud pipeline logs"):
            try:
                with st.spinner("Retrieving entries from Cloud Logging..."):
                    st.session_state["cloud_pipeline_logs"] = fetch_cloud_logging_entries(project_id=project_id)
            except Exception as exc:
                st.warning(f"Cloud Logging is not available in this session: {type(exc).__name__}: {exc}")
        cloud_logs = st.session_state.get("cloud_pipeline_logs")
        if cloud_logs:
            st.caption(f"POST {cloud_logs['url']} · HTTP {cloud_logs.get('status_code', 'N/A')}")
            entries = cloud_logs.get("data", {}).get("entries", [])
            if entries:
                st.dataframe(pd.json_normalize(entries), use_container_width=True)
            elif cloud_logs.get("ok"):
                st.info("The Cloud Logging API returned no entries for this service yet. Trigger a pipeline run after deployment.")
            else:
                st.warning(cloud_logs.get("data", {}).get("error", "Cloud Logging returned an unsuccessful status."))
    st.write("**Latest generated reports**")
    html_reports = sorted((PROJECT_ROOT / "reports" / "eda").glob("*.html"))
    if html_reports:
        st.write([path.name for path in html_reports])
    else:
        st.caption("EDA HTML reports will appear after the pipeline is run with the updated implementation.")

elif page == "Google Cloud API details":
    st.subheader("Application details retrieved through Google Cloud built-in APIs")
    project_id = _secret("GCP_PROJECT_ID", _secret("GOOGLE_CLOUD_PROJECT"))
    region = _secret("GCP_REGION", "asia-south1")
    st.write(f"**Project:** `{project_id or 'Not configured'}`  ·  **Region:** `{region}`")
    st.caption("The following read-only requests retrieve live Cloud Run, Cloud Scheduler, Cloud Logging and Cloud Storage information.")
    if st.button("Retrieve latest Google Cloud details", type="primary"):
        if not project_id:
            st.error("Configure GCP_PROJECT_ID in .env locally or Streamlit/Cloud Run environment variables.")
        else:
            try:
                with st.spinner("Calling Google Cloud APIs..."):
                    st.session_state["gcp_snapshot"] = fetch_gcp_snapshot(project_id=project_id, region=region)
            except Exception as exc:
                st.error(f"Google Cloud authentication/API setup is not ready: {type(exc).__name__}: {exc}")
                st.info("For local development, run `gcloud auth application-default login`. On Cloud Run, attach a service account with read permissions for the four resources.")
    snapshot = st.session_state.get("gcp_snapshot")
    if snapshot:
        resources = snapshot["retrieved_resources"]
        status_cols = st.columns(4)
        for col, item in zip(status_cols, resources):
            status = item.get("status_code")
            col.metric(item["name"], f"HTTP {status}" if status is not None else "No response")
        for index, item in enumerate(resources, start=1):
            st.markdown(f"#### {index}. {item['name']}")
            st.caption(f"{item['method']} · {item['url']} · HTTP {item.get('status_code', 'N/A')}")
            st.json(item.get("data", item.get("error", {})))
        st.info("Capture each request, response body and HTTP status from Postman as separate API evidence for the assignment.")
    else:
        st.info("The project API panel is ready. After Cloud Run, Cloud Scheduler and the storage bucket are deployed, authenticate and retrieve the live resources here.")
