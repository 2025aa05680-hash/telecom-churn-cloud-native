# Telecom Customer Churn — Cloud-Native DataOps Application

An assignment project that ingests a public telecom dataset, performs auditable preprocessing and EDA, automates the workflow every two minutes, records execution logs on Google Cloud, and retrieves application details through Google Cloud built-in APIs.

## Chosen cloud architecture

- **Dataset:** IBM Telco Customer Churn sample (7,043 records; 21 original source columns).
- **Language / processing:** Python, Pandas, NumPy.
- **Preprocessing / modelling:** Scikit-learn, Min-Max normalization, one-hot encoding, Random Forest feature-importance baseline.
- **EDA / visualizations:** Plotly; numerical Pearson correlation, categorical Cramér's V association, distinct standalone univariate charts, bivariate churn comparisons, and feature-importance visualization.
- **Pipeline execution:** Flask HTTP service on Google Cloud Run.
- **Automation:** Google Cloud Scheduler, HTTP POST every two minutes (`*/2 * * * *`).
- **Artifact storage:** Google Cloud Storage.
- **Monitoring:** Cloud Logging; Cloud Run logs are collected automatically from container stdout/stderr.
- **Dashboard:** Streamlit on Google Cloud Run.
- **Application APIs:** Cloud Run v2, Cloud Scheduler v1, Cloud Logging v2 and Cloud Storage JSON API.
- **API testing:** Postman collection in `api/postman_collection.json`.

## Dataset and data-quality treatment

The raw CSV is obtained from IBM's public repository:

`https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`

The source has 7,043 records and 21 original fields. The `TotalCharges` field is text in the raw file; blank/whitespace-only entries are converted to actual missing values before the pre-imputation profile is calculated. For the IBM sample, 11 blank `TotalCharges` records belong to customers with zero months of tenure. Those are set to `0.0` using the domain rule that new, unbilled accounts have accumulated no charges. Any remaining numeric gaps are imputed with the median; categorical gaps use the most frequent value. The pipeline records the missing values before and after, and records each imputation method in `imputation_summary.csv`.

The original source field count is kept separate from engineered columns. `tenure_group` is a derived categorical field used for binning and tenure-segment analysis; it is not counted as an original source column.

## Local setup

Python 3.11 or newer is recommended. macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Download and validate the original dataset:

```bash
python -m pipeline.ingestion
```

Run the complete local pipeline:

```bash
python -m pipeline.runner
```

Start the dashboard:

```bash
streamlit run app.py
```

Start the local HTTP pipeline service (in a second terminal, with the virtual environment active):

```bash
python pipeline_service.py
```

Local health check:

```bash
curl http://127.0.0.1:8080/health
```

Local pipeline trigger:

```bash
curl -X POST http://127.0.0.1:8080/run
```

The local pipeline is manually triggered for development. It does **not** claim that the recurring cloud schedule is active.

## Pipeline outputs

`python -m pipeline.runner` creates or refreshes:

- `data/processed/cleaned_data.csv`
- `data/processed/normalized_numeric.csv`
- `data/processed/encoded_features.csv`
- `data/processed/summary_statistics.csv`
- `data/processed/missing_values_before.csv`
- `data/processed/missing_values_after.csv`
- `data/processed/source_data_types.csv`
- `data/processed/processed_data_types.csv`
- `data/processed/imputation_summary.csv`
- `data/processed/tenure_binning_summary.csv`
- `data/processed/numeric_correlations.csv`
- `data/processed/categorical_associations.csv`
- `data/processed/feature_importance.csv`
- `data/processed/model_metrics.json`
- `data/processed/run_manifest.json`
- `reports/eda/*.html` — nine generated reports: standalone tenure histogram and contract distribution; bivariate tenure/contract comparisons; tenure-versus-monthly-charges scatter; tenure-band churn chart; numerical and categorical heatmaps; Random Forest feature importance
- `reports/pipeline_runs.jsonl` — append-only local activity log

For local development, keep `ENABLE_GCS_UPLOAD=false` so no cloud writes are attempted. On the Cloud Run pipeline service set `ENABLE_GCS_UPLOAD=true`; the service then caches the raw source under `source/` and uploads each run's outputs under `runs/<run_id>/` plus current files under `latest/`.

## GCP project configuration

This project was configured for:

- Project ID: `telecom-churn-cloud-native`
- Region: `asia-south1` (Mumbai)
- Bucket: `telco-churn-data-telecom-churn-cloud-native`

The project owner should verify these values before deploying. Do not commit credentials or service-account JSON keys.

Set local environment variables by copying `.env.example` to `.env` and verifying the values. Keep `ENABLE_GCS_UPLOAD=false` for local testing:

```dotenv
GCP_PROJECT_ID=telecom-churn-cloud-native
GCP_REGION=asia-south1
GCS_BUCKET=telco-churn-data-telecom-churn-cloud-native
ENABLE_GCS_UPLOAD=false
PIPELINE_SERVICE_NAME=telco-churn-pipeline
SCHEDULER_JOB_NAME=telco-churn-pipeline-every-2-min
DASHBOARD_SERVICE_NAME=telco-churn-dashboard
```

For local read-only calls to Google Cloud APIs, authenticate Application Default Credentials:

```bash
gcloud auth application-default login
```

The API panel in Streamlit uses ADC locally and the attached service account on Cloud Run. Do not paste access tokens or keys into source code.

## Cloud deployment plan

The GCP deployment is deliberately split into two Cloud Run services:

1. `telco-churn-pipeline`: private Flask HTTP service; Cloud Scheduler calls its `/run` endpoint with OIDC authentication.
2. `telco-churn-dashboard`: Streamlit web application; can be made accessible to the professor/team for demonstration.

Two container build files are provided:

- `Dockerfile.pipeline`
- `Dockerfile.dashboard`

Cloud Build configurations are provided:

- `cloudbuild-pipeline.yaml`
- `cloudbuild-dashboard.yaml`

Create a Docker Artifact Registry repository named `telco-churn` in `asia-south1`, then build and push both images with Cloud Build. Deploy both images to Cloud Run in `asia-south1`. Configure a dedicated runtime service account for the pipeline with object-write access to the project bucket. Keep the pipeline service private.

After the pipeline service is deployed:

1. Create a dedicated Cloud Scheduler invoker service account.
2. Grant it `roles/run.invoker` on `telco-churn-pipeline` only.
3. Create a Scheduler HTTP job in `asia-south1` with schedule `*/2 * * * *`, method `POST`, URI `<PIPELINE_SERVICE_URL>/run`, and an OIDC token using the invoker service account. Set the OIDC audience to the base Cloud Run service URL (without `/run`).
4. Confirm successive executions and logs in Cloud Logging. The job is not considered active until this verification passes.

The Scheduler job runs 720 times per day and approximately 21,600 times in a 30-day month. Keep the budget alerts enabled and pause/delete the job after evidence collection if continuous execution is no longer needed. Free-tier allowances do not guarantee a zero bill for every supporting service.

## GCP API details and Postman evidence

The Streamlit **Google Cloud API details** page performs four real read-only requests:

1. Cloud Run v2 service details.
2. Cloud Scheduler v1 job configuration (including the cron schedule).
3. Cloud Logging v2 recent Cloud Run pipeline log entries.
4. Cloud Storage JSON API bucket metadata.

Import `api/postman_collection.json` into Postman. Set `projectId`, `region`, `pipelineService`, `schedulerJob`, `bucketName`, and a short-lived `accessToken` variable. In Cloud Shell, obtain a short-lived token with:

```bash
gcloud auth print-access-token
```

Paste it into Postman locally; do not save it in the repository or screenshots. Run each request and capture the URL/method, response body and HTTP status. The collection includes tests that check HTTP 200 and verify the two-minute schedule and Mumbai bucket location.

## Assignment coverage map

| Assignment requirement | Implementation evidence |
|---|---|
| Business understanding | Churn use case and objective in README/dashboard |
| Public data ingestion | `pipeline/ingestion.py`; IBM source validation |
| Summary statistics | `summary_statistics.csv` and dashboard table |
| Missing values and numeric imputation | Before/after profiles and `imputation_summary.csv` |
| Data types | Original and processed data-type reports |
| Normalization | `normalized_numeric.csv` (Min-Max) |
| Correlation coefficients | Pearson matrix, including numeric churn flag |
| Categorical feature relationships | Bias-corrected Cramér's V matrix, including `Churn` |
| Binning | `tenure_group` and `tenure_binning_summary.csv` |
| Encoding | One-hot encoded predictor matrix |
| Feature importance | Random Forest feature-importance report |
| Univariate/bivariate charts | Separate standalone one-feature distributions, churn-comparison charts, Plotly dashboard and generated HTML reports |
| Automated pipeline | `pipeline/runner.py` invoked by Cloud Run HTTP service |
| Two-minute schedule | Cloud Scheduler `*/2 * * * *` |
| Logging | JSONL local log and Cloud Logging stdout/stderr records |
| Cloud dashboard | Streamlit application and Google Cloud Console dashboards |
| Four application details via APIs | `dashboard/gcp_api.py` and Postman collection |
| API tests/documentation | Postman tests, response screenshots and project report |

## Tests

Run the local test suite:

```bash
pytest -q
```

Tests cover blank/whitespace `TotalCharges`, domain-specific imputation for zero-tenure accounts, before/after missing counts, normalization, one-hot encoding, tenure binning, data-type provenance, association/correlation outputs and the HTTP health endpoint.
