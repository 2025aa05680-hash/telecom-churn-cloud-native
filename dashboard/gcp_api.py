"""Authenticated, read-only calls to Google Cloud APIs for the dashboard."""
from __future__ import annotations

import os
from typing import Any
from urllib.parse import quote

import requests

CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"


def _authorized_session():
    try:
        import google.auth
        from google.auth.transport.requests import AuthorizedSession
    except ImportError as exc:  # pragma: no cover - guarded by requirements
        raise RuntimeError("Install google-auth to call Google Cloud APIs.") from exc
    credentials, _ = google.auth.default(scopes=[CLOUD_PLATFORM_SCOPE])
    return AuthorizedSession(credentials)


def _request(session, name: str, method: str, url: str, *, json_body: dict | None = None) -> dict[str, Any]:
    try:
        response = session.request(method, url, json=json_body, timeout=25)
        try:
            payload = response.json()
        except ValueError:
            payload = {"text": response.text[:5000]}
        return {
            "name": name,
            "method": method,
            "url": url,
            "status_code": response.status_code,
            "ok": response.ok,
            "data": payload,
        }
    except requests.RequestException as exc:
        return {
            "name": name, "method": method, "url": url,
            "status_code": None, "ok": False,
            "error": f"{type(exc).__name__}: {exc}", "data": {},
        }


def fetch_gcp_snapshot(
    project_id: str | None = None,
    region: str | None = None,
    pipeline_service: str | None = None,
    scheduler_job: str | None = None,
    bucket_name: str | None = None,
) -> dict[str, Any]:
    """Retrieve four live details: Cloud Run service, Scheduler job, logs, GCS bucket."""
    project_id = project_id or os.getenv("GCP_PROJECT_ID") or os.getenv("GOOGLE_CLOUD_PROJECT")
    region = region or os.getenv("GCP_REGION", "asia-south1")
    pipeline_service = pipeline_service or os.getenv("PIPELINE_SERVICE_NAME", "telco-churn-pipeline")
    scheduler_job = scheduler_job or os.getenv("SCHEDULER_JOB_NAME", "telco-churn-pipeline-every-2-min")
    bucket_name = bucket_name or os.getenv("GCS_BUCKET", "telco-churn-data-telecom-churn-cloud-native")
    if not project_id:
        raise ValueError("Set GCP_PROJECT_ID or GOOGLE_CLOUD_PROJECT before retrieving GCP details.")

    session = _authorized_session()
    encoded_project = quote(project_id, safe="")
    encoded_region = quote(region, safe="")
    encoded_service = quote(pipeline_service, safe="")
    encoded_job = quote(scheduler_job, safe="")
    encoded_bucket = quote(bucket_name, safe="")

    resources = [
        _request(
            session, "Cloud Run pipeline service", "GET",
            f"https://run.googleapis.com/v2/projects/{encoded_project}/locations/{encoded_region}/services/{encoded_service}",
        ),
        _request(
            session, "Cloud Scheduler job", "GET",
            f"https://cloudscheduler.googleapis.com/v1/projects/{encoded_project}/locations/{encoded_region}/jobs/{encoded_job}",
        ),
        _request(
            session, "Cloud Logging recent pipeline entries", "POST",
            "https://logging.googleapis.com/v2/entries:list",
            json_body={
                "resourceNames": [f"projects/{project_id}"],
                "filter": (
                    'resource.type="cloud_run_revision" '
                    f'AND resource.labels.service_name="{pipeline_service}"'
                ),
                "orderBy": "timestamp desc",
                "pageSize": 30,
            },
        ),
        _request(
            session, "Cloud Storage bucket metadata", "GET",
            f"https://storage.googleapis.com/storage/v1/b/{encoded_bucket}?projection=full",
        ),
    ]
    return {"project_id": project_id, "region": region, "retrieved_resources": resources}


def fetch_cloud_logging_entries(
    project_id: str | None = None,
    pipeline_service: str | None = None,
    page_size: int = 50,
) -> dict[str, Any]:
    """Read recent pipeline service logs directly from the Cloud Logging API."""
    project_id = project_id or os.getenv("GCP_PROJECT_ID") or os.getenv("GOOGLE_CLOUD_PROJECT")
    pipeline_service = pipeline_service or os.getenv("PIPELINE_SERVICE_NAME", "telco-churn-pipeline")
    if not project_id:
        raise ValueError("Set GCP_PROJECT_ID or GOOGLE_CLOUD_PROJECT before reading Cloud Logging.")
    session = _authorized_session()
    return _request(
        session,
        "Cloud Logging recent pipeline entries",
        "POST",
        "https://logging.googleapis.com/v2/entries:list",
        json_body={
            "resourceNames": [f"projects/{project_id}"],
            "filter": (
                'resource.type="cloud_run_revision" '
                f'AND resource.labels.service_name="{pipeline_service}"'
            ),
            "orderBy": "timestamp desc",
            "pageSize": max(1, min(int(page_size), 1000)),
        },
    )
