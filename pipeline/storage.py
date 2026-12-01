"""Cloud Storage persistence and source-dataset cache helpers."""
from __future__ import annotations

import os
from pathlib import Path


def _client():
    try:
        from google.cloud import storage
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Install google-cloud-storage to use GCS persistence.") from exc
    project = os.getenv("GCP_PROJECT_ID") or os.getenv("GOOGLE_CLOUD_PROJECT")
    return storage.Client(project=project)


def download_raw_dataset_from_gcs(destination: str | Path) -> bool:
    """Download the cached source CSV from GCS; return False if no object exists."""
    bucket_name = os.getenv("GCS_BUCKET", "").strip()
    if not bucket_name:
        return False
    from google.api_core.exceptions import NotFound

    client = _client()
    blob = client.bucket(bucket_name).blob("source/Telco-Customer-Churn.csv")
    try:
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(str(destination))
        return True
    except NotFound:
        return False


def upload_pipeline_artifacts(project_root: Path, run_id: str) -> dict:
    """Upload source and generated artifacts when GCS_BUCKET is configured.

    Cloud Run uses its attached service account through Application Default
    Credentials. Local development skips upload when GCS_BUCKET is unset.
    """
    bucket_name = os.getenv("GCS_BUCKET", "").strip()
    upload_enabled = os.getenv("ENABLE_GCS_UPLOAD", "false").strip().lower() in {"1", "true", "yes"}
    if not upload_enabled:
        return {"enabled": False, "uploaded_objects": 0, "reason": "ENABLE_GCS_UPLOAD is false"}
    if not bucket_name:
        return {"enabled": False, "uploaded_objects": 0, "reason": "GCS_BUCKET is not configured"}

    client = _client()
    bucket = client.bucket(bucket_name)
    files: list[Path] = []
    raw_path = project_root / "data" / "raw" / "Telco-Customer-Churn.csv"
    if raw_path.exists():
        files.append(raw_path)
    processed_dir = project_root / "data" / "processed"
    reports_dir = project_root / "reports"
    files.extend(
        path for path in processed_dir.glob("*")
        if path.is_file() and path.name != "run_manifest.json"
    )
    files.extend(path for path in (reports_dir / "eda").glob("*.html") if path.is_file())
    log_file = reports_dir / "pipeline_runs.jsonl"
    if log_file.exists():
        files.append(log_file)

    uploaded = 0
    for local_path in files:
        relative = local_path.relative_to(project_root).as_posix()
        if relative.startswith("data/raw/"):
            run_blob_name = f"source/{local_path.name}"
        else:
            run_blob_name = f"runs/{run_id}/{relative}"
        bucket.blob(run_blob_name).upload_from_filename(str(local_path))
        if not relative.startswith("data/raw/"):
            bucket.blob(f"latest/{relative}").upload_from_filename(str(local_path))
        uploaded += 1 if relative.startswith("data/raw/") else 2

    # Upload the final manifest last so the cloud copy includes GCS sync status.
    manifest_path = processed_dir / "run_manifest.json"
    if manifest_path.exists():
        bucket.blob(f"runs/{run_id}/data/processed/run_manifest.json").upload_from_filename(str(manifest_path))
        bucket.blob("latest/data/processed/run_manifest.json").upload_from_filename(str(manifest_path))
        uploaded += 2
    return {"enabled": True, "uploaded_objects": uploaded, "bucket": bucket_name}


def upload_final_manifest(project_root: Path, run_id: str) -> None:
    """Overwrite latest and run-scoped manifests after the GCS sync status is known."""
    bucket_name = os.getenv("GCS_BUCKET", "").strip()
    upload_enabled = os.getenv("ENABLE_GCS_UPLOAD", "false").strip().lower() in {"1", "true", "yes"}
    if not upload_enabled or not bucket_name:
        return
    manifest_path = project_root / "data" / "processed" / "run_manifest.json"
    if not manifest_path.exists():
        return
    bucket = _client().bucket(bucket_name)
    bucket.blob(f"runs/{run_id}/data/processed/run_manifest.json").upload_from_filename(str(manifest_path))
    bucket.blob("latest/data/processed/run_manifest.json").upload_from_filename(str(manifest_path))


def restore_latest_artifacts_from_gcs(project_root: Path) -> int:
    """Restore cached latest/ outputs into the local container filesystem."""
    bucket_name = os.getenv("GCS_BUCKET", "").strip()
    if not bucket_name:
        return 0
    bucket = _client().bucket(bucket_name)
    restored = 0
    for blob in bucket.list_blobs(prefix="latest/"):
        relative = blob.name[len("latest/"):]
        if not relative or relative.endswith("/"):
            continue
        destination = project_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(str(destination))
        restored += 1
    return restored
