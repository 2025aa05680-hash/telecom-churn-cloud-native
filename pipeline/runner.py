"""Framework-independent pipeline runner used locally and by Cloud Run."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import json
import logging

from pipeline.ingestion import DATA_PATH, PROJECT_ROOT, download_dataset, file_sha256, load_dataset
from pipeline.preprocessing import preprocess_dataset, save_preprocessing_outputs
from pipeline.eda import run_eda
from pipeline.feature_importance import calculate_feature_importance
from pipeline.visualizations import generate_eda_html
from pipeline.storage import download_raw_dataset_from_gcs, upload_pipeline_artifacts, upload_final_manifest

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"
EDA_REPORT_DIR = REPORT_DIR / "eda"
LOCAL_LOG = REPORT_DIR / "pipeline_runs.jsonl"


def _configure_logging() -> logging.Logger:
    logger = logging.getLogger("telco_churn_pipeline")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        logger.propagate = False
    return logger


def _append_local_log(payload: dict) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with LOCAL_LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, default=str, allow_nan=False) + "\n")


def run_pipeline() -> dict:
    """Run ingestion, preprocessing, EDA, feature importance and artifact logging."""
    logger = _configure_logging()
    started_at = datetime.now(timezone.utc)
    run_id = str(uuid4())
    manifest = {
        "run_id": run_id,
        "application": "telecom-churn-cloud-native",
        "pipeline": "telco-churn-dataops",
        "started_at_utc": started_at.isoformat(),
        "status": "RUNNING",
        "dataset_path": "data/raw/Telco-Customer-Churn.csv",
    }
    logger.info(json.dumps({"event": "pipeline_started", "run_id": run_id, "status": "RUNNING"}))

    try:
        if not DATA_PATH.exists():
            restored = download_raw_dataset_from_gcs(DATA_PATH)
            if restored:
                logger.info("Restored source dataset from the configured Cloud Storage bucket.")
            else:
                logger.info("Dataset not found locally or in GCS; downloading the public IBM source dataset.")
                download_dataset()

        raw = load_dataset(DATA_PATH)
        source_rows, source_columns = raw.shape
        logger.info(json.dumps({
            "event": "ingestion_completed", "run_id": run_id,
            "rows": source_rows, "source_columns": source_columns,
            "sha256": file_sha256(DATA_PATH),
        }))

        result = preprocess_dataset(raw)
        save_preprocessing_outputs(result, PROCESSED_DIR)
        logger.info(json.dumps({
            "event": "preprocessing_completed", "run_id": run_id,
            "numeric_columns": len(result.numeric_columns),
            "categorical_columns": len(result.categorical_columns),
            "missing_before_total": int(result.missing_before["missing_count"].sum()),
            "missing_after_total": int(result.missing_after["missing_count"].sum()),
            "rows_dropped_for_missing_target": result.dropped_target_rows,
        }))

        numeric_corr, categorical_assoc = run_eda(result.cleaned)
        numeric_corr.to_csv(PROCESSED_DIR / "numeric_correlations.csv")
        categorical_assoc.to_csv(PROCESSED_DIR / "categorical_associations.csv")
        importance, metrics = calculate_feature_importance(result.cleaned)
        importance.to_csv(PROCESSED_DIR / "feature_importance.csv", index=False)
        (PROCESSED_DIR / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        charts = generate_eda_html(result.cleaned, numeric_corr, categorical_assoc, importance, EDA_REPORT_DIR)

        finished_at = datetime.now(timezone.utc)
        manifest.update({
            "finished_at_utc": finished_at.isoformat(),
            "duration_seconds": round((finished_at - started_at).total_seconds(), 3),
            "status": "COMPLETED",
            "rows_processed": int(len(result.cleaned)),
            "source_rows": int(source_rows),
            "source_columns": int(source_columns),
            "processed_columns": int(result.cleaned.shape[1]),
            "engineered_columns": ["tenure_group"],
            "numeric_feature_count": len(result.numeric_columns),
            "categorical_feature_count": len(result.categorical_columns),
            "missing_before_total": int(result.missing_before["missing_count"].sum()),
            "missing_after_total": int(result.missing_after["missing_count"].sum()),
            "imputation_count": int(result.imputation_summary["filled_count"].sum()) if not result.imputation_summary.empty else 0,
            "rows_dropped_for_missing_target": result.dropped_target_rows,
            "eda_summary": {
                "numeric_correlation_features": int(numeric_corr.shape[0]),
                "categorical_association_features": int(categorical_assoc.shape[0]),
                "top_feature": str(importance.iloc[0]["feature"]) if not importance.empty else None,
                "model_metrics": metrics,
                "html_charts": charts,
            },
        })
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        manifest_path = PROCESSED_DIR / "run_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
        # Append the current run before syncing so the uploaded JSONL contains it.
        _append_local_log(manifest)
        manifest["cloud_storage"] = upload_pipeline_artifacts(PROJECT_ROOT, run_id)
        # Persist upload status locally and replace the initial GCS manifest copy.
        manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
        upload_final_manifest(PROJECT_ROOT, run_id)
        logger.info(json.dumps({
            "event": "pipeline_completed", "run_id": run_id,
            "status": "COMPLETED", "duration_seconds": manifest["duration_seconds"],
            "gcs_upload": manifest["cloud_storage"],
        }))
        return manifest

    except Exception as exc:
        finished_at = datetime.now(timezone.utc)
        manifest.update({
            "finished_at_utc": finished_at.isoformat(),
            "duration_seconds": round((finished_at - started_at).total_seconds(), 3),
            "status": "FAILED",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        })
        _append_local_log(manifest)
        logger.exception("Pipeline failed; run_id=%s", run_id)
        raise


if __name__ == "__main__":
    result = run_pipeline()
    print(json.dumps(result, indent=2))
