from pathlib import Path

from pipeline.storage import upload_pipeline_artifacts


def test_storage_upload_is_disabled_for_local_development(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("GCS_BUCKET", "example-bucket")
    monkeypatch.setenv("ENABLE_GCS_UPLOAD", "false")
    result = upload_pipeline_artifacts(tmp_path, "test-run")
    assert result["enabled"] is False
    assert result["uploaded_objects"] == 0
    assert result["reason"] == "ENABLE_GCS_UPLOAD is false"
