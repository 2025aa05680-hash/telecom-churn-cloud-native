from dashboard import gcp_api


class FakeResponse:
    status_code = 200
    ok = True

    def json(self):
        return {"name": "fake-resource"}


class FakeSession:
    def __init__(self):
        self.calls = []

    def request(self, method, url, json=None, timeout=25):
        self.calls.append((method, url, json, timeout))
        return FakeResponse()


def test_fetch_snapshot_calls_four_read_only_google_apis(monkeypatch):
    session = FakeSession()
    monkeypatch.setattr(gcp_api, "_authorized_session", lambda: session)

    snapshot = gcp_api.fetch_gcp_snapshot(
        project_id="demo-project",
        region="asia-south1",
        pipeline_service="telco-churn-pipeline",
        scheduler_job="telco-churn-pipeline-every-2-min",
        bucket_name="demo-bucket",
    )

    resources = snapshot["retrieved_resources"]
    assert len(resources) == 4
    assert all(resource["status_code"] == 200 for resource in resources)
    assert [call[0] for call in session.calls] == ["GET", "GET", "POST", "GET"]
    assert "run.googleapis.com/v2" in session.calls[0][1]
    assert "cloudscheduler.googleapis.com/v1" in session.calls[1][1]
    assert "logging.googleapis.com/v2/entries:list" in session.calls[2][1]
    assert "storage.googleapis.com/storage/v1/b/demo-bucket" in session.calls[3][1]


def test_fetch_cloud_logging_uses_cloud_logging_entries_list(monkeypatch):
    session = FakeSession()
    monkeypatch.setattr(gcp_api, "_authorized_session", lambda: session)
    result = gcp_api.fetch_cloud_logging_entries(project_id="demo-project", page_size=25)
    assert result["status_code"] == 200
    method, url, body, _ = session.calls[0]
    assert method == "POST"
    assert url.endswith("/v2/entries:list")
    assert body["pageSize"] == 25
    assert 'resource.labels.service_name="telco-churn-pipeline"' in body["filter"]
