from io import BytesIO
import json

from pipeline_service import app


def _invoke(path="/health", method="GET"):
    captured = {}

    def start_response(status, headers):
        captured["status"] = status
        captured["headers"] = dict(headers)

    environ = {
        "REQUEST_METHOD": method,
        "PATH_INFO": path,
        "wsgi.input": BytesIO(b""),
        "CONTENT_LENGTH": "0",
    }
    body = b"".join(app(environ, start_response))
    return captured, json.loads(body.decode("utf-8"))


def test_health_endpoint():
    response, body = _invoke()
    assert response["status"] == "200 OK"
    assert body["status"] == "healthy"


def test_unknown_route_returns_404():
    response, body = _invoke(path="/missing")
    assert response["status"] == "404 Not Found"
    assert body["error"] == "Route not found"
