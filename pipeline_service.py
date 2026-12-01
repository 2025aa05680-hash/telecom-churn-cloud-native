"""Small WSGI HTTP service called by Cloud Scheduler to execute the pipeline.

Uses the standard WSGI interface, so the local service has no web-framework
runtime dependency. Cloud Run runs it through Gunicorn.
"""
from __future__ import annotations

import json
import logging
from typing import Callable, Iterable

from pipeline.runner import run_pipeline

logging.basicConfig(level=logging.INFO)


def _response(start_response: Callable, status: str, payload: dict) -> list[bytes]:
    body = json.dumps(payload, default=str).encode("utf-8")
    start_response(status, [
        ("Content-Type", "application/json; charset=utf-8"),
        ("Content-Length", str(len(body))),
        ("Cache-Control", "no-store"),
    ])
    return [body]


def app(environ: dict, start_response: Callable) -> Iterable[bytes]:
    method = environ.get("REQUEST_METHOD", "GET").upper()
    path = environ.get("PATH_INFO", "/")

    if method == "GET" and path in {"/", "/health"}:
        return _response(start_response, "200 OK", {
            "application": "telco-churn-pipeline",
            "status": "healthy",
        })

    if method == "POST" and path == "/run":
        try:
            manifest = run_pipeline()
            return _response(start_response, "200 OK", {
                "message": "Pipeline execution completed",
                "run_id": manifest["run_id"],
                "status": manifest["status"],
                "rows_processed": manifest["rows_processed"],
                "duration_seconds": manifest["duration_seconds"],
            })
        except Exception as exc:
            logging.exception("Scheduled pipeline request failed")
            return _response(start_response, "500 Internal Server Error", {
                "message": "Pipeline execution failed",
                "error": type(exc).__name__,
            })

    if method not in {"GET", "POST"}:
        return _response(start_response, "405 Method Not Allowed", {"error": "Method not allowed"})
    return _response(start_response, "404 Not Found", {"error": "Route not found"})


if __name__ == "__main__":
    from wsgiref.simple_server import make_server
    port = 8080
    logging.info("Starting local pipeline service on port %s", port)
    with make_server("0.0.0.0", port, app) as server:
        server.serve_forever()
