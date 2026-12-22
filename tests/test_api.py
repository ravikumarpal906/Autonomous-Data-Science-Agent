"""API tests for FastAPI endpoints in app/api.py."""

from fastapi.testclient import TestClient
from app.api import app

client = TestClient(app)


def test_health_endpoint():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_rejects_non_csv_upload():
    r = client.post(
        "/runs",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
        data={"goal": "predict"},
    )
    assert r.status_code == 400


def test_artifact_path_traversal_blocked():
    r = client.get("/runs/nonexistent/artifacts/..%2Fsecret.txt")
    assert r.status_code in (400, 404)


def test_unknown_run_returns_404():
    assert client.get("/runs/does_not_exist_123").status_code == 404
    assert client.get("/runs/does_not_exist_123/report").status_code == 404
