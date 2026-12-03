from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_ok():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert {"app", "version", "environment", "timestamp"} <= body.keys()


def test_unknown_route_returns_consistent_error():
    r = client.get("/does-not-exist")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "http_error"


def test_wrong_method_returns_405():
    r = client.post("/health")
    assert r.status_code == 405
    assert "error" in r.json()
