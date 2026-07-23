import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("fastapi.testclient")

import api  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture
def client():
    api.API_KEY = ""
    api.RATE_LIMIT_PER_MINUTE = 1000
    api._request_log.clear()
    return TestClient(api.app, raise_server_exceptions=False)


def test_health_is_always_open(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["auth_required"] is False


def test_protected_route_rejects_missing_key(client):
    api.API_KEY = "secret123"
    r = client.post("/reindex")
    assert r.status_code == 401
    api.API_KEY = ""


def test_protected_route_rejects_wrong_key(client):
    api.API_KEY = "secret123"
    r = client.post("/reindex", headers={"X-API-Key": "wrong"})
    assert r.status_code == 401
    api.API_KEY = ""


def test_protected_route_accepts_correct_key(client):
    api.API_KEY = "secret123"
    r = client.post("/reindex", headers={"X-API-Key": "secret123"})
    # Passes auth and reaches the handler - in this environment without the heavy
    # ML deps installed it'll 500 inside run_indexing(), but the key point is it's
    # NOT a 401: auth let it through.
    assert r.status_code != 401
    api.API_KEY = ""


def test_rate_limit_blocks_after_threshold(client):
    api.RATE_LIMIT_PER_MINUTE = 3
    api._request_log.clear()
    codes = [client.post("/reindex").status_code for _ in range(5)]
    assert codes.count(429) == 2
    assert all(c == 429 for c in codes[3:])


def test_health_exempt_from_rate_limit(client):
    api.RATE_LIMIT_PER_MINUTE = 1
    api._request_log.clear()
    client.post("/reindex")
    client.post("/reindex")  # second call should be rate-limited
    r = client.get("/health")
    assert r.status_code == 200
