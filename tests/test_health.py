"""
tests/test_health.py
────────────────────
Unit tests for the /health and /health/ready endpoints defined in
mcp_server/health.py.

These tests call the FastAPI router directly via the HTTPX async test client
so no real HTTP socket is opened and no MCP subprocess is required.

Test classes
────────────
  TestLivenessEndpoint   — GET /health always returns 200
  TestReadinessEndpoint  — GET /health/ready reflects the readiness_check callback
  TestResponseShape      — JSON body fields are present and well-formed
  TestRouterFactory      — make_health_router() produces isolated routers
"""

from __future__ import annotations

import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient  # synchronous test client (no asyncio needed)

from mcp_server.health import make_health_router


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_app(readiness_check=None, service_name="test-svc", version="9.9.9") -> FastAPI:
    """Return a minimal FastAPI app with the health router mounted."""
    app = FastAPI()
    router = make_health_router(
        service_name=service_name,
        version=version,
        readiness_check=readiness_check,
    )
    app.include_router(router)
    return app


# ─────────────────────────────────────────────────────────────────────────────
# TestLivenessEndpoint
# ─────────────────────────────────────────────────────────────────────────────

class TestLivenessEndpoint:
    """GET /health should always return 200 while the process is alive."""

    def test_status_200(self):
        client = TestClient(_make_app())
        response = client.get("/health")
        assert response.status_code == 200

    def test_status_200_when_readiness_false(self):
        # Liveness is independent of readiness — must always be 200
        client = TestClient(_make_app(readiness_check=lambda: False))
        response = client.get("/health")
        assert response.status_code == 200

    def test_json_status_ok(self):
        client = TestClient(_make_app())
        body = client.get("/health").json()
        assert body["status"] == "ok"

    def test_service_name_in_response(self):
        client = TestClient(_make_app(service_name="medguard-mcp"))
        body = client.get("/health").json()
        assert body["service"] == "medguard-mcp"

    def test_version_in_response(self):
        client = TestClient(_make_app(version="1.2.3"))
        body = client.get("/health").json()
        assert body["version"] == "1.2.3"

    def test_uptime_seconds_is_non_negative_number(self):
        client = TestClient(_make_app())
        body = client.get("/health").json()
        assert isinstance(body["uptime_seconds"], (int, float))
        assert body["uptime_seconds"] >= 0


# ─────────────────────────────────────────────────────────────────────────────
# TestReadinessEndpoint
# ─────────────────────────────────────────────────────────────────────────────

class TestReadinessEndpoint:
    """GET /health/ready should reflect the readiness_check callback."""

    def test_200_when_ready(self):
        client = TestClient(_make_app(readiness_check=lambda: True))
        assert client.get("/health/ready").status_code == 200

    def test_503_when_not_ready(self):
        client = TestClient(_make_app(readiness_check=lambda: False))
        assert client.get("/health/ready").status_code == 503

    def test_status_ready_in_body(self):
        client = TestClient(_make_app(readiness_check=lambda: True))
        body = client.get("/health/ready").json()
        assert body["status"] == "ready"

    def test_status_initialising_in_body(self):
        client = TestClient(_make_app(readiness_check=lambda: False))
        body = client.get("/health/ready").json()
        assert body["status"] == "initialising"

    def test_200_when_no_readiness_check_provided(self):
        # When readiness_check is None, endpoint should default to ready=True
        client = TestClient(_make_app(readiness_check=None))
        assert client.get("/health/ready").status_code == 200

    def test_readiness_check_called_on_request(self):
        """Verify the callback is actually invoked each request (not cached)."""
        call_count = {"n": 0}

        def checker():
            call_count["n"] += 1
            return True

        client = TestClient(_make_app(readiness_check=checker))
        client.get("/health/ready")
        client.get("/health/ready")
        assert call_count["n"] == 2  # called once per HTTP request

    def test_readiness_check_state_change(self):
        """Readiness probe must reflect live state, not a cached value."""
        state = {"ready": False}
        client = TestClient(_make_app(readiness_check=lambda: state["ready"]))

        assert client.get("/health/ready").status_code == 503
        state["ready"] = True
        assert client.get("/health/ready").status_code == 200


# ─────────────────────────────────────────────────────────────────────────────
# TestResponseShape
# ─────────────────────────────────────────────────────────────────────────────

class TestResponseShape:
    """Every response must carry a consistent set of JSON keys."""

    REQUIRED_LIVENESS_KEYS = {"status", "service", "version", "uptime_seconds"}
    REQUIRED_READINESS_KEYS = {"status", "service", "version", "uptime_seconds"}

    def test_liveness_required_keys(self):
        client = TestClient(_make_app())
        body = client.get("/health").json()
        missing = self.REQUIRED_LIVENESS_KEYS - body.keys()
        assert not missing, f"Missing keys in /health response: {missing}"

    def test_readiness_required_keys_when_ready(self):
        client = TestClient(_make_app(readiness_check=lambda: True))
        body = client.get("/health/ready").json()
        missing = self.REQUIRED_READINESS_KEYS - body.keys()
        assert not missing, f"Missing keys in /health/ready response: {missing}"

    def test_readiness_required_keys_when_not_ready(self):
        client = TestClient(_make_app(readiness_check=lambda: False))
        body = client.get("/health/ready").json()
        missing = self.REQUIRED_READINESS_KEYS - body.keys()
        assert not missing, f"Missing keys in /health/ready response: {missing}"

    def test_liveness_content_type_json(self):
        client = TestClient(_make_app())
        r = client.get("/health")
        assert "application/json" in r.headers["content-type"]

    def test_readiness_content_type_json(self):
        client = TestClient(_make_app(readiness_check=lambda: True))
        r = client.get("/health/ready")
        assert "application/json" in r.headers["content-type"]


# ─────────────────────────────────────────────────────────────────────────────
# TestRouterFactory
# ─────────────────────────────────────────────────────────────────────────────

class TestRouterFactory:
    """make_health_router() should return isolated, independently-configured routers."""

    def test_two_routers_have_independent_service_names(self):
        app_a = _make_app(service_name="svc-a")
        app_b = _make_app(service_name="svc-b")

        body_a = TestClient(app_a).get("/health").json()
        body_b = TestClient(app_b).get("/health").json()

        assert body_a["service"] == "svc-a"
        assert body_b["service"] == "svc-b"

    def test_two_routers_have_independent_readiness(self):
        app_ready = _make_app(readiness_check=lambda: True)
        app_not_ready = _make_app(readiness_check=lambda: False)

        assert TestClient(app_ready).get("/health/ready").status_code == 200
        assert TestClient(app_not_ready).get("/health/ready").status_code == 503
