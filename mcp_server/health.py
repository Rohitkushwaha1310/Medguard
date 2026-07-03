# mcp_server/health.py
# ─────────────────────────────────────────────────────────────────────────────
# Lightweight FastAPI health-check router mounted onto the MCP HTTP server.
#
# Endpoints
#   GET /health        — liveness probe (always 200 if process is alive)
#   GET /health/ready  — readiness probe (checks interaction index is loaded)
#
# Usage — imported and mounted in drug_interaction_server.py when --http is set.
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import time
from typing import Any, Callable, Dict

from fastapi import APIRouter
from fastapi.responses import JSONResponse

_START_TIME: float = time.time()

router = APIRouter(tags=["health"])


def make_health_router(
    *,
    service_name: str = "medguard-mcp",
    version: str = "0.1.0",
    readiness_check: Callable[[], bool] | None = None,
) -> APIRouter:
    """
    Factory that returns a FastAPI APIRouter with /health and /health/ready.

    Parameters
    ----------
    service_name    : Human-readable service identifier echoed in the response.
    version         : Application version string.
    readiness_check : Optional callable that returns True when the service is
                      fully initialised (e.g. data index loaded).  If None,
                      /health/ready behaves the same as /health.
    """

    health_router = APIRouter(tags=["health"])

    @health_router.get("/health", summary="Liveness probe")
    async def liveness() -> JSONResponse:
        """Always returns 200 while the process is alive."""
        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "service": service_name,
                "version": version,
                "uptime_seconds": round(time.time() - _START_TIME, 1),
            },
        )

    @health_router.get("/health/ready", summary="Readiness probe")
    async def readiness() -> JSONResponse:
        """
        Returns 200 when the service is ready to handle requests,
        503 otherwise (e.g. data index still loading).
        """
        if readiness_check is not None:
            ready = readiness_check()
        else:
            ready = True

        status_code = 200 if ready else 503
        return JSONResponse(
            status_code=status_code,
            content={
                "status": "ready" if ready else "initialising",
                "service": service_name,
                "version": version,
                "uptime_seconds": round(time.time() - _START_TIME, 1),
            },
        )

    return health_router
