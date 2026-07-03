# syntax=docker/dockerfile:1
# ─────────────────────────────────────────────────────────────────────────────
# MedGuard — multi-stage Dockerfile
#
# Stages
#   builder  – installs Python deps into a clean prefix (layer-cached)
#   runtime  – copies only the installed packages + source (smaller image)
#
# Services
#   MCP server  : python mcp_server/server.py --http --port 8081
#   Agent runner: python main.py [--query "..."]
#
# Both services share this image; the CMD / command field in docker-compose
# selects which process actually starts.
# ─────────────────────────────────────────────────────────────────────────────

# ── Stage 1: build dependencies ──────────────────────────────────────────────
FROM python:3.12-slim AS builder

WORKDIR /install

# Install build tools needed for some compiled packages
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        libffi-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install/pkg -r requirements.txt


# ── Stage 2: runtime image ───────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

LABEL maintainer="MedGuard Demo"
LABEL description="MedGuard — multi-agent medication management concierge"
LABEL org.opencontainers.image.source="https://github.com/your-org/medguard"

# Non-root user for security
RUN groupadd --gid 1001 medguard \
 && useradd  --uid 1001 --gid medguard --shell /bin/bash --create-home medguard

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install/pkg /usr/local

# Copy application source
COPY --chown=medguard:medguard . .

# Ensure runtime data directory exists and is writable
RUN mkdir -p /app/data && chown -R medguard:medguard /app/data

# Switch to non-root user
USER medguard

# ── Ports ────────────────────────────────────────────────────────────────────
# 8080 — agent API / future HTTP API (Cloud Run default)
# 8081 — MCP server HTTP/SSE transport
EXPOSE 8080 8081

# ── Health-check (used by docker-compose + Cloud Run) ────────────────────────
# Hits the /health endpoint on the MCP server; override PORT env var if needed.
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD python -c "\
import urllib.request, sys; \
r = urllib.request.urlopen('http://localhost:' + __import__('os').getenv('MCP_HTTP_PORT','8081') + '/health', timeout=8); \
sys.exit(0 if r.status == 200 else 1)" \
    || exit 1

# ── Default command — override in docker-compose per service ─────────────────
CMD ["python", "main.py"]
