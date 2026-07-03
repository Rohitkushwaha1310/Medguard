# MedGuard — Deployment Guide

> **Reminder**: MedGuard is a technology demonstration built for an academic competition.
> It does **NOT** provide real medical advice. All patient data is entirely synthetic.

---

## Table of Contents

1. [Local Development with Docker Compose](#1-local-development-with-docker-compose)
2. [Building & Pushing the Container Image](#2-building--pushing-the-container-image)
3. [Deploying to Google Cloud Run](#3-deploying-to-google-cloud-run)
   - [3.1 Prerequisites](#31-prerequisites)
   - [3.2 Store Secrets in Secret Manager](#32-store-secrets-in-secret-manager)
   - [3.3 Deploy the MCP Server](#33-deploy-the-mcp-server)
   - [3.4 Deploy the Orchestrator Agent](#34-deploy-the-orchestrator-agent)
   - [3.5 Cloud Run Service-to-Service Communication](#35-cloud-run-service-to-service-communication)
4. [Environment Variables Reference](#4-environment-variables-reference)
5. [Health-Check Endpoints](#5-health-check-endpoints)
6. [Continuous Deployment (Cloud Build)](#6-continuous-deployment-cloud-build)
7. [Troubleshooting](#7-troubleshooting)

---

## 1. Local Development with Docker Compose

```bash
# 1. Clone the repository
git clone https://github.com/your-org/medguard.git
cd medguard

# 2. Create your local environment file
cp .env.example .env
#    Set at minimum: GOOGLE_API_KEY and optionally ENCRYPTION_KEY

# 3. Build and start all services
docker compose up --build

# 4. Run a single-shot query instead of the interactive CLI
docker compose run --rm medguard python main.py --query "Check interactions for warfarin and aspirin"

# 5. Tear down (keeps named volume with SQLite data)
docker compose down

# 6. Tear down AND wipe all persisted data
docker compose down -v
```

### Services started by `docker compose up`

| Service | Port (host) | Description |
|---|---|---|
| `mcp-server` | 8081 | Drug-interaction MCP server (HTTP/SSE) |
| `medguard` | 8080 | Orchestrator agent (interactive CLI / future HTTP API) |

The orchestrator waits until the MCP server `/health` endpoint returns `200`
before starting (controlled by `depends_on: condition: service_healthy`).

---

## 2. Building & Pushing the Container Image

```bash
PROJECT_ID="your-gcp-project-id"
REGION="us-central1"
REPO="medguard"

# Authenticate to Artifact Registry
gcloud auth configure-docker ${REGION}-docker.pkg.dev

# Create the Artifact Registry repository (one-time)
gcloud artifacts repositories create ${REPO} \
  --repository-format=docker \
  --location=${REGION} \
  --description="MedGuard container images"

# Build and push
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/medguard:latest"
docker build --target runtime -t "${IMAGE}" .
docker push "${IMAGE}"
```

---

## 3. Deploying to Google Cloud Run

Both services use the **same container image** — the `command` argument selects which
process runs, exactly as in `docker-compose.yml`.

### 3.1 Prerequisites

```bash
# Enable required APIs
gcloud services enable \
  run.googleapis.com \
  artifactregistry.googleapis.com \
  secretmanager.googleapis.com \
  cloudbuild.googleapis.com \
  --project=${PROJECT_ID}

# Create a dedicated service account
gcloud iam service-accounts create medguard-sa \
  --display-name="MedGuard Runtime SA" \
  --project=${PROJECT_ID}

SA="medguard-sa@${PROJECT_ID}.iam.gserviceaccount.com"

# Grant Secret Manager access
gcloud projects add-iam-policy-binding ${PROJECT_ID} \
  --member="serviceAccount:${SA}" \
  --role="roles/secretmanager.secretAccessor"
```

### 3.2 Store Secrets in Secret Manager

```bash
# Google API key
echo -n "YOUR_GOOGLE_API_KEY" | \
  gcloud secrets create medguard-google-api-key \
    --data-file=- --project=${PROJECT_ID}

# Fernet encryption key
# Generate with: python -c "from security.encryption import generate_key; print(generate_key())"
echo -n "YOUR_FERNET_KEY" | \
  gcloud secrets create medguard-encryption-key \
    --data-file=- --project=${PROJECT_ID}

# Grant the SA access to each secret
for SECRET in medguard-google-api-key medguard-encryption-key; do
  gcloud secrets add-iam-policy-binding ${SECRET} \
    --member="serviceAccount:${SA}" \
    --role="roles/secretmanager.secretAccessor" \
    --project=${PROJECT_ID}
done
```

### 3.3 Deploy the MCP Server

> Cloud Run listens on port `8080` by default, so we pass `--port 8080` to the MCP server.

```bash
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/medguard:latest"

gcloud run deploy medguard-mcp-server \
  --image="${IMAGE}" \
  --command="python" \
  --args="mcp_server/server.py,--http,--port,8080" \
  --port=8080 \
  --region=${REGION} \
  --service-account=${SA} \
  --memory=512Mi \
  --cpu=1 \
  --min-instances=0 \
  --max-instances=5 \
  --concurrency=80 \
  --timeout=60 \
  --no-allow-unauthenticated \
  --set-env-vars="MCP_HTTP_PORT=8080,MCP_HTTP_HOST=0.0.0.0,LOG_LEVEL=INFO,INTERACTIONS_JSON_PATH=mcp_server/data/interactions.json" \
  --set-secrets="GOOGLE_API_KEY=medguard-google-api-key:latest,ENCRYPTION_KEY=medguard-encryption-key:latest" \
  --project=${PROJECT_ID}

# Save the MCP server URL for the next step
MCP_SERVER_URL=$(gcloud run services describe medguard-mcp-server \
  --region=${REGION} --project=${PROJECT_ID} \
  --format="value(status.url)")
echo "MCP Server URL: ${MCP_SERVER_URL}"
```

### 3.4 Deploy the Orchestrator Agent

```bash
gcloud run deploy medguard-orchestrator \
  --image="${IMAGE}" \
  --command="python" \
  --args="main.py" \
  --port=8080 \
  --region=${REGION} \
  --service-account=${SA} \
  --memory=1Gi \
  --cpu=1 \
  --min-instances=0 \
  --max-instances=3 \
  --concurrency=10 \
  --timeout=300 \
  --allow-unauthenticated \
  --set-env-vars="LOG_LEVEL=INFO,MCP_SERVER_SCRIPT=mcp_server/drug_interaction_server.py,GEMINI_MODEL=gemini-2.0-flash" \
  --set-env-vars="MEDICATIONS_DB_PATH=/tmp/medications.db,INTERACTIONS_CACHE_DB_PATH=/tmp/interactions_cache.db,NOTIFICATION_LOG_PATH=/tmp/notifications.jsonl,AUDIT_LOG_PATH=/tmp/audit.jsonl" \
  --set-secrets="GOOGLE_API_KEY=medguard-google-api-key:latest,ENCRYPTION_KEY=medguard-encryption-key:latest" \
  --project=${PROJECT_ID}
```

> **Important**: Cloud Run containers have an **ephemeral filesystem**. SQLite databases
> and JSONL logs written to `/tmp` will not persist across restarts. For production,
> replace SQLite with Cloud Firestore or Cloud SQL, and route logs to Cloud Logging.

### 3.5 Cloud Run Service-to-Service Communication

Grant the orchestrator's service account permission to invoke the MCP server:

```bash
gcloud run services add-iam-policy-binding medguard-mcp-server \
  --region=${REGION} \
  --member="serviceAccount:${SA}" \
  --role="roles/run.invoker" \
  --project=${PROJECT_ID}
```

When calling the MCP server from the orchestrator, include an OIDC identity token:

```python
import google.auth.transport.requests
import google.oauth2.id_token

def get_id_token(audience: str) -> str:
    auth_req = google.auth.transport.requests.Request()
    return google.oauth2.id_token.fetch_id_token(auth_req, audience)
```

---

## 4. Environment Variables Reference

| Variable | Required | Default | Description |
|---|---|---|---|
| `GOOGLE_API_KEY` | **Yes** | — | Google AI Studio / Gemini API key |
| `ENCRYPTION_KEY` | No | — | Fernet key for field-level PII encryption. Plain-text storage if unset (warning logged). |
| `GEMINI_MODEL` | No | `gemini-2.0-flash` | Gemini model identifier |
| `MCP_HTTP_PORT` | No | `8081` | Port for MCP server HTTP mode |
| `MCP_HTTP_HOST` | No | `0.0.0.0` | Bind address for MCP server HTTP mode |
| `MCP_SERVER_SCRIPT` | No | `mcp_server/drug_interaction_server.py` | Path used by orchestrator to spawn MCP in stdio mode |
| `INTERACTIONS_JSON_PATH` | No | `mcp_server/data/interactions.json` | Drug interaction dataset location |
| `MEDICATIONS_DB_PATH` | No | `data/medications.db` | SQLite path for medication schedules |
| `INTERACTIONS_CACHE_DB_PATH` | No | `data/interactions_cache.db` | SQLite cache for interaction lookups |
| `DEMO_PATIENTS_FILE` | No | `data/demo_patients.json` | Demo patient data file |
| `ESCALATION_WEBHOOK_URL` | No | — | Webhook URL for caregiver escalation alerts |
| `ESCALATION_GRACE_MINUTES` | No | `30` | Minutes before missed-dose triggers escalation |
| `NOTIFICATION_LOG_PATH` | No | `data/notifications.jsonl` | Append-only notification audit log |
| `AUDIT_LOG_PATH` | No | `data/audit.jsonl` | Append-only patient-data access audit log |
| `LOG_LEVEL` | No | `INFO` | Python logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

---

## 5. Health-Check Endpoints

When the MCP server runs in HTTP mode (`--http`), two endpoints are available:

| Endpoint | Method | Purpose | Normal Response |
|---|---|---|---|
| `/health` | GET | **Liveness** — process is alive | `200 {"status":"ok", "uptime_seconds":…}` |
| `/health/ready` | GET | **Readiness** — data index loaded | `200 {"status":"ready"}` or `503 {"status":"initialising"}` |

```bash
# Local (docker compose)
curl http://localhost:8081/health
curl http://localhost:8081/health/ready

# Cloud Run (authenticated)
curl -H "Authorization: Bearer $(gcloud auth print-identity-token)" \
     https://medguard-mcp-server-xxxx-uc.a.run.app/health
```

Cloud Run automatically uses the `HEALTHCHECK` instruction baked into the Dockerfile,
which calls `GET /health` every 30 s with a 10 s timeout, failing after 3 retries.

---

## 6. Continuous Deployment (Cloud Build)

Add `cloudbuild.yaml` to the repository root:

```yaml
# cloudbuild.yaml
steps:
  - name: 'gcr.io/cloud-builders/docker'
    args:
      - build
      - --target=runtime
      - -t
      - '${_REGION}-docker.pkg.dev/$PROJECT_ID/${_REPO}/medguard:$COMMIT_SHA'
      - -t
      - '${_REGION}-docker.pkg.dev/$PROJECT_ID/${_REPO}/medguard:latest'
      - .

  - name: 'gcr.io/cloud-builders/docker'
    args: ['push', '--all-tags',
           '${_REGION}-docker.pkg.dev/$PROJECT_ID/${_REPO}/medguard']

  - name: 'gcr.io/google.com/cloudsdktool/cloud-sdk'
    entrypoint: gcloud
    args:
      - run
      - deploy
      - medguard-mcp-server
      - --image=${_REGION}-docker.pkg.dev/$PROJECT_ID/${_REPO}/medguard:$COMMIT_SHA
      - --region=${_REGION}

  - name: 'gcr.io/google.com/cloudsdktool/cloud-sdk'
    entrypoint: gcloud
    args:
      - run
      - deploy
      - medguard-orchestrator
      - --image=${_REGION}-docker.pkg.dev/$PROJECT_ID/${_REPO}/medguard:$COMMIT_SHA
      - --region=${_REGION}

substitutions:
  _REGION: us-central1
  _REPO: medguard

images:
  - '${_REGION}-docker.pkg.dev/$PROJECT_ID/${_REPO}/medguard:$COMMIT_SHA'
  - '${_REGION}-docker.pkg.dev/$PROJECT_ID/${_REPO}/medguard:latest'
```

Connect Cloud Build to your GitHub repository in the
[Cloud Build Triggers](https://console.cloud.google.com/cloud-build/triggers) console
and set the trigger on pushes to `main`.

---

## 7. Troubleshooting

| Symptom | Likely Cause | Fix |
|---|---|---|
| `mcp-server` never becomes healthy | Port mismatch or slow startup | Check `docker compose logs mcp-server`; increase `start_period` |
| `medguard` exits immediately | Missing `GOOGLE_API_KEY` | Ensure `.env` exists with key set |
| `/health` returns `503` | Interaction index loading | Wait a few extra seconds; increase `start_period` |
| Cloud Run returns `403` on MCP calls | IAM binding missing | Run the `add-iam-policy-binding` in §3.5 |
| SQLite errors on Cloud Run | Ephemeral FS | Write only to `/tmp`; migrate to Firestore for production |
| `FastMCP.app` attribute missing | Old FastMCP version | Upgrade `mcp>=1.0.0` in `requirements.txt`; health falls back gracefully |

---

*Generated for MedGuard v0.1 — Kaggle AI Agents Capstone*
