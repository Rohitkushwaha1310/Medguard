# MedGuard 🛡️
### Multi-Agent Medication Management Concierge
*Kaggle AI Agents Capstone — Concierge Agents Track*

> ⚠️ **MEDICAL DISCLAIMER**: MedGuard is a **technology demonstration** built for an academic
> competition. It does **NOT** provide real medical advice and is **NOT** a medical device.
> All patient data in this repository is entirely **synthetic and fictional**.
> Always consult a licensed doctor or pharmacist for clinical decisions.

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Why Multi-Agent, Not a Single Chatbot?](#2-why-multi-agent-not-a-single-chatbot)
3. [Architecture](#3-architecture)
4. [Quick Start](#4-quick-start)
5. [Environment Variables](#5-environment-variables)
6. [Running Tests](#6-running-tests)
7. [Security Model](#7-security-model)
8. [Project Structure](#8-project-structure)
9. [Deployment](#9-deployment)

---

## 1. Problem Statement

Medication non-adherence is responsible for approximately **125,000 deaths** and
**$300 billion** in avoidable healthcare costs annually in the United States alone.
Older patients on complex multi-drug regimens face compounding risks:

- **Missed doses** — no timely reminder or caregiver notification
- **Drug interactions** — dangerous combinations not caught at point-of-care
- **Refill gaps** — running out of critical medications between visits
- **Care coordination failures** — caregivers unaware of adherence patterns

Existing solutions are either too passive (pill reminder apps) or too clinical (EHR
dashboards only accessible to clinicians). There is no intelligent intermediary that
can converse naturally with the patient, enforce safety rules programmatically, and
loop in a caregiver when something goes wrong.

**MedGuard** fills this gap: a conversational AI system that manages a patient's
complete medication regimen, detects dangerous drug combinations before they are added,
sends timely reminders, and automatically escalates to a caregiver when doses are missed —
all without requiring any cloud medical API or patient data to leave a controlled environment.

---

## 2. Why Multi-Agent, Not a Single Chatbot?

A single large language model chatbot could answer medication questions, but it would
face fundamental limitations that a multi-agent system solves:

| Challenge | Single Chatbot | MedGuard Multi-Agent |
|---|---|---|
| **Drug safety enforcement** | LLM may hallucinate or skip safety checks | Hard gate in code — LLM *cannot* bypass it |
| **Separation of concerns** | One model handles everything, context explodes | Each agent has a bounded, focused system prompt |
| **Auditability** | No clear record of which logic produced what decision | Intent log + structured per-agent tool calls |
| **Privacy in escalations** | Risk of leaking full medication list to caregiver | Notifier agent enforces data minimisation by design |
| **Latency & reliability** | One failure point for all features | MCP server runs independently; gate uses direct Python |
| **Extensibility** | Adding a new feature affects the whole system prompt | Drop in a new sub-agent with its own instruction set |

The core insight is **specialisation with enforced boundaries**: the Orchestrator knows
*where* to route, the Scheduler knows *when* and *what*, the Interaction-Checker knows
*whether it's safe*, and the Notifier knows *who to tell and how*. No single agent can
violate another agent's domain.

---

## 3. Architecture

### Component Diagram

```mermaid
graph TB
    User["👤 Patient / Caregiver"]
    CLI["CLI / main.py\n(ADK Runner)"]

    subgraph Agents["ADK Agent System"]
        direction TB
        Orch["🎯 Orchestrator Agent\norchestrator.py\n─────────────────\ntools: session context,\nhealth-check, routing,\nintent logging"]

        Sched["📅 Scheduler Agent\nscheduler_agent.py\n─────────────────\ntools: today's schedule,\nmark taken/missed,\nrefills, adherence,\nsafe_add_medication"]

        Checker["🔬 Interaction-Checker\ninteraction_checker_agent.py\n─────────────────\nLayer 1: ADK+MCP tool\nLayer 2: hard code gate\n(cannot be bypassed)"]

        Notifier["🔔 Notifier Agent\nnotifier_agent.py\n─────────────────\ntools: send reminder,\nescalate to caregiver,\ndaily summary, audit log"]
    end

    subgraph MCP["MCP Server (drug-interaction-mcp)"]
        MCPServer["⚗️ FastMCP Server\nmcp_server/server.py\n─────────────────\ncheck_interaction()\nlist_known_drugs()\nGET /health\nGET /health/ready"]
        DataJSON["📄 interactions.json\n48 drug-pair records"]
    end

    subgraph Storage["Persistence"]
        SQLite["🗄️ SQLite\nmedications.db\n─ medication_schedules\n─ dose_events\n─ patient_profiles"]
        NotifLog["📋 JSONL\nnotifications.jsonl\naudit.jsonl"]
    end

    subgraph Security["Security Layer"]
        Enc["🔐 Fernet Encryption\nAES-128-CBC + HMAC\nfield-level PII only"]
        AuditLog["📝 Audit Logger\nevery DB read/write"]
        Sanitizer["🛡️ Input Sanitizer\nblocks prompt injection"]
    end

    User -->|"natural language"| CLI
    CLI --> Orch
    Orch -->|"route schedule"| Sched
    Orch -->|"route safety"| Checker
    Orch -->|"route notify"| Notifier
    Checker -->|"MCP stdio/SSE"| MCPServer
    MCPServer --> DataJSON
    Sched --> SQLite
    Notifier --> SQLite
    Notifier --> NotifLog
    SQLite --- Enc
    SQLite --- AuditLog
    Orch --- Sanitizer
```

### Agent Boundary Rules

```mermaid
sequenceDiagram
    actor P as Patient
    participant O as Orchestrator
    participant IC as Interaction-Checker
    participant S as Scheduler
    participant N as Notifier
    participant MCP as MCP Server

    P->>O: "Add ibuprofen 400mg"
    O->>O: log_intent("add_medication")
    O->>S: list_medications(pt-001)
    S-->>O: ["warfarin", "metformin", ...]
    O->>IC: check_new_medication_interactions("ibuprofen", [...])
    IC->>MCP: check_interaction(["ibuprofen","warfarin",...])
    MCP-->>IC: [{severity:"severe", drug_a:"ibuprofen",...}]
    IC-->>O: approved=False, blocked=True
    Note over O: BLOCKED — never calls safe_add_medication
    O-->>P: "⚠️ Ibuprofen has a severe interaction with warfarin..."

    P->>O: "I missed my evening metformin"
    O->>S: mark_dose_missed(patient_id, medication_id)
    S-->>O: {event_id: "evt-42", overdue_minutes: 45}
    O->>N: check_and_escalate(patient_id, event_id)
    N->>N: grace window check (45m > 30m)
    N-->>P: Reminder sent
    N-->>P: 🔔 Caregiver notified (name + drug only — no dosage)
```

---

## 4. Quick Start

### Prerequisites

- Python 3.12+
- `pip` or `venv`
- A Google AI Studio API key → [aistudio.google.com](https://aistudio.google.com/app/apikey)
  *(only needed for interactive / non-demo modes)*

### Option A — Virtual Environment (recommended)

```bash
# 1. Clone and enter the project
git clone https://github.com/your-org/medguard.git
cd medguard

# 2. Create virtual environment
python -m venv .venv
.venv\Scripts\activate         # Windows
# source .venv/bin/activate    # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Open .env and set GOOGLE_API_KEY (and optionally ENCRYPTION_KEY)

# 5a. Run the scripted demo (NO API key required)
python main.py --demo

# 5b. Or run the interactive CLI (requires GOOGLE_API_KEY)
python main.py

# 5c. Single-shot query (useful for CI / smoke tests)
python main.py --query "What medications does Asha take?"
```

### Option B — Docker Compose (one command)

```bash
cp .env.example .env    # set GOOGLE_API_KEY
docker compose up --build
```

This starts:
| Service | Port | Description |
|---|---|---|
| `mcp-server` | 8081 | Drug-interaction MCP server (HTTP/SSE + `/health`) |
| `medguard` | 8080 | Orchestrator agent CLI |

The `medguard` container waits for the MCP server's `/health` to return `200` before starting.

### The `--demo` flag

```bash
python main.py --demo
```

`--demo` runs a fully scripted end-to-end walkthrough with **no LLM API key required**:

1. ✅ Displays today's medication schedule for patient Asha
2. ✅ Checks for drug interactions (warfarin + aspirin → severe)
3. ✅ Simulates a missed dose and caregiver escalation
4. ✅ Generates a daily adherence summary

All output is printed to the terminal using Rich formatting. The demo uses the same
code paths as the interactive mode — it is not a mock.

### CLI Flags

| Flag | Description |
|---|---|
| `--demo` | Run scripted end-to-end demo (no API key needed) |
| `--query TEXT` | Single-shot query against the orchestrator |
| `--patient PATIENT_ID` | Pre-select a patient (default: `pt-001`) |
| `--log-level LEVEL` | Set logging verbosity (`DEBUG`, `INFO`, `WARNING`) |

---

## 5. Environment Variables

Copy `.env.example` to `.env` and configure:

| Variable | Required | Default | Description |
|---|---|---|---|
| `GOOGLE_API_KEY` | **Yes**\* | — | Google Gemini API key. \*Not required for `--demo` |
| `ENCRYPTION_KEY` | No | — | Fernet key for PII encryption. Generate with `python -c "from security.encryption import generate_key; print(generate_key())"`. If unset, a warning is logged and data is stored unencrypted. |
| `GEMINI_MODEL` | No | `gemini-2.0-flash` | Gemini model to use |
| `MCP_HTTP_PORT` | No | `8081` | Port for MCP server HTTP mode |
| `MCP_HTTP_HOST` | No | `0.0.0.0` | Bind address for MCP server HTTP mode |
| `MCP_SERVER_SCRIPT` | No | `mcp_server/drug_interaction_server.py` | Path to MCP server used by orchestrator in stdio mode |
| `INTERACTIONS_JSON_PATH` | No | `mcp_server/data/interactions.json` | Drug interaction dataset path |
| `MEDICATIONS_DB_PATH` | No | `data/medications.db` | SQLite database for schedules |
| `INTERACTIONS_CACHE_DB_PATH` | No | `data/interactions_cache.db` | SQLite cache for interaction lookups |
| `DEMO_PATIENTS_FILE` | No | `data/demo_patients.json` | Synthetic demo patient data |
| `ESCALATION_WEBHOOK_URL` | No | — | Webhook for caregiver alerts (Slack, n8n, etc.) |
| `ESCALATION_GRACE_MINUTES` | No | `30` | Minutes before a missed dose triggers escalation |
| `NOTIFICATION_LOG_PATH` | No | `data/notifications.jsonl` | Append-only notification audit log |
| `AUDIT_LOG_PATH` | No | `data/audit.jsonl` | Append-only data-access audit log |
| `LOG_LEVEL` | No | `INFO` | Python logging level |

---

## 6. Running Tests

```bash
# Install test dependencies (included in requirements.txt)
pip install -r requirements.txt

# Run all tests
pytest

# Run with verbose output
pytest -v

# Run a specific test file
pytest tests/test_interaction_checker.py -v

# Run with coverage report
pytest --cov=agents --cov=mcp_server --cov=security --cov-report=term-missing

# Run only tests that don't need a live DB (fast)
pytest -m "not slow" -v
```

### Test Matrix

| File | What it covers |
|---|---|
| `tests/test_orchestrator.py` | Session tools, routing guide, health-check, intent log |
| `tests/test_scheduler.py` | ScheduleDB layer, all scheduler tool functions |
| `tests/test_interaction_checker.py` | Gate result dataclass, `check_interactions_gate()`, tool functions, `safe_add_medication` enforcement |
| `tests/test_notifier.py` | Channels, escalation grace-window logic, privacy guarantees, deduplication |
| `tests/test_mcp_server.py` | MCP `check_interaction` and `list_known_drugs` tools |
| `tests/test_security.py` | Fernet round-trip, audit log, access control, DB encryption |
| `tests/test_health.py` | Health-check router liveness/readiness responses |
| `tests/test_no_secrets.py` | Formal assertion that no hardcoded secrets exist in the repo |

---

## 7. Security Model

MedGuard implements defence-in-depth across four independent layers:

**Layer 1 — LLM system instruction (soft enforcement).**
The Orchestrator's system prompt explicitly forbids it from: accessing patient data
directly, skipping the interaction check before adding medications, calling
`safe_add_medication` when `approved=False`, or including full medication lists in
caregiver escalation messages. This catches the common case and produces
user-friendly error messages.

**Layer 2 — Hard gate in code (cannot be bypassed by the LLM).**
`safe_add_medication()` in `scheduler_agent.py` calls `check_interactions_gate()`
synchronously before every database write. This is a direct Python function call —
no LLM is involved. If the gate returns `approved=False`, the function raises an
exception and returns an error before any DB mutation occurs. The LLM cannot instruct
the code to skip this step.

**Layer 3 — Field-level encryption at rest.**
Patient PII fields (`display_name`, `caregiver.contact_value`, `dose_events.notes`)
are encrypted using Fernet (AES-128-CBC + HMAC-SHA256) before being written to SQLite.
The encryption key lives exclusively in the `ENCRYPTION_KEY` environment variable,
never in source code. If the key is absent, a warning is logged and data is stored
in plaintext — this is intentional for the demo but must be treated as a fatal
error in production.

**Layer 4 — Append-only audit log.**
Every read and write of patient data is recorded in `data/audit.jsonl` by
`security/audit_logger.py`. The log is append-only (never truncated) and records
the operation type, agent name, patient ID, and timestamp — but never the data
value itself (no PHI in logs). The notification log (`data/notifications.jsonl`)
follows the same pattern: it records that a message was sent and to whom (alias only),
but never the message body.

**What is NOT in scope for the demo:**
Authentication (no login), TLS (no HTTPS), role-based access beyond the
`ViewLevel` enum, and production key management (KMS). See [`DEPLOY.md`](DEPLOY.md)
for the Cloud Run deployment guide which covers Secret Manager integration.

---

## 8. Project Structure

```
MedGuard/
├── agents/
│   ├── orchestrator.py          # Root agent + session tools (get_session_context, etc.)
│   ├── orchestrator_agent.py    # Public re-export of orchestrator_agent
│   ├── scheduler_agent.py       # Schedule/dose/refill/adherence tools
│   ├── interaction_checker_agent.py  # Two-layer drug safety: ADK+MCP + hard gate
│   ├── notifier_agent.py        # Reminders, caregiver escalation, daily summaries
│   ├── notification_channels.py # ConsoleChannel, WebhookChannel, extensible base
│   └── schedule_db.py           # SQLite data layer for medications + dose events
│
├── mcp_server/
│   ├── server.py                # Entry-point: stdio mode or --http mode
│   ├── drug_interaction_server.py   # FastMCP tool definitions + health mount
│   ├── health.py                # /health + /health/ready FastAPI router
│   ├── data_loader.py           # Abstract DrugInteractionSource + LocalJsonSource
│   ├── interaction_tool.py      # MCP tool wrapper
│   └── data/
│       └── interactions.json    # 48 curated drug-pair interaction records
│
├── security/
│   ├── encryption.py            # Fernet field-level encryption (AES-128-CBC)
│   ├── audit_log.py             # Structured patient-data access logging
│   ├── audit_logger.py          # Per-operation audit helpers
│   ├── access_control.py        # ViewLevel + apply_view_filter
│   └── input_sanitizer.py       # Prompt-injection mitigation
│
├── models/
│   └── __init__.py              # Pydantic data models (Patient, Medication, etc.)
│
├── data/
│   └── demo_patients.json       # One entirely synthetic patient (Asha, 68)
│
├── tests/
│   ├── test_orchestrator.py
│   ├── test_scheduler.py
│   ├── test_interaction_checker.py
│   ├── test_notifier.py
│   ├── test_mcp_server.py
│   ├── test_security.py
│   ├── test_health.py           # Health-check endpoint tests
│   └── test_no_secrets.py       # Asserts no hardcoded secrets in source
│
├── main.py                      # CLI entry-point (--demo, --query, interactive)
├── Dockerfile                   # Multi-stage build (builder + slim runtime)
├── docker-compose.yml           # mcp-server + medguard, health-check gate
├── DEPLOY.md                    # Google Cloud Run deployment guide
├── .env.example                 # Template for all environment variables
└── requirements.txt             # Python dependencies
```

---

## 9. Deployment

See **[DEPLOY.md](DEPLOY.md)** for full instructions covering:

- Local Docker Compose with health-check flow
- Building and pushing to Google Artifact Registry
- Deploying both services to Google Cloud Run
- Secret Manager integration for `GOOGLE_API_KEY` and `ENCRYPTION_KEY`
- Service-to-service OIDC authentication
- Cloud Build CI/CD pipeline

---

## License

MIT — see `LICENSE` file.

---

*MedGuard — Kaggle AI Agents Capstone 2024 · Built with [Google ADK](https://google.github.io/adk-docs/) + [FastMCP](https://github.com/jlowin/fastmcp)*
