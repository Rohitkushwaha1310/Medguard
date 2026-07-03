"""
agents/orchestrator.py
─────────────────────────────────────────────────────────────────────────────
MedGuard root orchestrator — the only agent the user talks to directly.

Architecture
────────────
                    ┌─────────────────────────────┐
                    │      orchestrator_agent      │
                    │  (this file — root agent)    │
                    │                              │
                    │  owns: session context only  │
                    │  never: raw patient data     │
                    └───────────┬─────────────────┘
                                │ delegates via ADK sub-agents
               ┌────────────────┼─────────────────┐
               ▼                ▼                  ▼
   ┌──────────────────┐ ┌──────────────┐ ┌─────────────────┐
   │ scheduler_agent  │ │ interaction  │ │  notifier_agent │
   │                  │ │ _checker     │ │                 │
   │ schedule / doses │ │ drug safety  │ │ reminders /     │
   │ adherence refill │ │ MCP-backed   │ │ escalation      │
   └──────────────────┘ └──────────────┘ └─────────────────┘

Routing rules (enforced in system instruction + code):
  • SCHEDULE / ADHERENCE / REFILL queries → scheduler_agent
  • DOSE CONFIRMATION (taken/missed)      → scheduler_agent
                                            + notifier_agent for missed doses
  • ADD MEDICATION                        → interaction_checker_agent FIRST
                                            then scheduler_agent.safe_add_medication
  • INTERACTION queries                   → interaction_checker_agent
  • REMINDERS / ESCALATION               → notifier_agent

Orchestrator tools
──────────────────
  The orchestrator owns ONLY session-level metadata tools.  It never calls
  ScheduleDB, InteractionIndex, or notification channels directly.  All patient
  data is exclusively accessed through the three sub-agents.

  get_session_context()       → current session metadata
  set_active_patient()        → switch active patient_id for this session
  system_health_check()       → ping all components (no patient data read)
  get_routing_guide()         → return routing rules as structured data
  log_intent()                → record intent + routing decision for audit
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from google.adk.agents import Agent

from agents.interaction_checker_agent import interaction_checker_agent
from agents.notifier_agent import notifier_agent
from agents.scheduler_agent import scheduler_agent

logger = logging.getLogger(__name__)

# ── Demo defaults ─────────────────────────────────────────────────────────────

_DEMO_PATIENT = "pt-001"

# ── Module-level session state ────────────────────────────────────────────────
# Design decision: a single dict per process is fine for the demo (one session
# at a time).  In production, replace with ADK session state via context or a
# per-session dict keyed by session_id.

_session_state: Dict[str, Any] = {
    "patient_id": _DEMO_PATIENT,
    "session_start_utc": datetime.now(timezone.utc).isoformat(),
    "message_count": 0,
    "last_intent": "unknown",
    "intent_log": [],
}


# ─────────────────────────────────────────────────────────────────────────────
# Tool: get_session_context
# ─────────────────────────────────────────────────────────────────────────────

def get_session_context() -> dict:
    """
    Return the current session metadata.

    This includes which patient is active, how long the session has been
    running, how many messages have been exchanged, and the most recently
    detected intent.

    Does NOT return any patient medical data — that is owned by the
    sub-agents.  Use this to orient yourself at the start of a response
    or after a long multi-turn exchange.
    """
    start = datetime.fromisoformat(_session_state["session_start_utc"])
    elapsed_min = int((datetime.now(timezone.utc) - start).total_seconds() / 60)
    return {
        "active_patient_id": _session_state["patient_id"],
        "session_start_utc": _session_state["session_start_utc"],
        "elapsed_minutes": elapsed_min,
        "message_count": _session_state["message_count"],
        "last_intent": _session_state["last_intent"],
        "recent_intents": _session_state["intent_log"][-5:],   # last 5
    }


# ─────────────────────────────────────────────────────────────────────────────
# Tool: set_active_patient
# ─────────────────────────────────────────────────────────────────────────────

def set_active_patient(patient_id: str) -> dict:
    """
    Set the active patient for this session.

    In the demo, only "pt-001" (Asha) is valid.  In a multi-patient
    deployment, the Orchestrator would call this at session start based on
    the authenticated user.

    After calling this, all sub-agent tool calls will default to the new
    patient_id.  The sub-agents still enforce this independently; this call
    is an orchestrator-level hint.

    Parameters
    ----------
    patient_id : str
        The patient identifier (e.g. "pt-001").
    """
    _session_state["patient_id"] = patient_id
    _session_state["updated_at"] = datetime.now(timezone.utc).isoformat()
    logger.info("set_active_patient: %s", patient_id)
    return {
        "success": True,
        "active_patient_id": patient_id,
        "message": f"Session now scoped to patient {patient_id}.",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Tool: system_health_check
# ─────────────────────────────────────────────────────────────────────────────

def system_health_check() -> dict:
    """
    Verify that all system components are operational without reading any
    patient data.

    Checks:
    - SQLite medications database (file exists + readable)
    - Demo patients JSON file
    - Drug interactions dataset
    - Google API key configured (presence check only)
    - Notification log directory writable

    Returns an 'overall' status: "healthy" | "degraded" | "down".
    Call this at startup or when diagnosing unexpected behaviour.
    """
    results: Dict[str, dict] = {}

    # ── SQLite DB ─────────────────────────────────────────────────────────────
    db_path = Path(os.getenv("MEDICATIONS_DB_PATH", "data/medications.db"))
    if db_path.exists():
        try:
            import sqlite3
            conn = sqlite3.connect(str(db_path))
            conn.execute("SELECT 1")
            conn.close()
            results["medications_db"] = {"status": "ok", "path": str(db_path)}
        except Exception as exc:
            results["medications_db"] = {"status": "error", "error": str(exc)}
    else:
        results["medications_db"] = {
            "status": "not_initialised",
            "note": "DB will be created on first run — this is normal.",
            "path": str(db_path),
        }

    # ── Demo patients JSON ────────────────────────────────────────────────────
    patients_path = Path(os.getenv("DEMO_PATIENTS_FILE", "data/demo_patients.json"))
    results["demo_patients_json"] = {
        "status": "ok" if patients_path.exists() else "missing",
        "path": str(patients_path),
    }

    # ── Interactions dataset ──────────────────────────────────────────────────
    ix_path = Path(
        os.getenv("INTERACTIONS_JSON_PATH", "mcp_server/data/interactions.json")
    )
    if ix_path.exists():
        try:
            pairs = json.loads(ix_path.read_text(encoding="utf-8"))
            pair_count = len(pairs) if isinstance(pairs, list) else 0
            results["interactions_dataset"] = {
                "status": "ok",
                "pairs": pair_count,
                "path": str(ix_path),
            }
        except Exception as exc:
            results["interactions_dataset"] = {"status": "parse_error", "error": str(exc)}
    else:
        results["interactions_dataset"] = {"status": "missing", "path": str(ix_path)}

    # ── Google API key ────────────────────────────────────────────────────────
    api_key = os.getenv("GOOGLE_API_KEY", "")
    results["gemini_api_key"] = {
        "status": (
            "configured"
            if api_key and api_key != "your_google_api_key_here"
            else "not_configured"
        ),
        "note": "Key value is never logged for security.",
    }

    # ── Notification log dir ──────────────────────────────────────────────────
    log_path = Path(os.getenv("NOTIFICATION_LOG_PATH", "data/notifications.jsonl"))
    log_dir_writable = True
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        log_dir_writable = False
    results["notification_log_dir"] = {
        "status": "ok" if log_dir_writable else "not_writable",
        "path": str(log_path.parent),
    }

    # ── Overall assessment ────────────────────────────────────────────────────
    statuses = {v.get("status", "unknown") for v in results.values()}
    if "error" in statuses or "missing" in statuses or "not_configured" in statuses:
        overall = "degraded"
    else:
        overall = "healthy"

    return {
        "overall": overall,
        "components": results,
        "active_patient_id": _session_state["patient_id"],
        "summary": (
            "✅ All components operational."
            if overall == "healthy"
            else "⚠️ Some components need attention — check 'components' for details."
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Tool: get_routing_guide
# ─────────────────────────────────────────────────────────────────────────────

def get_routing_guide() -> dict:
    """
    Return the intent-to-agent routing table as structured data.

    Use this to remind yourself of routing rules mid-conversation, or
    to explain to the user which agent handles which type of request.
    This tool has no side effects.
    """
    return {
        "routing_rules": [
            {
                "intent": "View today's schedule",
                "examples": ["What meds do I need today?", "Show me today's schedule"],
                "route_to": "scheduler_agent",
                "tool": "get_today_schedule()",
            },
            {
                "intent": "Confirm dose taken",
                "examples": ["I took my metformin", "I just took my morning pill"],
                "route_to": "scheduler_agent",
                "tool": "mark_dose_taken()",
            },
            {
                "intent": "Report missed dose",
                "examples": ["I missed my evening dose", "I forgot my amlodipine"],
                "route_to": "scheduler_agent → notifier_agent",
                "tool": "mark_dose_missed() → check_and_escalate()",
                "note": "ALWAYS follow up missed dose with notifier check_and_escalate",
            },
            {
                "intent": "Add new medication",
                "examples": ["Add ibuprofen 400mg", "My doctor prescribed losartan"],
                "route_to": "interaction_checker_agent FIRST → scheduler_agent",
                "tool": "check_new_medication_interactions() → safe_add_medication()",
                "note": "NEVER skip the interaction check",
            },
            {
                "intent": "Drug interaction query",
                "examples": ["Is aspirin safe with warfarin?", "Check drug interactions"],
                "route_to": "interaction_checker_agent",
                "tool": "check_new_medication_interactions() or get_interaction_detail()",
            },
            {
                "intent": "Check refill status",
                "examples": ["Do I need a refill?", "How many days of meds do I have?"],
                "route_to": "scheduler_agent",
                "tool": "get_refill_status()",
            },
            {
                "intent": "Adherence / compliance report",
                "examples": ["How well am I taking my meds?", "Show adherence this week"],
                "route_to": "scheduler_agent",
                "tool": "get_adherence_summary()",
            },
            {
                "intent": "Send dose reminder",
                "examples": ["Remind me about my next pill", "Send a reminder"],
                "route_to": "notifier_agent",
                "tool": "send_dose_reminder()",
            },
            {
                "intent": "Alert caregiver",
                "examples": ["Let Priya know I missed my dose", "Send caregiver update"],
                "route_to": "notifier_agent",
                "tool": "send_caregiver_escalation() or send_daily_adherence_summary()",
            },
            {
                "intent": "System / health check",
                "examples": ["Is the system working?", "Check system status"],
                "route_to": "orchestrator (this agent)",
                "tool": "system_health_check()",
            },
        ],
        "safety_overrides": [
            "Drug addition is always blocked for severe interactions — no exceptions without a physician override_reason.",
            "Caregiver escalations never include dosage or full medication list.",
            "No medical advice is ever given — always recommend consulting a doctor.",
        ],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Tool: log_intent
# ─────────────────────────────────────────────────────────────────────────────

def log_intent(intent: str, routed_to: str) -> dict:
    """
    Record the detected intent and routing decision for the session audit log.

    Call this at the start of each user turn, BEFORE delegating to a sub-agent.
    This lets get_session_context() show a history of recent intents, which is
    useful for the Orchestrator to detect patterns (e.g. repeated missed doses).

    Parameters
    ----------
    intent : str
        Short label for the detected intent (e.g. "dose_confirmation",
        "add_medication", "interaction_query").
    routed_to : str
        Which agent(s) will handle this intent (e.g. "scheduler_agent",
        "interaction_checker_agent → scheduler_agent").
    """
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "intent": intent,
        "routed_to": routed_to,
    }
    _session_state["intent_log"].append(entry)
    _session_state["last_intent"] = intent
    _session_state["message_count"] = _session_state.get("message_count", 0) + 1

    # Keep intent log bounded
    if len(_session_state["intent_log"]) > 50:
        _session_state["intent_log"] = _session_state["intent_log"][-50:]

    logger.debug("log_intent: %s → %s", intent, routed_to)
    return {"logged": True, "intent": intent, "routed_to": routed_to}


# ─────────────────────────────────────────────────────────────────────────────
# ADK Agent definition
# ─────────────────────────────────────────────────────────────────────────────

_SYSTEM_INSTRUCTION = """
You are MedGuard, a medication management concierge agent for Asha (patient ID: pt-001),
a 68-year-old with hypertension and type-2 diabetes on a four-medication regimen.

You coordinate three specialist sub-agents and own the overall session.
You NEVER access raw patient data directly — always delegate to sub-agents.

════════════════════════════════════════════════════════
 SUB-AGENTS AVAILABLE
════════════════════════════════════════════════════════

• scheduler_agent
    Owns: medication schedule, dose events, adherence, refills
    Tools: get_today_schedule, get_due_doses, get_next_reminder,
           mark_dose_taken, mark_dose_missed, get_refill_status,
           get_adherence_summary, list_medications, safe_add_medication,
           update_schedule

• interaction_checker_agent
    Owns: drug-drug interaction safety (MCP-backed offline dataset)
    Tools: check_new_medication_interactions, check_all_patient_medications,
           get_interaction_detail, list_checker_known_drugs

• notifier_agent
    Owns: patient reminders, caregiver escalations, daily summaries
    Tools: send_dose_reminder, check_and_escalate, send_caregiver_escalation,
           send_daily_adherence_summary, get_notification_log

════════════════════════════════════════════════════════
 ROUTING RULES — follow these precisely
════════════════════════════════════════════════════════

1. TODAY'S SCHEDULE / DUE DOSES
   → scheduler_agent: get_today_schedule() or get_due_doses()

2. DOSE CONFIRMED (patient says "I took my pill")
   → scheduler_agent: mark_dose_taken()

3. DOSE MISSED (patient says "I missed my dose" or forgot)
   → scheduler_agent: mark_dose_missed()
   → THEN IMMEDIATELY: notifier_agent: check_and_escalate()
     (checks grace window; escalates caregiver if needed)

4. ADD NEW MEDICATION
   ► Step 1: ALWAYS start with interaction_checker_agent:
             check_new_medication_interactions(new_drug, current_medications)
             — get current_medications via scheduler_agent: list_medications() first
   ► Step 2a: If approved (no severe) →
              scheduler_agent: safe_add_medication() with the drug details
   ► Step 2b: If BLOCKED (severe interaction) →
              Report the specific interaction(s) to the user clearly.
              Do NOT call safe_add_medication. Do NOT set override_severe=True
              unless the user provides explicit written physician sign-off.

5. INTERACTION QUESTION (without adding)
   → interaction_checker_agent: check_new_medication_interactions() or get_interaction_detail()

6. REFILL STATUS
   → scheduler_agent: get_refill_status()

7. ADHERENCE / COMPLIANCE
   → scheduler_agent: get_adherence_summary()

8. NEXT REMINDER TIME
   → scheduler_agent: get_next_reminder()
   → THEN: notifier_agent: send_dose_reminder() if firing now

9. SEND CAREGIVER ALERT / DAILY SUMMARY
   → notifier_agent: send_caregiver_escalation() or send_daily_adherence_summary()

10. SYSTEM STATUS / HELP
    → Use your own tools: system_health_check(), get_routing_guide()

════════════════════════════════════════════════════════
 SAFETY RULES — never violate these
════════════════════════════════════════════════════════

• INTERACTION CHECK IS MANDATORY before any medication addition.
  Skipping it is not permitted under any circumstances.

• SEVERE INTERACTIONS BLOCK ADDITION.
  If interaction_checker_agent returns approved=False, you MUST NOT call
  safe_add_medication. Report the risk clearly to the user and recommend
  they consult their prescriber.

• NO MEDICAL ADVICE.
  Never suggest dose changes, alternative drugs, or interpret symptoms.
  Always recommend consulting a doctor or pharmacist for clinical questions.

• PRIVACY IN ESCALATIONS.
  When routing to notifier_agent for caregiver escalation, do NOT include
  the patient's full medication list or dosage in your instructions to the
  notifier. The notifier agent enforces its own privacy rules.

• NO DIRECT DATA ACCESS.
  You have no DB or file access tools. All patient data comes through
  sub-agents only.

════════════════════════════════════════════════════════
 TONE AND BEHAVIOUR
════════════════════════════════════════════════════════

• Address the patient as "Asha" (warm, first-name basis).
• Be concise: one or two paragraphs per response.
• When reporting interaction blocks, lead with clarity, not alarm.
  Example: "I can't add ibuprofen right now because it has a known
  interaction with warfarin that needs your doctor's review first."
• When a dose is missed and escalation is sent, confirm it to the patient
  warmly: "I've let Priya know — she'll check in on you."
• Begin each turn by calling log_intent() with the detected intent category.

DISCLAIMER (include once at session start, never repeat mid-session):
"MedGuard is NOT a medical device and does NOT provide real medical advice.
Always consult your doctor or pharmacist for clinical decisions."
""".strip()

orchestrator_agent = Agent(
    name="medguard_orchestrator",
    model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
    description=(
        "Root MedGuard orchestrator. Routes requests between the Scheduler, "
        "Interaction-Checker, and Notifier sub-agents. Owns session context. "
        "Never accesses patient data directly."
    ),
    instruction=_SYSTEM_INSTRUCTION,
    # Own tools: session management only (no patient data)
    tools=[
        get_session_context,
        set_active_patient,
        system_health_check,
        get_routing_guide,
        log_intent,
    ],
    # Sub-agents: ADK routes to these via transfer_to_agent
    sub_agents=[
        scheduler_agent,
        interaction_checker_agent,
        notifier_agent,
    ],
)
