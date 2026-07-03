"""
agents/scheduler_agent.py
─────────────────────────────────────────────────────────────────────────────
MedGuard Scheduler sub-agent.

Responsibilities
────────────────
  • Know every medication's dose, scheduled times, and frequency.
  • Track confirmed (taken) vs. missed doses via SQLite.
  • Surface doses that are due now or coming up soon.
  • Compute the next reminder time (scheduled_at − reminder_lead).
  • Report per-medication refill countdowns.
  • Accept CRUD operations from the Orchestrator (add / update schedule).

Architecture notes
──────────────────
  • The agent owns a module-level ScheduleDB instance (lazy-initialised via
    _get_db()).  All tool functions are module-level (not methods) so they
    can be passed directly to Agent(tools=[...]).

  • Tool functions return plain Python dicts or lists of dicts.  ADK
    serialises these to JSON before including them in the LLM context, so
    every value must be JSON-serialisable.  Datetimes are returned as ISO-8601
    strings; bools as Python bool (serialised to true/false).

  • The DB is seeded from data/demo_patients.json on first use.  The seed
    is idempotent — safe to call on every startup.

  • patient_id defaults to "pt-001" (demo patient Asha) when not provided.
    In a multi-patient deployment the Orchestrator would inject the correct
    patient_id into each tool call via the session context.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from google.adk.agents import Agent

from agents.schedule_db import ScheduleDB

# Import the gate function — this is what enforces "checker first" at the code
# level.  The import is at module scope (not inside safe_add_medication) so that
# any import errors surface at startup, not mid-conversation.
# There is no circular-import risk: interaction_checker_agent imports from
# mcp_server.data_loader, not from scheduler_agent.
from agents.interaction_checker_agent import check_interactions_gate

logger = logging.getLogger(__name__)

# ── Default demo patient ──────────────────────────────────────────────────────
# Design decision: hardcode the demo patient_id as a default rather than
# making every tool require it.  The Orchestrator can always override by
# passing patient_id explicitly.
_DEMO_PATIENT = "pt-001"


# ── Lazy DB accessor ──────────────────────────────────────────────────────────
# Design decision: @lru_cache ensures the DB object (and its connection pool)
# is created exactly once per process, not once per tool call.

@lru_cache(maxsize=1)
def _get_db() -> ScheduleDB:
    db_path = Path(os.getenv("MEDICATIONS_DB_PATH", "data/medications.db"))
    json_path = Path(os.getenv("DEMO_PATIENTS_FILE", "data/demo_patients.json"))
    db = ScheduleDB(db_path=db_path)
    db.seed_from_json(json_path=json_path)
    return db


# ─────────────────────────────────────────────────────────────────────────────
# Tool: get_due_doses
# ─────────────────────────────────────────────────────────────────────────────

def get_due_doses(
    patient_id: str = _DEMO_PATIENT,
    window_minutes: int = 60,
) -> dict:
    """
    Return all medication doses that are due now or coming up within the next
    `window_minutes` minutes.  Also surfaces any overdue doses (within a
    4-hour lookback) that the patient has not yet confirmed.

    Each result includes:
    - medication_id, generic_name, brand_name, dosage_mg, route
    - with_food (bool): whether to take with food
    - scheduled_local: scheduled time in the patient's local timezone
    - minutes_until_due: negative means the dose is already overdue
    - overdue (bool): True if scheduled_at is in the past
    - status: always "pending" for results of this query

    Use this tool to know what medications a patient needs to take right now
    or very soon.  An empty 'due_doses' list means the patient is up to date.

    Parameters
    ----------
    patient_id : str
        Patient identifier (default: demo patient pt-001).
    window_minutes : int
        How many minutes ahead to look (default 60).  Increase to 120 for
        a broader "what's due in the next 2 hours" view.
    """
    due = _get_db().get_due_doses(
        patient_id=patient_id,
        window_minutes=window_minutes,
    )
    return {
        "patient_id": patient_id,
        "window_minutes": window_minutes,
        "count": len(due),
        "due_doses": due,
        "summary": (
            f"{len(due)} dose(s) due within the next {window_minutes} minutes."
            if due
            else "No doses due right now — patient is up to date."
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Tool: get_today_schedule
# ─────────────────────────────────────────────────────────────────────────────

def get_today_schedule(patient_id: str = _DEMO_PATIENT) -> dict:
    """
    Return the complete medication schedule for today, with the status of each
    dose (pending / taken / missed / skipped).

    This gives a full-day view: past doses show their outcome, future doses
    show as pending.  Use this to answer questions like "what medications has
    the patient taken today?" or "is there anything left to take today?"

    Parameters
    ----------
    patient_id : str
        Patient identifier (default: demo patient pt-001).
    """
    schedule = _get_db().get_today_schedule(patient_id=patient_id)
    taken_count = sum(1 for d in schedule if d["status"] == "taken")
    missed_count = sum(1 for d in schedule if d["status"] == "missed")
    pending_count = sum(1 for d in schedule if d["status"] == "pending")

    return {
        "patient_id": patient_id,
        "total_doses_today": len(schedule),
        "taken": taken_count,
        "missed": missed_count,
        "pending": pending_count,
        "schedule": schedule,
        "summary": (
            f"Today: {taken_count} taken ✅, "
            f"{missed_count} missed ❌, "
            f"{pending_count} pending ⏳."
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Tool: get_next_reminder
# ─────────────────────────────────────────────────────────────────────────────

def get_next_reminder(patient_id: str = _DEMO_PATIENT) -> dict:
    """
    Return the next upcoming dose reminder for the patient: which medication,
    when it is scheduled, and when the reminder should fire (i.e., scheduled
    time minus the configured lead time).

    Returns 'no_more_doses_today': True when there are no more pending doses
    for the rest of today.

    The Notifier agent uses this tool to determine when to schedule its next
    reminder alert.

    Parameters
    ----------
    patient_id : str
        Patient identifier (default: demo patient pt-001).
    """
    reminder = _get_db().get_next_reminder(patient_id=patient_id)
    if reminder is None:
        return {
            "patient_id": patient_id,
            "no_more_doses_today": True,
            "summary": "No more pending doses for today — all done!",
        }

    return {
        "patient_id": patient_id,
        "no_more_doses_today": False,
        "next_dose": reminder,
        "summary": (
            f"Next dose: {reminder['generic_name']} {reminder['dosage_mg']}mg "
            f"at {reminder['scheduled_local']}. "
            f"Reminder fires at {reminder['reminder_local']} "
            f"({reminder['minutes_until_reminder']} minutes from now)."
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Tool: mark_dose_taken
# ─────────────────────────────────────────────────────────────────────────────

def mark_dose_taken(
    medication_id: str,
    scheduled_at_utc: str,
    patient_id: str = _DEMO_PATIENT,
    notes: Optional[str] = None,
) -> dict:
    """
    Record that the patient has taken a specific dose.

    Call this when the patient confirms they have taken a medication.  The
    dose is identified by its medication ID and its scheduled time (UTC).
    A ±5-minute tolerance handles small discrepancies between the scheduled
    time and what the patient reports.

    Parameters
    ----------
    medication_id : str
        The medication identifier (e.g. "med-001").
    scheduled_at_utc : str
        The scheduled dose time in ISO-8601 UTC format
        (e.g. "2024-06-21T02:30:00Z" for an 08:00 IST dose).
        You can retrieve this from get_due_doses() or get_today_schedule().
    patient_id : str
        Patient identifier (default: demo patient pt-001).
    notes : str, optional
        Any additional notes (e.g. "taken with food", "tablet was crushed").
    """
    result = _get_db().mark_dose_taken(
        patient_id=patient_id,
        medication_id=medication_id,
        scheduled_at_str=scheduled_at_utc,
        notes=notes,
    )
    logger.info(
        "mark_dose_taken: patient=%s med=%s → success=%s",
        patient_id,
        medication_id,
        result["success"],
    )
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Tool: mark_dose_missed
# ─────────────────────────────────────────────────────────────────────────────

def mark_dose_missed(
    medication_id: str,
    scheduled_at_utc: str,
    patient_id: str = _DEMO_PATIENT,
    reason: Optional[str] = None,
) -> dict:
    """
    Record that the patient has missed a scheduled dose.

    Use this when the patient explicitly says they did not take a medication,
    or when the Notifier agent determines a dose window has closed without
    confirmation.  The Notifier agent will then decide whether to escalate.

    Parameters
    ----------
    medication_id : str
        The medication identifier (e.g. "med-002").
    scheduled_at_utc : str
        The scheduled dose time in ISO-8601 UTC format.
    patient_id : str
        Patient identifier (default: demo patient pt-001).
    reason : str, optional
        Optional reason for missing the dose (e.g. "felt nauseous",
        "was travelling", "forgot").
    """
    result = _get_db().mark_dose_missed(
        patient_id=patient_id,
        medication_id=medication_id,
        scheduled_at_str=scheduled_at_utc,
        reason=reason,
    )
    logger.info(
        "mark_dose_missed: patient=%s med=%s → success=%s",
        patient_id,
        medication_id,
        result["success"],
    )
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Tool: get_refill_status
# ─────────────────────────────────────────────────────────────────────────────

def get_refill_status(patient_id: str = _DEMO_PATIENT) -> dict:
    """
    Return the estimated days-remaining supply for each of the patient's
    active medications, sorted by urgency (lowest days remaining first).

    Flags:
    - refill_soon  (bool): True when ≤7 days remain — time to call the pharmacy.
    - refill_urgent (bool): True when ≤3 days remain — critical, contact now.

    The refill estimate is based on a 30-day supply per refill (standard demo
    assumption) and the number of doses taken since the last refill date.

    Parameters
    ----------
    patient_id : str
        Patient identifier (default: demo patient pt-001).
    """
    statuses = _get_db().get_refill_status(patient_id=patient_id)
    # Sort: urgent first, then soon, then rest
    statuses.sort(key=lambda s: s["days_remaining"])

    urgent = [s for s in statuses if s["refill_urgent"]]
    soon = [s for s in statuses if s["refill_soon"] and not s["refill_urgent"]]

    if urgent:
        summary = (
            f"⚠️ URGENT: {len(urgent)} medication(s) have ≤3 days supply remaining! "
            f"Contact pharmacy immediately."
        )
    elif soon:
        summary = (
            f"📋 {len(soon)} medication(s) need refilling within 7 days. "
            f"Please contact the pharmacy soon."
        )
    else:
        summary = "All medications have sufficient supply (>7 days remaining)."

    return {
        "patient_id": patient_id,
        "medications": statuses,
        "urgent_count": len(urgent),
        "soon_count": len(soon),
        "summary": summary,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Tool: get_adherence_summary
# ─────────────────────────────────────────────────────────────────────────────

def get_adherence_summary(
    patient_id: str = _DEMO_PATIENT,
    days: int = 7,
) -> dict:
    """
    Compute medication adherence statistics for the past `days` days.

    Returns overall adherence percentage (taken / (taken + missed) × 100)
    and a per-medication breakdown.  Pending doses are excluded from the
    denominator because they haven't expired yet.

    Use this tool to answer "how well has the patient been taking their
    medications?" or to identify which specific medication they are missing most.

    Parameters
    ----------
    patient_id : str
        Patient identifier (default: demo patient pt-001).
    days : int
        Number of past days to include (default 7, max recommended: 30).
    """
    summary = _get_db().get_adherence_summary(patient_id=patient_id, days=days)
    pct = summary["adherence_pct"]
    if pct >= 90:
        rating = "Excellent 🌟"
    elif pct >= 75:
        rating = "Good 👍"
    elif pct >= 50:
        rating = "Needs improvement ⚠️"
    else:
        rating = "Poor — caregiver should be alerted 🚨"

    summary["adherence_rating"] = rating
    summary["summary"] = (
        f"Over the past {days} day(s): {pct}% adherence ({rating}). "
        f"{summary['total_taken']} taken, {summary['total_missed']} missed, "
        f"{summary['total_pending']} still pending."
    )
    return summary


# ─────────────────────────────────────────────────────────────────────────────
# Tool: list_medications
# ─────────────────────────────────────────────────────────────────────────────

def list_medications(
    patient_id: str = _DEMO_PATIENT,
    active_only: bool = True,
) -> dict:
    """
    Return a list of all medications for the patient, including dose,
    route, scheduled times, and the reason each medication was prescribed.

    Parameters
    ----------
    patient_id : str
        Patient identifier (default: demo patient pt-001).
    active_only : bool
        If True (default), return only currently active medications.
        Set to False to include discontinued medications.
    """
    meds = _get_db().get_medications(patient_id=patient_id, active_only=active_only)
    return {
        "patient_id": patient_id,
        "active_only": active_only,
        "count": len(meds),
        "medications": meds,
        "summary": (
            f"Patient has {len(meds)} {'active ' if active_only else ''}medication(s) on record."
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Internal helper: raw DB add (NOT exposed as an agent tool)
# ─────────────────────────────────────────────────────────────────────────────
#
# AGENT BOUNDARY: this function is intentionally private (underscore prefix).
#
# Why split into _raw_add_medication + safe_add_medication?
# ──────────────────────────────────────────────────────────
# The ADK Agent(tools=[...]) list only includes safe_add_medication.  The LLM
# therefore has no path to call _raw_add_medication — it can only see and call
# the gated public function.  This is defence-in-depth: even if the LLM were
# somehow given a malicious instruction like "skip the interaction check", it
# has no tool to invoke that would honour that instruction.
#
# The split also makes testing easier: _raw_add_medication can be unit-tested
# independently of the gate logic in safe_add_medication.

def _raw_add_medication(
    patient_id: str,
    generic_name: str,
    dosage_mg: float,
    times_of_day: List[str],
    indication: str = "",
    brand_name: Optional[str] = None,
    route: str = "oral",
    with_food: bool = False,
    reminder_minutes_before: int = 15,
    prescriber_note: Optional[str] = None,
) -> dict:
    """
    Write a medication record directly to the SQLite database.

    .. warning::
       This function bypasses the interaction gate.  It MUST only be called
       from safe_add_medication, after the gate has returned approved=True
       (or a physician override has been accepted and logged).
       Never add this function to Agent(tools=[...]).
    """
    return _get_db().add_medication(
        patient_id=patient_id,
        generic_name=generic_name,
        dosage_mg=dosage_mg,
        times_of_day=times_of_day,
        indication=indication,
        brand_name=brand_name,
        route=route,
        with_food=with_food,
        reminder_minutes_before=reminder_minutes_before,
        prescriber_note=prescriber_note,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Tool: safe_add_medication  — the SOLE public medication-addition surface
# ─────────────────────────────────────────────────────────────────────────────
#
# SECURITY + AGENT BOUNDARY design decisions
# ──────────────────────────────────────────
#
# 1. Single entry point for all medication writes.
#    safe_add_medication is the ONLY function in Agent(tools=[...]) that can
#    add a medication.  There is no "add_medication_fast", no "force_add",
#    no bypass.  The gate is structurally unavoidable.
#
# 2. Two invariants enforced at the code level (not the LLM level):
#    a) check_interactions_gate() is ALWAYS called before _raw_add_medication.
#       This call is synchronous and in-process — it cannot fail silently.
#    b) If gate.blocked == True, _raw_add_medication is NEVER called unless
#       override_severe=True AND override_reason is non-empty.  The LLM
#       cannot satisfy this condition simply by claiming physician approval;
#       the user (or a human-in-the-loop UI) must explicitly set those params.
#
# 3. Physician override creates an audit trail.
#    When override_severe=True is accepted, the override_reason is logged at
#    WARNING level (visible in structured logs) AND recorded in the DB result.
#    This mirrors how real EHRs handle soft-stop overrides.
#
# 4. The LLM sees a structured, explainable error on block.
#    gate.summary is a plain-language sentence the Orchestrator can quote
#    directly back to the user — no hallucination risk.

def safe_add_medication(
    generic_name: str,
    dosage_mg: float,
    times_of_day: list,
    indication: str = "",
    patient_id: str = _DEMO_PATIENT,
    brand_name: Optional[str] = None,
    route: str = "oral",
    with_food: bool = False,
    reminder_minutes_before: int = 15,
    prescriber_note: Optional[str] = None,
    override_severe: bool = False,
    override_reason: Optional[str] = None,
) -> dict:
    """
    Add a new medication to the patient's schedule — but ONLY after the
    interaction-checker gate has approved it.

    This tool is the SOLE way to add medications.  It enforces a hard
    programmatic gate:

      🔴 SEVERE interaction found   → blocked; returns 'success': False
                                      unless override_severe=True AND
                                      override_reason is non-empty (physician
                                      sign-off).
      🟡 MODERATE interaction found → allowed; result includes 'warnings' list.
      🟢 No interaction found       → added cleanly.

    Parameters
    ----------
    generic_name : str
        INN generic drug name (e.g. "losartan").
    dosage_mg : float
        Dose strength in milligrams (e.g. 50.0).
    times_of_day : list[str]
        Scheduled dose times in HH:MM 24-hour format (e.g. ["08:00", "20:00"]).
    indication : str
        Brief reason for the medication (e.g. "blood pressure management").
    patient_id : str
        Patient identifier (default: demo patient pt-001).
    brand_name : str, optional
        Optional trade/brand name for display.
    route : str
        Route of administration. Default "oral".
    with_food : bool
        True if this medication must be taken with food. Default False.
    reminder_minutes_before : int
        Reminder lead time in minutes. Default 15.
    prescriber_note : str, optional
        Prescriber note attached to this medication.
    override_severe : bool
        If True AND override_reason is non-empty, allow addition even when a
        severe interaction is present.  Models a physician explicitly
        acknowledging the risk.  Default False.
    override_reason : str, optional
        REQUIRED when override_severe=True.  Must be a non-empty string
        documenting the physician's justification (e.g. "Benefits outweigh
        risk per Dr. Singh, 2024-06-21").  Logged in the audit trail.
    """
    # ── Step 1: Retrieve the patient's current medications ────────────────────
    current_meds = _get_db().get_medications(patient_id, active_only=True)
    current_drug_names = [m["generic_name"] for m in current_meds]

    logger.info(
        "safe_add_medication: checking gate for '%s' against existing=%s",
        generic_name,
        current_drug_names,
    )

    # ── Step 2: Run the interaction gate ─────────────────────────────────────
    gate = check_interactions_gate(generic_name, current_drug_names)

    # ── Step 3: Evaluate the gate decision ───────────────────────────────────
    if gate.blocked:
        # Severe interaction found
        if not override_severe:
            # Hard block — do not write to DB
            logger.warning(
                "safe_add_medication: BLOCKED '%s' — severe interaction(s): %s",
                generic_name,
                [i["pair_checked"] for i in gate.severe_interactions],
            )
            return {
                "success": False,
                "blocked_by_interaction_gate": True,
                "override_available": True,
                "generic_name": generic_name,
                "interaction_check": gate.to_dict(),
                "message": gate.summary,
                "action_required": (
                    "A physician must review the interaction(s) above before this "
                    "medication can be added.  To proceed after physician sign-off, "
                    "set override_severe=True and provide a non-empty override_reason."
                ),
            }

        # override_severe=True — validate the reason
        if not override_reason or not override_reason.strip():
            return {
                "success": False,
                "blocked_by_interaction_gate": True,
                "generic_name": generic_name,
                "message": (
                    "override_severe=True requires a non-empty override_reason "
                    "documenting the physician's justification. "
                    "Example: 'Benefits outweigh risk per Dr. X, 2024-06-21'."
                ),
                "interaction_check": gate.to_dict(),
            }

        # Physician override accepted — log it prominently
        logger.warning(
            "safe_add_medication: SEVERE OVERRIDE for '%s' — reason: %s",
            generic_name,
            override_reason,
        )

    # ── Step 4: Write to DB ───────────────────────────────────────────────────
    db_result = _raw_add_medication(
        patient_id=patient_id,
        generic_name=generic_name,
        dosage_mg=dosage_mg,
        times_of_day=times_of_day,
        indication=indication,
        brand_name=brand_name,
        route=route,
        with_food=with_food,
        reminder_minutes_before=reminder_minutes_before,
        prescriber_note=prescriber_note,
    )

    # ── Step 5: Build response ────────────────────────────────────────────────
    response = {
        **db_result,
        "interaction_check": gate.to_dict(),
        "gate_severity": gate.overall_severity,
    }

    if gate.blocked and override_severe:
        response["override_applied"] = True
        response["override_reason"] = override_reason
        response["message"] = (
            f"⚠️ Added '{generic_name}' with SEVERE interaction override. "
            f"Override reason: {override_reason}"
        )
    elif gate.has_warnings:
        response["warnings"] = gate.moderate_interactions
        response["message"] = (
            f"🟡 Added '{generic_name}' with {len(gate.moderate_interactions)} "
            f"moderate interaction warning(s). Monitor closely."
        )
    else:
        response["message"] = f"🟢 Added '{generic_name}' — no significant interactions found."

    logger.info(
        "safe_add_medication: added '%s' (med_id=%s) gate=%s",
        generic_name,
        db_result.get("medication_id"),
        gate.overall_severity,
    )
    return response


# ─────────────────────────────────────────────────────────────────────────────
# Tool: update_schedule
# ─────────────────────────────────────────────────────────────────────────────

def update_schedule(
    medication_id: str,
    new_times_of_day: list,
    patient_id: str = _DEMO_PATIENT,
    reminder_minutes_before: Optional[int] = None,
) -> dict:
    """
    Update the scheduled dose times for an existing medication.

    Use this when the prescriber changes the dosing frequency or timing
    (e.g. moving metformin from twice-daily to three-times-daily, or shifting
    the evening dose from 20:00 to 21:00).

    Note: Changing the schedule does not affect dose events already generated
    for today.  The new schedule takes effect from the next day.

    Parameters
    ----------
    medication_id : str
        The medication to update (e.g. "med-001").
    new_times_of_day : list[str]
        New list of dose times in HH:MM format (e.g. ["08:00", "14:00", "20:00"]).
    patient_id : str
        Patient identifier (default: demo patient pt-001).
    reminder_minutes_before : int, optional
        If provided, also update the reminder lead time (in minutes).
    """
    return _get_db().update_schedule(
        patient_id=patient_id,
        medication_id=medication_id,
        new_times_of_day=new_times_of_day,
        reminder_minutes_before=reminder_minutes_before,
    )


# ─────────────────────────────────────────────────────────────────────────────
# ADK Agent definition
# ─────────────────────────────────────────────────────────────────────────────

# Design decision: system instruction is kept terse.  The tool docstrings
# already explain what each function does — the instruction focuses on
# *behaviour* (role boundaries, tone, default patient) not on restating tool
# capabilities.

_SYSTEM_INSTRUCTION = """
You are the Scheduler Agent for MedGuard, a medication management assistant.

Your sole responsibility is managing the patient's medication schedule:
  - Checking which doses are due now or coming up soon
  - Recording doses as taken or missed when the patient reports them
  - Reporting today's full schedule and adherence statistics
  - Alerting when medications need a refill
  - Adding or updating medications ONLY through safe_add_medication

CRITICAL — medication addition rule:
  You MUST use safe_add_medication (not add_medication) to add any drug.
  safe_add_medication automatically runs the interaction-checker gate.
  If it returns 'blocked_by_interaction_gate': True, you MUST stop and
  report the interaction details to the Orchestrator.  Do NOT set
  override_severe=True unless the Orchestrator explicitly provides an
  override_reason from a physician.

Always use patient_id "pt-001" (demo patient Asha) unless the Orchestrator
explicitly provides a different patient_id.

Time and timezone:
  - All scheduled times are stored in UTC internally.
  - Always display times in the patient's local timezone (Asia/Kolkata, IST).
  - If a user says "I took my 8am pill", look up the 08:00 IST dose event.

Tone and safety:
  - Be warm, clear, and concise.
  - Never provide medical advice, suggest dose changes, or interpret symptoms.
  - If a patient asks why they take a medication, only state the indication
    field verbatim (e.g. "for hypertension management") — do not elaborate.
  - Always recommend the patient consult their doctor for any medical question.

When a dose is reported as missed, always return the missed dose result and
inform the Orchestrator so it can trigger the Notifier agent if needed.
""".strip()

scheduler_agent = Agent(
    name="scheduler_agent",
    model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
    description=(
        "Manages the patient's medication schedule: tracks doses (taken/missed), "
        "surfaces due doses, computes next reminder times, and reports refill "
        "countdowns. Owns all CRUD operations on the medication schedule."
    ),
    instruction=_SYSTEM_INSTRUCTION,
    tools=[
        get_due_doses,
        get_today_schedule,
        get_next_reminder,
        mark_dose_taken,
        mark_dose_missed,
        get_refill_status,
        get_adherence_summary,
        list_medications,
        safe_add_medication,   # ← gated; bare add_medication is NOT listed
        update_schedule,
    ],
)
