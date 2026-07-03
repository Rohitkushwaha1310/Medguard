"""
agents/notifier_agent.py
─────────────────────────────────────────────────────────────────────────────
MedGuard Notifier / Escalation sub-agent.

Responsibilities
────────────────
  • Send a dose reminder to the patient at (scheduled_time − lead_minutes).
  • After the grace window expires with no confirmation, escalate to the
    caregiver with minimal necessary information.
  • Log every notification in an in-memory ring buffer + JSONL audit file.
  • Never include the patient's full medication list, dosage, or conditions
    in a caregiver escalation (privacy-preserving by design).

Architecture notes
──────────────────
  Grace window
    Default 30 minutes, overridable per call or via ESCALATION_GRACE_MINUTES
    env var.  The Orchestrator may adjust for specific medications (e.g. a
    wider window for medications known to be taken with meals).

  Deduplication
    `_escalated_event_ids` is an in-memory set of event IDs that have already
    triggered an escalation in this session.  Prevents repeated alerts for
    the same missed dose.  In production, persist this to SQLite.

  Privacy
    Escalation messages contain:
      ✅  Patient's first name only
      ✅  Generic drug name of the missed dose only
      ✅  Scheduled time (local timezone)
      ✅  Minutes overdue
      ✅  Per-drug adherence for the *same* drug only (last 7 days)
      ❌  Dosage / strength
      ❌  Other medications on the patient's schedule
      ❌  Medical conditions / indications
      ❌  Patient ID or medical record number

  Notification log
    In-memory ring buffer (last 200 entries) + append-only JSONL file.
    The in-memory log resets on restart; the JSONL file persists.
    Neither log stores the message body — only type, recipient alias,
    channel, timestamp, and success flag.
"""

from __future__ import annotations

import collections
import json
import logging
import os
from collections import deque
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

from google.adk.agents import Agent

from agents.notification_channels import (
    ConsoleChannel,
    MessageType,
    NotificationChannel,
    NotificationResult,
    get_channel,
)
from agents.schedule_db import ScheduleDB

logger = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────

_DEMO_PATIENT          = "pt-001"
_GRACE_WINDOW_MINUTES  = int(os.getenv("ESCALATION_GRACE_MINUTES", "30"))
_NOTIF_LOG_PATH        = Path(os.getenv("NOTIFICATION_LOG_PATH", "data/notifications.jsonl"))
_NOTIF_LOG_MAX_MEM     = 200   # ring-buffer size


# ── In-memory state (reset on restart — see module docstring) ─────────────────

_notification_log: deque[dict] = deque(maxlen=_NOTIF_LOG_MAX_MEM)
_escalated_event_ids: set[str] = set()   # dedup: never escalate the same event twice


# ── DB accessor (mirrors scheduler's pattern; shared DB path) ─────────────────

@lru_cache(maxsize=1)
def _get_notifier_db() -> ScheduleDB:
    """
    Returns the shared ScheduleDB instance for this process.
    Seeded from demo_patients.json on first call.
    """
    db_path   = Path(os.getenv("MEDICATIONS_DB_PATH", "data/medications.db"))
    json_path = Path(os.getenv("DEMO_PATIENTS_FILE", "data/demo_patients.json"))
    db = ScheduleDB(db_path=db_path)
    db.seed_from_json(json_path=json_path)
    return db


# ── Caregiver loader ──────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _load_caregivers() -> Dict[str, dict]:
    """
    Load caregiver contact info from demo_patients.json, keyed by patient_id.
    Cached for the process lifetime.
    """
    json_path = Path(os.getenv("DEMO_PATIENTS_FILE", "data/demo_patients.json"))
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        return {
            p["patient_id"]: p.get("caregiver", {})
            for p in data.get("patients", [])
        }
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        logger.warning("_load_caregivers: could not load JSON — %s", exc)
        return {}


def _get_caregiver(patient_id: str) -> dict:
    """Return the caregiver dict for a patient, or empty dict if none."""
    return _load_caregivers().get(patient_id, {})


# ── Notification log helpers ──────────────────────────────────────────────────

def _record_notification(
    patient_id: str,
    message_type: str,
    recipient_display: str,
    channel: str,
    success: bool,
    delivery_id: str,
    medication_id: Optional[str] = None,
) -> None:
    """
    Append a structured record to the in-memory log and JSONL file.
    Deliberately omits the message body — stores only metadata.
    """
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "patient_id": patient_id,
        "medication_id": medication_id,
        "type": message_type,
        "recipient": recipient_display,
        "channel": channel,
        "success": success,
        "delivery_id": delivery_id,
    }
    _notification_log.append(entry)

    # Append to JSONL file (best-effort; never crash the agent if file write fails)
    try:
        _NOTIF_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with _NOTIF_LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
    except OSError as exc:
        logger.warning("_record_notification: JSONL write failed — %s", exc)


# ── UTC helpers ───────────────────────────────────────────────────────────────

def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _str_to_dt(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def _local_time_str(utc_str: str, tz: ZoneInfo) -> str:
    """Convert a UTC ISO string to a human-friendly local time string."""
    dt = _str_to_dt(utc_str).astimezone(tz)
    return dt.strftime("%I:%M %p %Z").lstrip("0")   # e.g. "8:00 AM IST"


# ── Message templates (pure functions — testable without channels) ─────────────

def _render_reminder(
    patient_name: str,
    drug_name: str,
    scheduled_local: str,
    with_food: bool,
) -> str:
    """
    Reminder message sent to the patient.

    Includes dosage via the schedule context but not medical condition /
    indication — agents should not speculate about why the drug is taken.
    """
    lines = [
        f"Hi {patient_name}! Time to take your {drug_name}.",
        "",
        f"⏰  Scheduled:  {scheduled_local}",
    ]
    if with_food:
        lines.append("🍽️   Take with:  Food")
    lines += [
        "",
        "Please confirm once you have taken this dose.",
        "— MedGuard",
    ]
    return "\n".join(lines)


def _render_escalation(
    caregiver_name: str,
    relationship: str,
    patient_first_name: str,
    drug_name: str,
    scheduled_local: str,
    minutes_late: int,
    recent_pattern: str,
) -> str:
    """
    Render the escalation message sent to the caregiver when a dose is overdue.

    PRIVACY BOUNDARY (enforced here, not by the LLM)
    ──────────────────────────────────────────────────
    This function receives exactly the data it needs to send — nothing more.
    The CALLER (check_and_escalate) is responsible for NOT passing:
      ✕  dosage / strength
      ✕  the patient's full medication list
      ✕  medical conditions or indications
      ✕  patient ID or medical record number

    The escalation message contains ONLY:
      ✓  Patient's first name (not surname, not ID)
      ✓  Generic drug name of the specific missed dose
      ✓  Scheduled time in local timezone
      ✓  Minutes overdue
      ✓  Per-drug adherence for this drug only (last 7 days)

    This design ensures a caregiver alert cannot inadvertently reveal the
    patient's complete health profile, even if the alert is forwarded or
    screenshot by the caregiver.
    """
    return "\n".join([
        f"Hello {caregiver_name} ({relationship}),",
        "",
        f"{patient_first_name}'s scheduled medication ({drug_name}) was due",
        f"at {scheduled_local} and has not been confirmed.",
        "",
        f"⏱   Time overdue:      {minutes_late} minute(s)",
        f"📊  Recent adherence:  {recent_pattern}",
        "",
        f"Please check on {patient_first_name}.",
        "",
        "— MedGuard (automated alert)",
        "⚕️  If this is a medical emergency, call emergency services.",
        "    Do not rely solely on this alert for urgent medical decisions.",
    ])


def _render_daily_summary(
    caregiver_name: str,
    patient_first_name: str,
    taken: int,
    missed: int,
    pending: int,
    adherence_pct: float,
    date_str: str,
) -> str:
    """
    End-of-day summary sent to the caregiver.
    Uses counts only — no drug names — for maximum privacy.
    """
    bar = "█" * int(adherence_pct / 10) + "░" * (10 - int(adherence_pct / 10))
    concern = (
        "\n⚠️  Adherence is below 75%. Consider checking in with the patient."
        if adherence_pct < 75 else ""
    )
    return "\n".join(filter(None, [
        f"Hello {caregiver_name},",
        "",
        f"Daily medication summary for {patient_first_name} — {date_str}",
        "",
        f"✅  Taken:    {taken}",
        f"❌  Missed:   {missed}",
        f"⏳  Pending:  {pending}",
        f"📈  Adherence: {bar} {adherence_pct:.0f}%",
        concern,
        "",
        "— MedGuard",
    ]))


def _build_recent_pattern(
    db: ScheduleDB,
    patient_id: str,
    medication_id: str,
    days: int = 7,
) -> str:
    """
    Build a one-line adherence pattern string for a single specific medication.

    PRIVACY BOUNDARY: this function scopes its DB query to medication_id only.
    The caregiver therefore receives adherence data for the ONE missed drug,
    not the patient's aggregate adherence across all medications.  This ensures
    the escalation message reveals nothing about the patient's other conditions
    or the broader medication regimen.

    Returns a human-readable string such as:
        "6/7 doses taken (86%) over the last 7 days"
        "No history recorded yet"
    """
    summary = db.get_adherence_summary(patient_id, days=days)
    by_med = {
        m.get("medication_id", m.get("generic_name")): m
        for m in summary.get("by_medication", [])
    }

    # Find this medication's stats
    med_data = by_med.get(medication_id, {})
    taken  = med_data.get("taken", 0)
    missed = med_data.get("missed", 0)
    total  = taken + missed

    if total == 0:
        return "No history recorded yet"

    pct = round(taken / total * 100)
    icons = "✅" * taken + "❌" * missed
    return f"{icons[:10]}  {taken}/{total} doses ({pct}%) in last {days} days"


# ─────────────────────────────────────────────────────────────────────────────
# Tool: send_dose_reminder
# ─────────────────────────────────────────────────────────────────────────────

def send_dose_reminder(
    medication_id: str,
    scheduled_at_utc: str,
    patient_id: str = _DEMO_PATIENT,
) -> dict:
    """
    Send a dose reminder to the patient for a specific upcoming or current dose.

    Call this when get_next_reminder() (from the Scheduler agent) says a
    reminder is due.  The notification is delivered via the ConsoleChannel
    in demo mode and logged to the notification audit file.

    Does NOT mark the dose as taken.  After sending the reminder, wait for
    the patient to confirm via mark_dose_taken() in the Scheduler agent.

    Parameters
    ----------
    medication_id : str
        Identifier of the medication to remind about (e.g. "med-001").
    scheduled_at_utc : str
        ISO-8601 UTC datetime of the scheduled dose (e.g. "2024-06-21T02:30:00Z").
    patient_id : str
        Patient identifier. Default: demo patient pt-001.
    """
    db = _get_notifier_db()

    # ── Gather medication + patient context ───────────────────────────────────
    meds = db.get_medications(patient_id, active_only=True)
    med  = next((m for m in meds if m["medication_id"] == medication_id), None)
    if med is None:
        return {
            "success": False,
            "message": f"Medication {medication_id} not found for patient {patient_id}.",
        }

    # ── Resolve patient display name and timezone ─────────────────────────────
    # Design decision: we use get_today_schedule to get the patient timezone
    # indirectly via the ScheduleDB's _patient_tz().  For demo this is fine.
    tz         = db._patient_tz(patient_id)
    local_time = _local_time_str(scheduled_at_utc, tz)

    # Patient display name from DB (patient_profiles table)
    import sqlite3
    with db._conn() as conn:
        row = conn.execute(
            "SELECT display_name FROM patient_profiles WHERE patient_id = ?",
            (patient_id,),
        ).fetchone()
    patient_name = row["display_name"] if row else "Patient"

    # ── Build and send ────────────────────────────────────────────────────────
    message   = _render_reminder(
        patient_name=patient_name,
        drug_name=med["generic_name"],
        scheduled_local=local_time,
        with_food=bool(med.get("with_food", 0)),
    )
    channel   = ConsoleChannel()
    result    = channel.send(
        recipient_display=patient_name,
        message=message,
        message_type=MessageType.REMINDER,
        metadata={"medication_id": medication_id, "scheduled_at": scheduled_at_utc},
    )

    _record_notification(
        patient_id=patient_id,
        message_type=MessageType.REMINDER.value,
        recipient_display=patient_name,
        channel=result.channel_name,
        success=result.success,
        delivery_id=result.delivery_id,
        medication_id=medication_id,
    )

    logger.info(
        "send_dose_reminder: patient=%s med=%s at=%s → %s",
        patient_id, medication_id, scheduled_at_utc, result.channel_name,
    )
    return {
        "success": result.success,
        "channel": result.channel_name,
        "patient": patient_name,
        "medication": med["generic_name"],
        "scheduled_local": local_time,
        "delivery_id": result.delivery_id,
        "message": f"Reminder sent to {patient_name} for {med['generic_name']} at {local_time}.",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Tool: check_and_escalate
# ─────────────────────────────────────────────────────────────────────────────

def check_and_escalate(
    medication_id: str,
    scheduled_at_utc: str,
    patient_id: str = _DEMO_PATIENT,
    grace_minutes: int = _GRACE_WINDOW_MINUTES,
) -> dict:
    """
    Evaluate whether a dose should trigger a caregiver escalation, and send
    the alert if the grace window has expired without patient confirmation.

    Decision logic:
      • status == taken / skipped  → no action needed
      • already escalated this session → skip (dedup)
      • overdue < grace_minutes   → return "within grace window" + wait time
      • overdue ≥ grace_minutes   → send escalation, mark event_id as escalated

    This tool is designed to be called periodically by the Orchestrator
    (e.g. every 5 minutes after a dose was due), not in a tight loop.

    Parameters
    ----------
    medication_id : str
        The medication to check (e.g. "med-001").
    scheduled_at_utc : str
        ISO-8601 UTC datetime of the scheduled dose.
    patient_id : str
        Patient identifier. Default: demo patient pt-001.
    grace_minutes : int
        Minutes of grace after scheduled time before escalating. Default: 30.
    """
    db  = _get_notifier_db()
    now = _utcnow()
    scheduled = _str_to_dt(scheduled_at_utc)
    minutes_overdue = int((now - scheduled).total_seconds() / 60)

    # ── Find the dose event ───────────────────────────────────────────────────
    today_schedule = db.get_today_schedule(patient_id)
    event = next(
        (e for e in today_schedule
         if e["medication_id"] == medication_id
         and e["scheduled_at"] == scheduled_at_utc),
        None,
    )

    if event is None:
        return {
            "escalation_needed": False,
            "reason": "Dose event not found in today's schedule.",
            "minutes_overdue": minutes_overdue,
        }

    event_id = event["event_id"]
    status   = event["status"]

    # ── Already resolved ──────────────────────────────────────────────────────
    if status in ("taken", "skipped"):
        return {
            "escalation_needed": False,
            "reason": f"Dose already marked as '{status}'.",
            "event_id": event_id,
            "minutes_overdue": minutes_overdue,
        }

    if event_id in _escalated_event_ids:
        return {
            "escalation_needed": False,
            "reason": "Escalation was already sent for this dose in this session.",
            "event_id": event_id,
            "minutes_overdue": minutes_overdue,
        }

    # ── Still within grace window ─────────────────────────────────────────────
    if minutes_overdue < grace_minutes:
        wait = grace_minutes - minutes_overdue
        return {
            "escalation_needed": False,
            "reason": f"Within grace window — {minutes_overdue}/{grace_minutes} min elapsed.",
            "event_id": event_id,
            "minutes_overdue": minutes_overdue,
            "minutes_until_escalation": wait,
            "summary": (
                f"Dose is {minutes_overdue} minute(s) overdue. "
                f"Escalation triggers in {wait} more minute(s) if not confirmed."
            ),
        }

    # ── Grace window expired → escalate ──────────────────────────────────────
    logger.warning(
        "check_and_escalate: grace window expired for %s/%s (%d min overdue) — escalating",
        patient_id, medication_id, minutes_overdue,
    )
    esc_result = send_caregiver_escalation(
        medication_id=medication_id,
        scheduled_at_utc=scheduled_at_utc,
        minutes_late=minutes_overdue,
        patient_id=patient_id,
    )

    if esc_result.get("success"):
        _escalated_event_ids.add(event_id)

    return {
        "escalation_needed": True,
        "event_id": event_id,
        "minutes_overdue": minutes_overdue,
        "grace_window_minutes": grace_minutes,
        "escalation_sent": esc_result.get("success", False),
        "escalation_result": esc_result,
        "summary": (
            f"Dose was {minutes_overdue} minute(s) overdue. "
            f"Caregiver escalation {'sent ✅' if esc_result.get('success') else 'FAILED ❌'}."
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Tool: send_caregiver_escalation
# ─────────────────────────────────────────────────────────────────────────────

def send_caregiver_escalation(
    medication_id: str,
    scheduled_at_utc: str,
    minutes_late: int,
    patient_id: str = _DEMO_PATIENT,
) -> dict:
    """
    Send a caregiver escalation alert for a specific missed dose.

    The message intentionally reveals minimal information:
    - Drug name of the specific missed dose (no dosage, no other drugs)
    - Scheduled time and minutes overdue
    - Recent adherence for THIS drug only (not the full medication list)

    The channel used is determined by the caregiver's contact_method field
    in demo_patients.json (default: console for demo).

    Parameters
    ----------
    medication_id : str
        The medication that was missed (e.g. "med-001").
    scheduled_at_utc : str
        ISO-8601 UTC datetime of the missed scheduled dose.
    minutes_late : int
        How many minutes have elapsed since the scheduled dose time.
    patient_id : str
        Patient identifier. Default: demo patient pt-001.
    """
    db = _get_notifier_db()

    # ── Gather medication name ────────────────────────────────────────────────
    meds = db.get_medications(patient_id, active_only=True)
    med  = next((m for m in meds if m["medication_id"] == medication_id), None)
    if med is None:
        return {
            "success": False,
            "message": f"Medication {medication_id} not found.",
        }
    drug_name = med["generic_name"]

    # ── Gather patient first name and timezone ────────────────────────────────
    import sqlite3
    with db._conn() as conn:
        row = conn.execute(
            "SELECT display_name FROM patient_profiles WHERE patient_id = ?",
            (patient_id,),
        ).fetchone()
    patient_name = row["display_name"] if row else "the patient"
    tz           = db._patient_tz(patient_id)
    local_time   = _local_time_str(scheduled_at_utc, tz)

    # ── Gather caregiver info ─────────────────────────────────────────────────
    caregiver = _get_caregiver(patient_id)
    if not caregiver:
        logger.warning(
            "send_caregiver_escalation: no caregiver configured for %s — "
            "falling back to console only.",
            patient_id,
        )
        caregiver = {
            "display_name": "Caregiver",
            "relationship": "caregiver",
            "contact_method": "console",
            "contact_value": "",
        }

    caregiver_name = caregiver.get("display_name", "Caregiver")
    relationship   = caregiver.get("relationship", "caregiver")

    # ── Build per-drug adherence pattern (privacy-preserving) ─────────────────
    recent_pattern = _build_recent_pattern(db, patient_id, medication_id, days=7)

    # ── Render and send ───────────────────────────────────────────────────────
    message = _render_escalation(
        caregiver_name=caregiver_name,
        relationship=relationship,
        patient_first_name=patient_name,
        drug_name=drug_name,
        scheduled_local=local_time,
        minutes_late=minutes_late,
        recent_pattern=recent_pattern,
    )

    channel: NotificationChannel = get_channel(
        caregiver.get("contact_method", "console"),
        caregiver.get("contact_value", ""),
    )

    result: NotificationResult = channel.send(
        recipient_display=caregiver_name,
        message=message,
        message_type=MessageType.ESCALATION,
        metadata={
            "patient_id": patient_id,
            "medication_id": medication_id,
            "minutes_late": minutes_late,
        },
    )

    _record_notification(
        patient_id=patient_id,
        message_type=MessageType.ESCALATION.value,
        recipient_display=caregiver_name,
        channel=result.channel_name,
        success=result.success,
        delivery_id=result.delivery_id,
        medication_id=medication_id,
    )

    logger.warning(
        "send_caregiver_escalation: patient=%s med=%s %d min late → %s (%s)",
        patient_id, medication_id, minutes_late,
        result.channel_name, "OK" if result.success else "FAILED",
    )

    return {
        "success": result.success,
        "channel": result.channel_name,
        "caregiver": caregiver_name,
        "drug_name": drug_name,
        "minutes_late": minutes_late,
        "scheduled_local": local_time,
        "delivery_id": result.delivery_id,
        "error": result.error,
        "message": (
            f"Escalation {'sent ✅' if result.success else 'FAILED ❌'} to "
            f"{caregiver_name} via {result.channel_name} — "
            f"{drug_name} was {minutes_late} min late."
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Tool: send_daily_adherence_summary
# ─────────────────────────────────────────────────────────────────────────────

def send_daily_adherence_summary(patient_id: str = _DEMO_PATIENT) -> dict:
    """
    Send an end-of-day medication adherence summary to the patient's caregiver.

    The summary uses counts only (taken / missed / pending) and does NOT
    list specific drug names, preserving the patient's privacy.

    Call this once per day, e.g. at 22:00 local time.  The Orchestrator
    is responsible for triggering this at the right time.

    Parameters
    ----------
    patient_id : str
        Patient identifier. Default: demo patient pt-001.
    """
    db = _get_notifier_db()

    summary = db.get_adherence_summary(patient_id, days=1)
    caregiver = _get_caregiver(patient_id)
    if not caregiver:
        caregiver = {
            "display_name": "Caregiver",
            "relationship": "caregiver",
            "contact_method": "console",
            "contact_value": "",
        }

    with db._conn() as conn:
        row = conn.execute(
            "SELECT display_name FROM patient_profiles WHERE patient_id = ?",
            (patient_id,),
        ).fetchone()
    patient_name   = row["display_name"] if row else "Patient"
    caregiver_name = caregiver.get("display_name", "Caregiver")
    today_str      = datetime.now().strftime("%A, %d %B %Y")

    message = _render_daily_summary(
        caregiver_name=caregiver_name,
        patient_first_name=patient_name,
        taken=summary["total_taken"],
        missed=summary["total_missed"],
        pending=summary["total_pending"],
        adherence_pct=summary["adherence_pct"],
        date_str=today_str,
    )

    channel = get_channel(
        caregiver.get("contact_method", "console"),
        caregiver.get("contact_value", ""),
    )
    result = channel.send(
        recipient_display=caregiver_name,
        message=message,
        message_type=MessageType.SUMMARY,
        metadata={"patient_id": patient_id},
    )

    _record_notification(
        patient_id=patient_id,
        message_type=MessageType.SUMMARY.value,
        recipient_display=caregiver_name,
        channel=result.channel_name,
        success=result.success,
        delivery_id=result.delivery_id,
    )

    return {
        "success": result.success,
        "channel": result.channel_name,
        "caregiver": caregiver_name,
        "adherence_pct": summary["adherence_pct"],
        "taken": summary["total_taken"],
        "missed": summary["total_missed"],
        "pending": summary["total_pending"],
        "message": (
            f"Daily summary sent to {caregiver_name}: "
            f"{summary['total_taken']} taken, {summary['total_missed']} missed, "
            f"{summary['adherence_pct']}% adherence."
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Tool: get_notification_log
# ─────────────────────────────────────────────────────────────────────────────

def get_notification_log(
    patient_id: str = _DEMO_PATIENT,
    limit: int = 10,
) -> dict:
    """
    Return the most recent notification records for a patient.

    Useful for the Orchestrator to confirm reminders were sent, check
    whether an escalation has already been dispatched, and audit the
    notification trail without querying the full JSONL file.

    Records include type (reminder / escalation / summary), channel,
    recipient alias, timestamp, and success flag.  The message body is
    intentionally NOT stored.

    Parameters
    ----------
    patient_id : str
        Patient identifier. Default: demo patient pt-001.
    limit : int
        Maximum number of records to return (most recent first). Default 10.
    """
    patient_records = [
        r for r in reversed(list(_notification_log))
        if r.get("patient_id") == patient_id
    ][:limit]

    return {
        "patient_id": patient_id,
        "count": len(patient_records),
        "records": patient_records,
        "total_escalations_this_session": len(_escalated_event_ids),
        "summary": (
            f"{len(patient_records)} notification record(s) found. "
            f"{len(_escalated_event_ids)} unique dose escalation(s) this session."
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# ADK Agent definition
# ─────────────────────────────────────────────────────────────────────────────

_SYSTEM_INSTRUCTION = """
You are the Notifier/Escalation Agent for MedGuard.

Your sole responsibilities:
  1. Send dose reminders to the patient at the scheduled time (or lead time).
  2. Detect missed doses that have exceeded the grace window and escalate to
     the caregiver with minimal, privacy-preserving information.
  3. Send end-of-day adherence summaries to the caregiver.
  4. Log and report recent notification history.

Workflow for each due dose:
  a. Receive "reminder due" signal from the Orchestrator.
  b. Call send_dose_reminder() — this notifies the patient.
  c. Wait for the patient to confirm via the Scheduler agent.
  d. If not confirmed after the grace window (default 30 min),
     call check_and_escalate() — this checks status and escalates if needed.
  e. Only escalate once per dose event (deduplication is automatic).

Privacy rules (strictly enforced — never violate these):
  - In caregiver escalations: include ONLY the missed drug name, time, and
    minutes overdue. Do NOT include dosage, other drug names, or conditions.
  - In daily summaries: use counts only (e.g. "3 taken, 1 missed").
    Do NOT list drug names in the summary.
  - Never include the patient's full name, patient ID, or medical record number
    in any outbound message — use first name only.

Do NOT provide medical advice.
Do NOT suggest what the patient should do about a missed dose medically.
Do NOT interpret symptoms or drug interactions (delegate to Interaction Checker).
Always recommend contacting a healthcare provider for clinical decisions.
""".strip()

notifier_agent = Agent(
    name="notifier_agent",
    model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
    description=(
        "Sends dose reminders to the patient on schedule. Escalates to the "
        "caregiver when a dose is unconfirmed past the grace window (default "
        "30 min). Privacy-preserving: caregiver alerts include only the missed "
        "drug name, time overdue, and per-drug adherence — never the full "
        "medication list or dosage."
    ),
    instruction=_SYSTEM_INSTRUCTION,
    tools=[
        send_dose_reminder,
        check_and_escalate,
        send_caregiver_escalation,
        send_daily_adherence_summary,
        get_notification_log,
    ],
)
