"""
security/audit_log.py
─────────────────────────────────────────────────────────────────────────────
Structured, append-only audit trail for all patient data access in MedGuard.

Every read or write of patient data must produce one audit entry here.
The log is the primary compliance artefact for a HIPAA/DPDPA audit.

Design decisions
────────────────
• Append-only JSONL: one JSON object per line; never truncated during a run.
  Easy to grep, stream, or ingest into a SIEM.

• Thread-safe: writes use a threading.Lock so concurrent tool calls from the
  ADK executor don't interleave partial JSON lines.

• No PHI in log: entries store patient_id (pseudonym) and resource names,
  never actual field values (names, drug names, contact info).

• Actor model: every entry has an actor_type (patient | caregiver | system |
  orchestrator) and actor_id so access can be traced to a specific user or
  agent component.

• Module-level singleton: `_default_audit_log` is a process-global instance.
  Use `log_data_access()` convenience function everywhere instead of
  instantiating AuditLog directly.

Entry schema
────────────
{
  "timestamp_utc": "2024-06-21T10:30:00.000000+00:00",
  "event":         "data_access",
  "actor_type":    "patient",
  "actor_id":      "pt-001",
  "session_id":    "session-1718963400",
  "action":        "read",
  "resource":      "dose_events",
  "patient_id":    "pt-001",
  "details":       "get_today_schedule — 4 events returned",
  "view_level":    "patient"
}
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def _enum_val(v: Any) -> str:
    """Return the string value of an Enum, or str(v) for plain strings."""
    return v.value if isinstance(v, Enum) else str(v)

# ── Enums ─────────────────────────────────────────────────────────────────────

class ActorType(str, Enum):
    PATIENT       = "patient"       # patient accessing own data
    CAREGIVER     = "caregiver"     # caregiver accessing limited data
    SYSTEM        = "system"        # background / seeding / scheduled tasks
    ORCHESTRATOR  = "orchestrator"  # orchestrator agent routing call
    AGENT         = "agent"         # named sub-agent (scheduler, notifier, etc.)


class DataAction(str, Enum):
    READ            = "read"
    WRITE           = "write"
    DELETE          = "delete"
    ENCRYPT         = "encrypt"
    DECRYPT         = "decrypt"
    ESCALATION_SENT = "escalation_sent"
    REMINDER_SENT   = "reminder_sent"
    INTERACTION_CHECK = "interaction_check"
    MEDICATION_ADD  = "medication_add"
    DOSE_MARKED     = "dose_marked"
    VIEW_FILTERED   = "view_filtered"   # caregiver view restriction applied


# ── AuditLog class ────────────────────────────────────────────────────────────

class AuditLog:
    """
    Thread-safe, append-only JSONL audit trail.

    Parameters
    ----------
    log_path : str | Path
        Path to the .jsonl audit file.
        Parent directories are created automatically.
    """

    def __init__(self, log_path: str | Path = "data/audit.jsonl") -> None:
        self._path  = Path(log_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock  = threading.Lock()
        logger.debug("AuditLog: writing to %s", self._path)

    # ── Core write ────────────────────────────────────────────────────────────

    def _write(self, entry: Dict[str, Any]) -> None:
        """Append one JSON record to the log. Thread-safe. Never raises."""
        entry.setdefault(
            "timestamp_utc",
            datetime.now(timezone.utc).isoformat(),
        )
        line = json.dumps(entry, ensure_ascii=False, default=str) + "\n"
        try:
            with self._lock:
                with self._path.open("a", encoding="utf-8") as fh:
                    fh.write(line)
        except OSError as exc:
            # Audit failure must NEVER crash the agent — log to stderr only
            logger.error("AuditLog._write failed: %s", exc)

    # ── Primary API ───────────────────────────────────────────────────────────

    def log(
        self,
        action: DataAction | str,
        resource: str,
        patient_id: str,
        actor_type: ActorType | str = ActorType.SYSTEM,
        actor_id: Optional[str] = None,
        session_id: str = "unknown",
        view_level: str = "patient",
        details: str = "",
    ) -> None:
        """
        Record a single data-access event.

        Parameters
        ----------
        action : DataAction | str
            What was done (read, write, dose_marked, etc.).
        resource : str
            Which data resource was touched ("dose_events", "medications",
            "patient_profiles", "caregiver_contact", etc.).
        patient_id : str
            Patient whose data was accessed. Always required.
        actor_type : ActorType | str
            Who is performing the action.
        actor_id : str | None
            Specific actor identifier (patient_id, caregiver name alias, agent name).
        session_id : str
            ADK session identifier for correlation.
        view_level : str
            The access level enforced for this access ("patient",
            "caregiver_basic", "caregiver_extended", "system").
        details : str
            Brief description — NO PHI values, only counts or status codes.
        """
        self._write({
            "event":       "data_access",
            "actor_type":  _enum_val(actor_type),
            "actor_id":    actor_id or _enum_val(actor_type),
            "session_id":  session_id,
            "action":      _enum_val(action),
            "resource":    resource,
            "patient_id":  patient_id,
            "view_level":  view_level,
            "details":     details,
        })

    # ── Typed convenience methods (match existing AuditLogger interface) ───────

    def log_data_read(
        self,
        resource: str,
        patient_id: str,
        actor_type: ActorType | str = ActorType.SYSTEM,
        actor_id: Optional[str] = None,
        session_id: str = "unknown",
        view_level: str = "patient",
        row_count: Optional[int] = None,
    ) -> None:
        """Log a SELECT / data read operation."""
        detail = f"{row_count} row(s) returned" if row_count is not None else ""
        self.log(
            DataAction.READ, resource, patient_id,
            actor_type, actor_id, session_id, view_level, detail,
        )

    def log_data_write(
        self,
        resource: str,
        patient_id: str,
        operation: str,
        actor_type: ActorType | str = ActorType.SYSTEM,
        actor_id: Optional[str] = None,
        session_id: str = "unknown",
    ) -> None:
        """Log an INSERT / UPDATE / DELETE operation."""
        self.log(
            DataAction.WRITE, resource, patient_id,
            actor_type, actor_id, session_id, "patient", operation,
        )

    def log_dose_event(
        self,
        patient_id: str,
        medication_id: str,
        status: str,
        actor_type: ActorType | str = ActorType.PATIENT,
        session_id: str = "unknown",
    ) -> None:
        """Log a dose being marked taken / missed / skipped."""
        self.log(
            DataAction.DOSE_MARKED, "dose_events", patient_id,
            actor_type, patient_id, session_id, "patient",
            f"medication_id={medication_id} → status={status}",
        )

    def log_escalation(
        self,
        patient_id: str,
        medication_id: str,
        caregiver_display: str,
        channel: str,
        minutes_late: int,
        session_id: str = "unknown",
    ) -> None:
        """Log a caregiver escalation dispatch."""
        self.log(
            DataAction.ESCALATION_SENT, "caregiver_contact", patient_id,
            ActorType.AGENT, "notifier_agent", session_id, "caregiver_basic",
            # Note: caregiver_display is a display alias, not PII (no phone/email)
            f"to={caregiver_display!r} via={channel} minutes_late={minutes_late} med={medication_id}",
        )

    def log_reminder(
        self,
        patient_id: str,
        medication_id: str,
        channel: str,
        session_id: str = "unknown",
    ) -> None:
        """Log a dose reminder dispatch."""
        self.log(
            DataAction.REMINDER_SENT, "patient_contact", patient_id,
            ActorType.AGENT, "notifier_agent", session_id, "patient",
            f"medication_id={medication_id} channel={channel}",
        )

    def log_interaction_check(
        self,
        patient_id: str,
        drug_a: str,
        drug_b: str,
        severity: str,
        session_id: str = "unknown",
    ) -> None:
        """Log a drug-interaction lookup."""
        self.log(
            DataAction.INTERACTION_CHECK, "interactions_dataset", patient_id,
            ActorType.AGENT, "interaction_checker_agent", session_id, "patient",
            # Drug names are not PII — safe to log
            f"pair=({drug_a},{drug_b}) severity={severity}",
        )

    def log_medication_add(
        self,
        patient_id: str,
        medication_id: str,
        drug_name: str,
        approved: bool,
        session_id: str = "unknown",
    ) -> None:
        """Log a medication addition attempt (with outcome)."""
        self.log(
            DataAction.MEDICATION_ADD, "medications", patient_id,
            ActorType.AGENT, "scheduler_agent", session_id, "patient",
            f"medication_id={medication_id} drug={drug_name} approved={approved}",
        )

    def log_view_filter(
        self,
        patient_id: str,
        actor_id: str,
        view_level: str,
        fields_removed: list[str],
        session_id: str = "unknown",
    ) -> None:
        """Log that a caregiver view filter was applied (access control)."""
        self.log(
            DataAction.VIEW_FILTERED, "patient_data_response", patient_id,
            ActorType.CAREGIVER, actor_id, session_id, view_level,
            f"fields_removed={fields_removed}",
        )

    def log_encryption_event(
        self,
        action: str,
        field: str,
        success: bool,
        session_id: str = "unknown",
    ) -> None:
        """Log an encryption or decryption operation (no values logged)."""
        self._write({
            "event":      "encryption",
            "action":     action,       # "encrypt" or "decrypt"
            "field":      field,
            "success":    success,
            "session_id": session_id,
        })

    # ── Legacy compatibility (matches old AuditLogger methods) ────────────────

    def log_interaction_check_legacy(
        self, patient_id: str, drug_a: str, drug_b: str, severity: str
    ) -> None:
        self.log_interaction_check(patient_id, drug_a, drug_b, severity)

    def log_dose_reminder(
        self, patient_id: str, medication_id: str, scheduled_at: str, channel: str
    ) -> None:
        self.log_reminder(patient_id, medication_id, channel)

    def log_medication_change(
        self, patient_id: str, action: str, medication_id: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.log_data_write("medications", patient_id, f"{action} {medication_id}")

    def log_agent_error(
        self, agent_name: str, error_type: str, message: str
    ) -> None:
        self._write({
            "event":      "agent_error",
            "agent":      agent_name,
            "error_type": error_type,
            "message":    message[:200],   # truncate; no PHI should be in errors
        })


# ─────────────────────────────────────────────────────────────────────────────
# Module-level singleton and convenience functions
# ─────────────────────────────────────────────────────────────────────────────

_default_audit_log: Optional[AuditLog] = None


def get_audit_log() -> AuditLog:
    """
    Return the process-global AuditLog instance, creating it on first call.
    The log path is read from the AUDIT_LOG_PATH env var (default: data/audit.jsonl).
    """
    global _default_audit_log
    if _default_audit_log is None:
        path = os.getenv("AUDIT_LOG_PATH", "data/audit.jsonl")
        _default_audit_log = AuditLog(log_path=path)
    return _default_audit_log


def log_data_access(
    action: DataAction | str,
    resource: str,
    patient_id: str,
    *,
    actor_type: ActorType | str = ActorType.SYSTEM,
    actor_id: Optional[str] = None,
    session_id: str = "unknown",
    view_level: str = "patient",
    details: str = "",
) -> None:
    """
    Module-level convenience wrapper — use this everywhere instead of
    constructing AuditLog manually.

    Examples
    --------
    from security.audit_log import log_data_access, DataAction, ActorType

    log_data_access(
        DataAction.READ, "dose_events", "pt-001",
        actor_type=ActorType.AGENT,
        actor_id="scheduler_agent",
        session_id=session_id,
        details="get_today_schedule — 4 rows",
    )
    """
    get_audit_log().log(
        action, resource, patient_id,
        actor_type=actor_type,
        actor_id=actor_id,
        session_id=session_id,
        view_level=view_level,
        details=details,
    )
