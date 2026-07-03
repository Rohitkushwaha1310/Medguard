"""
Append-only JSONL audit logger for MedGuard.

Every agent action that touches patient data or sends a notification
is logged here. The file is never truncated during a run.

Log entries are structured JSON objects — easy to parse and verify
post-demo. No PII is written to the audit log (patient_id only).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class AuditLogger:
    """
    Append-only JSONL audit trail writer.

    Parameters
    ----------
    log_path : str | Path
        Path to the .jsonl audit log file.
        Created (with parent dirs) if it does not exist.
    """

    def __init__(self, log_path: str | Path = "data/audit.jsonl") -> None:
        self._path = Path(log_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def _write(self, entry: Dict[str, Any]) -> None:
        """Append a single JSON record to the log file."""
        entry["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        try:
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError as exc:
            # Never let audit failure crash the agent
            logger.error("AuditLogger write failed: %s", exc)

    # ── Public log methods ─────────────────────────────────────────────────

    def log_interaction_check(
        self,
        patient_id: str,
        drug_a: str,
        drug_b: str,
        severity: str,
    ) -> None:
        """Log a drug-interaction lookup result."""
        self._write(
            {
                "event": "interaction_check",
                "patient_id": patient_id,
                "drug_a": drug_a,
                "drug_b": drug_b,
                "severity": severity,
            }
        )

    def log_dose_reminder(
        self,
        patient_id: str,
        medication_id: str,
        scheduled_at: str,
        channel: str,
    ) -> None:
        """Log a reminder notification dispatch."""
        self._write(
            {
                "event": "dose_reminder",
                "patient_id": patient_id,
                "medication_id": medication_id,
                "scheduled_at": scheduled_at,
                "channel": channel,
            }
        )

    def log_escalation(
        self,
        patient_id: str,
        medication_id: str,
        caregiver_id: Optional[str],
        channel: str,
    ) -> None:
        """Log a missed-dose escalation to caregiver."""
        self._write(
            {
                "event": "escalation",
                "patient_id": patient_id,
                "medication_id": medication_id,
                "caregiver_id": caregiver_id,
                "channel": channel,
            }
        )

    def log_medication_change(
        self,
        patient_id: str,
        action: str,
        medication_id: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Log a schedule add / update / delete operation."""
        self._write(
            {
                "event": "medication_change",
                "patient_id": patient_id,
                "action": action,
                "medication_id": medication_id,
                "details": details or {},
            }
        )

    def log_agent_error(
        self,
        agent_name: str,
        error_type: str,
        message: str,
    ) -> None:
        """Log an agent-level error without crashing the run."""
        self._write(
            {
                "event": "agent_error",
                "agent": agent_name,
                "error_type": error_type,
                "message": message,
            }
        )
