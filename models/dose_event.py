"""
DoseEvent model.

Records a single observed or expected dose instance — the core event
log consumed by the Notifier/Escalation agent to detect missed doses
and compute adherence statistics.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class DoseStatus(str, Enum):
    """Lifecycle states of a single scheduled dose."""
    PENDING    = "pending"      # Not yet due
    TAKEN      = "taken"        # Patient confirmed intake
    MISSED     = "missed"       # Window elapsed without confirmation
    SKIPPED    = "skipped"      # Patient intentionally skipped (with reason)
    ESCALATED  = "escalated"    # Missed + caregiver notified


class DoseEvent(BaseModel):
    """
    A single dose event for one medication.

    Fields
    ------
    event_id : str
        Unique event identifier (e.g. "evt-20240601-med001-0800").
    patient_id : str
        Links back to the Patient record.
    medication_id : str
        Links to the Medication record.
    scheduled_at : datetime
        When this dose was originally scheduled (UTC).
    taken_at : Optional[datetime]
        When the patient confirmed intake (UTC). None if not yet taken.
    status : DoseStatus
        Current lifecycle state of this dose event.
    notes : Optional[str]
        Patient or system notes (e.g. skip reason).
    escalation_sent_at : Optional[datetime]
        Timestamp when an escalation alert was dispatched (UTC).
    """

    event_id: str = Field(
        ...,
        description="Unique event identifier",
        examples=["evt-20240601-med-001-0800"],
    )
    patient_id: str = Field(
        ...,
        pattern=r"^pt-\d{3,}$",
        description="Patient identifier this event belongs to",
    )
    medication_id: str = Field(
        ...,
        pattern=r"^med-\d{3,}$",
        description="Medication identifier this event tracks",
    )
    scheduled_at: datetime = Field(
        ...,
        description="ISO-8601 UTC datetime when the dose was scheduled",
    )
    taken_at: Optional[datetime] = Field(
        default=None,
        description="ISO-8601 UTC datetime when intake was confirmed; None if pending",
    )
    status: DoseStatus = Field(
        default=DoseStatus.PENDING,
        description="Current lifecycle state",
    )
    notes: Optional[str] = Field(
        default=None,
        max_length=500,
        description="Free-text note (skip reason, patient comment, etc.)",
    )
    escalation_sent_at: Optional[datetime] = Field(
        default=None,
        description="UTC timestamp when caregiver escalation was sent; None if not escalated",
    )

    model_config = {"use_enum_values": True}
