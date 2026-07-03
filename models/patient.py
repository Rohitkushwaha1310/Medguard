"""
Patient model.

Top-level aggregate that links a patient to their medications and caregiver.
No real PII is ever stored — all demo data is synthetic and clearly fictional.
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field

from .medication import Medication
from .caregiver import Caregiver


class MedicalCondition(BaseModel):
    """A diagnosed condition for display / context purposes only."""
    name: str = Field(..., description="Condition label (e.g. 'Hypertension')")
    icd10_placeholder: Optional[str] = Field(
        default=None,
        description=(
            "Fictional ICD-10 code placeholder for demo realism. "
            "NOT a real diagnostic code."
        ),
    )
    notes: Optional[str] = Field(
        default=None,
        description="Free-text context note",
    )


class Patient(BaseModel):
    """
    Core patient record.

    ⚠️  DEMO DATA NOTICE
    All patient data in MedGuard is entirely synthetic and fictional.
    No real patients, real prescriptions, or real medical histories
    are represented anywhere in this project.

    Fields
    ------
    patient_id : str
        Unique identifier (e.g. "pt-001").
    display_name : str
        Fictional first name used in agent messages.
    age : int
        Fictional age (18–120).
    conditions : List[MedicalCondition]
        Active diagnoses (fictional, for demo context only).
    medications : List[Medication]
        All active and inactive medication records.
    caregiver : Optional[Caregiver]
        Designated escalation contact (fictional).
    preferred_language : str
        BCP-47 language tag for agent responses (default: "en").
    timezone : str
        IANA timezone string used to localise scheduled dose times.
    """

    patient_id: str = Field(
        ...,
        pattern=r"^pt-\d{3,}$",
        description="Unique patient identifier, format: pt-NNN",
        examples=["pt-001"],
    )
    display_name: str = Field(
        ...,
        min_length=1,
        max_length=60,
        description=(
            "Fictional first name used by agents. "
            "Must NOT be a real person's name."
        ),
    )
    age: int = Field(
        ...,
        ge=18,
        le=120,
        description="Fictional age in years",
    )
    conditions: List[MedicalCondition] = Field(
        default_factory=list,
        description="Fictional active medical conditions",
    )
    medications: List[Medication] = Field(
        default_factory=list,
        description="All medication records for this patient",
    )
    caregiver: Optional[Caregiver] = Field(
        default=None,
        description="Designated escalation contact; may be None",
    )
    preferred_language: str = Field(
        default="en",
        pattern=r"^[a-z]{2,3}(-[A-Z]{2})?$",
        description="BCP-47 language tag (e.g. 'en', 'hi', 'ta-IN')",
    )
    timezone: str = Field(
        default="Asia/Kolkata",
        description="IANA timezone for localising dose reminders",
        examples=["Asia/Kolkata", "America/New_York", "Europe/London"],
    )

    @property
    def active_medications(self) -> List[Medication]:
        """Return only medications that are currently active."""
        return [m for m in self.medications if m.active]

    model_config = {"use_enum_values": True}
