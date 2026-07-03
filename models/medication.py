"""
Medication and DoseSchedule models.

Represents a single medication entry assigned to a patient, including
dosage details and the recurring schedule for the Scheduler agent.

No real medical prescriptions are encoded here — demo data is purely fictional.
"""

from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class FrequencyUnit(str, Enum):
    """Granularity options for a dosing frequency."""
    DAILY = "daily"
    WEEKLY = "weekly"
    AS_NEEDED = "as_needed"


class RouteOfAdministration(str, Enum):
    """Common administration routes (simplified for demo scope)."""
    ORAL = "oral"
    TOPICAL = "topical"
    INHALED = "inhaled"
    INJECTABLE = "injectable"


class DoseSchedule(BaseModel):
    """
    Recurring schedule for a single medication.

    Fields
    ------
    times_of_day : List[str]
        24-h clock strings (e.g. ["08:00", "20:00"]).  Validated to HH:MM.
    frequency : FrequencyUnit
        How often the schedule repeats.
    days_of_week : Optional[List[str]]
        Only used when frequency == "weekly".
        Values: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"].
    with_food : bool
        True if the medication must be taken with food.
    reminder_minutes_before : int
        How many minutes before the scheduled time to send a reminder.
    """

    times_of_day: List[str] = Field(
        ...,
        min_length=1,
        description="Scheduled dose times in HH:MM (24-h) format",
        examples=[["08:00", "20:00"]],
    )
    frequency: FrequencyUnit = Field(
        default=FrequencyUnit.DAILY,
        description="Repetition cadence",
    )
    days_of_week: Optional[List[str]] = Field(
        default=None,
        description="Active days when frequency == 'weekly'",
    )
    with_food: bool = Field(
        default=False,
        description="True if this medication must be taken with food",
    )
    reminder_minutes_before: int = Field(
        default=15,
        ge=0,
        le=120,
        description="Minutes before scheduled time to fire a reminder (0–120)",
    )

    @field_validator("times_of_day", mode="before")
    @classmethod
    def validate_times(cls, v: List[str]) -> List[str]:
        import re
        pattern = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
        for t in v:
            if not pattern.match(t):
                raise ValueError(
                    f"'{t}' is not a valid HH:MM time string (24-h format)"
                )
        return v

    model_config = {"use_enum_values": True}


class Medication(BaseModel):
    """
    A medication record assigned to a patient.

    Fields
    ------
    medication_id : str
        Unique identifier (e.g. "med-001").
    generic_name : str
        INN / generic drug name (used for interaction lookups).
    brand_name : Optional[str]
        Optional brand/trade name (display only).
    dosage_mg : float
        Dose strength in milligrams.
    route : RouteOfAdministration
        How the drug is administered.
    indication : str
        Brief reason for prescription (e.g. "type 2 diabetes management").
    schedule : DoseSchedule
        Embedded recurring schedule.
    active : bool
        False if the medication has been discontinued.
    prescriber_note : Optional[str]
        Free-text note from prescriber (fictional in demo).
    """

    medication_id: str = Field(
        ...,
        pattern=r"^med-\d{3,}$",
        description="Unique medication identifier, format: med-NNN",
        examples=["med-001"],
    )
    generic_name: str = Field(
        ...,
        min_length=1,
        max_length=100,
        description="INN generic name (used for MCP interaction lookups)",
    )
    brand_name: Optional[str] = Field(
        default=None,
        max_length=100,
        description="Optional trade/brand name for display",
    )
    dosage_mg: float = Field(
        ...,
        gt=0,
        description="Dose strength in milligrams (must be > 0)",
    )
    route: RouteOfAdministration = Field(
        default=RouteOfAdministration.ORAL,
        description="Route of administration",
    )
    indication: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Brief clinical reason for this medication",
    )
    schedule: DoseSchedule = Field(
        ...,
        description="Embedded recurring dose schedule",
    )
    active: bool = Field(
        default=True,
        description="False when the medication has been discontinued",
    )
    prescriber_note: Optional[str] = Field(
        default=None,
        description="Fictional prescriber free-text note",
    )

    model_config = {"use_enum_values": True}
