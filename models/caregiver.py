"""
Caregiver model.

Represents a person (family member, nurse) designated to receive
escalation alerts when a patient misses a dose.

All fields are fictional / synthetic in demo data; no real PII is stored.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class ContactMethod(str, Enum):
    """Supported notification channels for the Notifier agent."""
    WEBHOOK = "webhook"     # POST to a URL (Slack, Teams, custom)
    CONSOLE = "console"     # stdout — default for demo / offline mode
    SMS_SIM = "sms_sim"     # simulated SMS (prints to console with SMS framing)


class Caregiver(BaseModel):
    """
    A caregiver linked to a patient.

    Fields
    ------
    caregiver_id : str
        Unique identifier (e.g. "cg-001").
    display_name : str
        How the caregiver prefers to be addressed in messages.
    relationship : str
        Relationship to patient (e.g. "daughter", "home nurse").
    contact_method : ContactMethod
        Primary channel used by the Notifier agent.
    contact_value : str
        Value for the contact method:
          - webhook  → full URL
          - console  → ignored (can be empty string)
          - sms_sim  → simulated phone number string
    notes : Optional[str]
        Free-text notes visible only to the system (never sent to LLM).
    """

    caregiver_id: str = Field(
        ...,
        pattern=r"^cg-\d{3,}$",
        description="Unique caregiver identifier, format: cg-NNN",
        examples=["cg-001"],
    )
    display_name: str = Field(
        ...,
        min_length=1,
        max_length=80,
        description="Display name used in escalation messages",
    )
    relationship: str = Field(
        ...,
        min_length=1,
        max_length=50,
        description="Relationship to the patient",
        examples=["daughter", "home nurse", "spouse"],
    )
    contact_method: ContactMethod = Field(
        default=ContactMethod.CONSOLE,
        description="How the Notifier agent reaches this caregiver",
    )
    contact_value: str = Field(
        default="",
        description=(
            "URL (webhook), simulated phone number (sms_sim), "
            "or empty string (console)"
        ),
    )
    notes: Optional[str] = Field(
        default=None,
        description="Internal notes; never forwarded to the LLM",
    )

    @field_validator("contact_value")
    @classmethod
    def validate_contact_value(cls, v: str, info) -> str:
        """Ensure a URL is provided when contact_method is 'webhook'."""
        # Access sibling field via info.data (populated before this validator)
        method = info.data.get("contact_method")
        if method == ContactMethod.WEBHOOK and not v.startswith("http"):
            raise ValueError(
                "contact_value must be a valid URL when contact_method is 'webhook'"
            )
        return v

    model_config = {"use_enum_values": True}
