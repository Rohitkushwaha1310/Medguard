"""
Input sanitisation utilities for MedGuard.

Validates and cleans user/agent inputs before they reach the LLM or
are persisted to storage. Prevents prompt injection via malformed
drug names and strips any accidental PII patterns.

NOTE: This is a defensive-programming layer, not a security perimeter.
"""

from __future__ import annotations

import re
from typing import Optional


# ── Allowlist patterns ────────────────────────────────────────────────────────

# Drug names: letters, digits, hyphens, spaces only (covers generic + brand names)
_DRUG_NAME_RE = re.compile(r"^[a-zA-Z0-9\-\s]{1,100}$")

# Very rough PII patterns to strip (for demo; not production-grade)
_EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
_PHONE_RE = re.compile(r"\b(\+?\d[\d\s\-().]{7,}\d)\b")
_AADHAAR_RE = re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")  # Indian Aadhaar-like


def sanitize_drug_name(name: str) -> str:
    """
    Validate and normalise a drug name string.

    - Strips surrounding whitespace.
    - Lowercases for consistent MCP lookups.
    - Rejects names with characters outside the allowlist.

    Parameters
    ----------
    name : str
        Raw drug name from user input or agent tool call.

    Returns
    -------
    str
        Cleaned, lowercase drug name.

    Raises
    ------
    ValueError
        If the name contains disallowed characters or exceeds length limits.
    """
    cleaned = name.strip().lower()
    if not _DRUG_NAME_RE.match(cleaned):
        raise ValueError(
            f"Drug name '{name}' contains invalid characters. "
            "Only letters, digits, hyphens, and spaces are allowed."
        )
    return cleaned


def sanitize_patient_input(text: str) -> str:
    """
    Strip obvious PII patterns from free-text patient input before
    forwarding to the LLM.

    Replaces matched patterns with redaction placeholders.

    Parameters
    ----------
    text : str
        Raw input string from the patient/user.

    Returns
    -------
    str
        Sanitised string with PII placeholders.
    """
    text = _EMAIL_RE.sub("[EMAIL REDACTED]", text)
    text = _PHONE_RE.sub("[PHONE REDACTED]", text)
    text = _AADHAAR_RE.sub("[ID REDACTED]", text)
    return text


def validate_patient_id(patient_id: str) -> bool:
    """Return True if the patient_id matches the expected format (pt-NNN)."""
    return bool(re.fullmatch(r"pt-\d{3,}", patient_id))


def validate_medication_id(medication_id: str) -> bool:
    """Return True if the medication_id matches the expected format (med-NNN)."""
    return bool(re.fullmatch(r"med-\d{3,}", medication_id))
