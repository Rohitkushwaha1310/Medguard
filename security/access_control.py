"""
security/access_control.py
─────────────────────────────────────────────────────────────────────────────
Patient vs. caregiver view separation for MedGuard.

View levels
────────────
  PATIENT            — full access to own data (all fields, all tools)
  CAREGIVER_BASIC    — escalation alerts only; no medical data
  CAREGIVER_EXTENDED — schedule view granted explicitly; no dosage details
  SYSTEM             — internal agent-to-agent calls; full but always audited

The `AccessContext` dataclass travels with every data request so every layer
(orchestrator, sub-agents, schedule_db) can enforce the same rules without
repeated argument plumbing.

The `apply_view_filter(data, context)` function is the single enforcement
point: call it before returning data to any non-patient actor.

Design decisions
────────────────
• Whitelist, not blacklist: each ViewLevel explicitly lists the fields it
  MAY receive; anything not listed is stripped.  Adding a new field to the DB
  requires an explicit decision about which view levels should see it.

• Immutable default: `AccessContext` is a dataclass with `frozen=False` so the
  orchestrator can update session context, but view_level is set at session
  start and should only be elevated with explicit grant.

• Explicit grant mechanism: `grant_extended_access(context, reason)` returns a
  NEW context with CAREGIVER_EXTENDED — the old context is unchanged.  The
  reason is written to the audit log.

• Caregiver sees counts, not names: the CAREGIVER_BASIC filter converts
  medication lists to `{"medication_count": N}` — never lists drug names.

┌───────────────────────────────────────────────────────────────────────────┐
│  FIELD VISIBILITY TABLE                                                   │
│                                                                           │
│  Field                    PATIENT  CGVR_BASIC  CGVR_EXT  SYSTEM          │
│  ─────────────────────── ──────── ─────────── ───────── ──────           │
│  patient_id              ✅       ❌           ❌        ✅               │
│  display_name            ✅       ❌           ❌        ✅               │
│  generic_name            ✅       ✅ (missed)  ✅        ✅               │
│  dosage_mg               ✅       ❌           ❌        ✅               │
│  indication              ✅       ❌           ❌        ✅               │
│  scheduled_at            ✅       ✅ (missed)  ✅        ✅               │
│  status                  ✅       ✅ (missed)  ✅        ✅               │
│  taken_at                ✅       ❌           ❌        ✅               │
│  notes                   ✅       ❌           ❌        ✅               │
│  escalation_sent_at      ✅       ✅           ✅        ✅               │
│  adherence_pct           ✅       ✅           ✅        ✅               │
│  by_medication (list)    ✅       ❌ (→ count) ✅        ✅               │
│  medication_id           ✅       ❌           ✅        ✅               │
│  prescriber_note         ✅       ❌           ❌        ✅               │
└───────────────────────────────────────────────────────────────────────────┘
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ── ViewLevel enum ────────────────────────────────────────────────────────────

class ViewLevel(str, Enum):
    PATIENT            = "patient"
    CAREGIVER_BASIC    = "caregiver_basic"
    CAREGIVER_EXTENDED = "caregiver_extended"
    SYSTEM             = "system"


# ── AccessContext dataclass ───────────────────────────────────────────────────

@dataclass
class AccessContext:
    """
    Carries identity and permission information for one access request.

    Set once at session start by the orchestrator and passed to all sub-agents.
    For the demo, this lives in the orchestrator's session state dict.

    Parameters
    ----------
    actor_type : str
        "patient" | "caregiver" | "system" | "agent"
    actor_id : str
        patient_id, caregiver alias, or agent name
    patient_id : str
        The patient whose data is being accessed (always required)
    session_id : str
        ADK session identifier (for correlation with audit log)
    view_level : ViewLevel
        Enforced data-visibility level for this actor
    granted_by : str | None
        If view_level was elevated, who granted it and why
    """
    actor_type:  str
    actor_id:    str
    patient_id:  str
    session_id:  str = "unknown"
    view_level:  ViewLevel = ViewLevel.PATIENT
    granted_by:  Optional[str] = None

    # Cached allow-list for this view level (populated lazily)
    _allowed_fields: Optional[frozenset] = field(
        default=None, init=False, repr=False, compare=False
    )


# ── Default contexts ──────────────────────────────────────────────────────────

def patient_context(patient_id: str, session_id: str = "unknown") -> AccessContext:
    """Convenience constructor for a patient accessing their own data."""
    return AccessContext(
        actor_type="patient",
        actor_id=patient_id,
        patient_id=patient_id,
        session_id=session_id,
        view_level=ViewLevel.PATIENT,
    )


def caregiver_context(
    caregiver_id: str,
    patient_id: str,
    session_id: str = "unknown",
) -> AccessContext:
    """Convenience constructor for a caregiver (basic view by default)."""
    return AccessContext(
        actor_type="caregiver",
        actor_id=caregiver_id,
        patient_id=patient_id,
        session_id=session_id,
        view_level=ViewLevel.CAREGIVER_BASIC,
    )


def system_context(patient_id: str, session_id: str = "unknown") -> AccessContext:
    """Context for internal agent-to-agent calls (full access, always audited)."""
    return AccessContext(
        actor_type="system",
        actor_id="system",
        patient_id=patient_id,
        session_id=session_id,
        view_level=ViewLevel.SYSTEM,
    )


# ── Grant mechanism ───────────────────────────────────────────────────────────

def grant_extended_access(
    context: AccessContext,
    reason: str,
    granted_by: str = "orchestrator",
) -> AccessContext:
    """
    Return a new AccessContext with CAREGIVER_EXTENDED view level.

    The original context is not modified (immutable grant pattern).
    The grant reason is written to the audit log for accountability.

    Raises ValueError if the caller is not a caregiver (patients already have
    full access; system contexts don't use this mechanism).
    """
    if context.actor_type not in ("caregiver",):
        raise ValueError(
            f"grant_extended_access: only caregivers can be elevated; "
            f"got actor_type={context.actor_type!r}"
        )
    if not reason:
        raise ValueError("A non-empty reason is required to grant extended access.")

    from security.audit_log import log_data_access, DataAction, ActorType
    log_data_access(
        DataAction.VIEW_FILTERED,
        "access_grant",
        context.patient_id,
        actor_type=ActorType.ORCHESTRATOR,
        actor_id=granted_by,
        session_id=context.session_id,
        view_level=ViewLevel.CAREGIVER_EXTENDED.value,
        details=f"Extended access granted to {context.actor_id!r}: {reason[:120]}",
    )
    logger.info(
        "access_control: extended view granted to %s for patient %s — %s",
        context.actor_id, context.patient_id, reason,
    )
    return AccessContext(
        actor_type=context.actor_type,
        actor_id=context.actor_id,
        patient_id=context.patient_id,
        session_id=context.session_id,
        view_level=ViewLevel.CAREGIVER_EXTENDED,
        granted_by=f"{granted_by}: {reason}",
    )


# ── Field allow-lists per view level ─────────────────────────────────────────
# Whitelist model: only listed fields pass through apply_view_filter().

_PATIENT_ALLOWED = frozenset([
    # All fields — patient sees their full own data
    "patient_id", "display_name", "timezone",
    "medication_id", "generic_name", "brand_name",
    "dosage_mg", "route", "indication", "prescriber_note",
    "times_of_day", "frequency", "with_food", "active",
    "reminder_minutes_before", "created_at",
    "event_id", "scheduled_at", "scheduled_local",
    "taken_at", "taken_local", "status", "status_emoji",
    "notes", "escalation_sent_at",
    "adherence_pct", "total_scheduled", "total_taken",
    "total_missed", "total_pending", "period_days",
    "by_medication", "medication_count",
    "supply_days", "doses_per_day", "last_refill_date",
    "days_remaining", "estimated_empty_date",
    "refill_soon", "refill_urgent",
    "minutes_until_due", "overdue",
    "reminder_at_utc", "reminder_local",
    "minutes_until_reminder", "reminder_minutes_before",
    "message", "success", "summary", "warnings",
])

_CAREGIVER_BASIC_ALLOWED = frozenset([
    # Escalation-only: drug name + timing of the MISSED dose + adherence counts
    "generic_name",          # the missed drug (one, not full list)
    "scheduled_at",
    "scheduled_local",
    "status",
    "status_emoji",
    "escalation_sent_at",
    "adherence_pct",         # aggregate % (no drug names)
    "total_taken",
    "total_missed",
    "total_pending",
    "period_days",
    "medication_count",      # COUNT only — never the list itself
    "message",               # pre-screened message text from notifier
    "success",
])

_CAREGIVER_EXTENDED_ALLOWED = frozenset([
    # Broader view granted explicitly: schedule visible, no dosage/notes
    "generic_name", "brand_name",
    "medication_id",
    "times_of_day", "frequency", "with_food",
    "scheduled_at", "scheduled_local",
    "taken_at", "taken_local",
    "status", "status_emoji",
    "escalation_sent_at",
    "adherence_pct", "total_taken", "total_missed", "total_pending",
    "period_days", "by_medication", "medication_count",
    "days_remaining", "estimated_empty_date",
    "refill_soon", "refill_urgent",
    "message", "success",
    # Explicitly NOT included even at extended level:
    # dosage_mg, indication, prescriber_note, notes, display_name
])

_VIEW_ALLOWED: Dict[ViewLevel, frozenset] = {
    ViewLevel.PATIENT:            _PATIENT_ALLOWED,
    ViewLevel.CAREGIVER_BASIC:    _CAREGIVER_BASIC_ALLOWED,
    ViewLevel.CAREGIVER_EXTENDED: _CAREGIVER_EXTENDED_ALLOWED,
    ViewLevel.SYSTEM:             frozenset(),   # empty = no filter (full access)
}


# ── Core filter function ──────────────────────────────────────────────────────

def apply_view_filter(
    data: Any,
    context: AccessContext,
    resource: str = "unknown",
) -> Any:
    """
    Recursively filter `data` so only fields allowed for `context.view_level`
    are returned.  Logs every field removal to the audit trail.

    Handles:
    - dict         → filter keys
    - list of dict → filter each element
    - primitive    → return unchanged

    For CAREGIVER_BASIC: medication lists are replaced with
    {"medication_count": N} to avoid leaking drug names.

    For SYSTEM: no filtering applied (full access, but always audited).

    Parameters
    ----------
    data : Any
        The response data to filter.
    context : AccessContext
        Who is receiving this data and at what view level.
    resource : str
        Human-readable resource name for the audit log.
    """
    if context.view_level == ViewLevel.SYSTEM:
        return data   # system calls bypass the filter (still audited externally)

    if context.view_level == ViewLevel.PATIENT:
        return data   # patients see their own data in full

    allowed = _VIEW_ALLOWED.get(context.view_level, frozenset())

    if isinstance(data, list):
        return [apply_view_filter(item, context, resource) for item in data]

    if not isinstance(data, dict):
        return data   # primitives pass through unchanged

    filtered: Dict[str, Any] = {}
    removed: List[str] = []

    for k, v in data.items():
        if k in allowed:
            # Recurse into nested dicts/lists
            if isinstance(v, (dict, list)):
                filtered[k] = apply_view_filter(v, context, resource)
            else:
                filtered[k] = v
        else:
            removed.append(k)

    # Special case: replace medication list with a count for CAREGIVER_BASIC
    if (
        context.view_level == ViewLevel.CAREGIVER_BASIC
        and "by_medication" in data
        and "medication_count" not in data
    ):
        med_list = data["by_medication"]
        if isinstance(med_list, list):
            filtered["medication_count"] = len(med_list)
            removed.append("by_medication")   # already counted above, log once

    if removed:
        logger.debug(
            "apply_view_filter [%s]: removed %d field(s) for %s/%s — %s",
            context.view_level, len(removed), context.actor_type,
            context.actor_id, removed,
        )
        # Audit only when fields are actually stripped (not for empty dicts)
        from security.audit_log import get_audit_log
        get_audit_log().log_view_filter(
            patient_id=context.patient_id,
            actor_id=context.actor_id,
            view_level=context.view_level.value,
            fields_removed=removed,
            session_id=context.session_id,
        )

    return filtered


# ── check_access (gate function) ──────────────────────────────────────────────

def check_access(
    context: AccessContext,
    resource: str,
    action: str,
) -> bool:
    """
    Return True if this context is allowed to perform `action` on `resource`.

    This is a coarse-grained gate:
    - PATIENT: always allowed to read/write own resources
    - CAREGIVER_BASIC: only allowed to read escalation + adherence summary
    - CAREGIVER_EXTENDED: allowed to read schedule (no writes)
    - SYSTEM: always allowed (audited separately)

    Raises PermissionError if access is denied (caller should catch and return
    an appropriate error response to the user — never crash the agent).
    """
    vl = context.view_level

    # System and patient have full access
    if vl in (ViewLevel.SYSTEM, ViewLevel.PATIENT):
        return True

    # Caregivers can never write patient data
    if action in ("write", "delete", "medication_add"):
        raise PermissionError(
            f"Access denied: caregiver actor {context.actor_id!r} attempted "
            f"'{action}' on '{resource}'. Caregivers have read-only access."
        )

    # CAREGIVER_BASIC: only escalation and aggregate adherence
    if vl == ViewLevel.CAREGIVER_BASIC:
        allowed_resources = {
            "escalation", "caregiver_contact", "notification_log",
            "adherence_summary_aggregate",   # counts only, no drug names
        }
        if resource not in allowed_resources:
            raise PermissionError(
                f"Access denied: basic caregiver view cannot access '{resource}'. "
                f"Grant extended access explicitly if needed."
            )

    # CAREGIVER_EXTENDED: can read schedule and adherence, still not write
    # (no further restriction needed beyond the write check above)

    return True
