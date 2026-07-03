"""
security/__init__.py
MedGuard security utilities.

Public exports:
    Encryption:     encrypt_field, decrypt_field, encryption_status
    Audit:          AuditLog, log_data_access, DataAction, ActorType, get_audit_log
    Access control: ViewLevel, AccessContext, apply_view_filter, check_access,
                    patient_context, caregiver_context, system_context,
                    grant_extended_access
    Input safety:   sanitize_drug_name, sanitize_patient_input
"""

from .encryption import encrypt_field, decrypt_field, encryption_status, encryption_available
from .audit_log import (
    AuditLog, log_data_access, DataAction, ActorType, get_audit_log
)
from .access_control import (
    ViewLevel, AccessContext,
    apply_view_filter, check_access,
    patient_context, caregiver_context, system_context,
    grant_extended_access,
)
from .input_sanitizer import sanitize_drug_name, sanitize_patient_input

# AuditLogger is an alias kept for backward compatibility
AuditLogger = AuditLog

__all__ = [
    # Encryption
    "encrypt_field", "decrypt_field", "encryption_status", "encryption_available",
    # Audit
    "AuditLog", "AuditLogger", "log_data_access", "DataAction", "ActorType", "get_audit_log",
    # Access control
    "ViewLevel", "AccessContext",
    "apply_view_filter", "check_access",
    "patient_context", "caregiver_context", "system_context",
    "grant_extended_access",
    # Input safety
    "sanitize_drug_name", "sanitize_patient_input",
]
