"""
security/encryption.py
─────────────────────────────────────────────────────────────────────────────
Field-level encryption for MedGuard patient data at rest.

Algorithm: Fernet (AES-128-CBC + HMAC-SHA256) from the `cryptography` library.
Key source: ENCRYPTION_KEY environment variable — never hardcoded.

Design decisions
────────────────
• Field-level, not full-DB encryption: SQLite query predicates (WHERE clauses
  on medication_id, scheduled_at, status) must remain readable.  Only high-risk
  PII fields are encrypted: patient display_name and caregiver contact_value.
  Medical identifiers (medication_id, drug names) are pseudonymised by the
  database design and do not require encryption for the demo.

• Graceful degradation: if ENCRYPTION_KEY is unset, a WARNING is emitted and
  data is stored unencrypted.  This allows the demo to run without config but
  makes the security gap visible in the logs.  In production, treat a missing
  key as a fatal startup error.

• Fernet prefix: encrypted values are stored with the prefix "enc:" so
  decryption is idempotent and plaintext values can be detected (for migration).

• Key derivation: ENCRYPTION_KEY may be either a Fernet-encoded key (44 chars,
  base64url) or an arbitrary passphrase.  Passphrases are stretched via
  PBKDF2-HMAC-SHA256 using a fixed per-app salt.  For production, use a proper
  KMS and never use a passphrase.

• Key rotation: a future `rotate_key(old_key, new_key, db)` helper can decrypt
  with old_key and re-encrypt with new_key; the prefix makes this safe.

┌───────────────────────────────────────────────────────────────────────────┐
│  ENCRYPTED FIELDS                                                         │
│   patient_profiles.display_name   (patient's real first name)            │
│   caregiver.contact_value         (phone number or email — in JSON)      │
│   dose_events.notes               (free-text patient note — optional)    │
│                                                                           │
│  NOT ENCRYPTED (queried in SQL or needed for lookups)                     │
│   patient_id, medication_id, scheduled_at, status, generic_name          │
└───────────────────────────────────────────────────────────────────────────┘

Usage
─────
    from security.encryption import encrypt_field, decrypt_field

    # Writing to DB:
    display_name = encrypt_field("Asha")   # → "enc:gAAAAA..."

    # Reading from DB:
    name = decrypt_field(row["display_name"])  # → "Asha"

Key generation (run once, then put the output in .env):
    python -c "from security.encryption import generate_key; print(generate_key())"
"""

from __future__ import annotations

import base64
import logging
import os
from functools import lru_cache
from typing import Optional

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

_ENC_PREFIX        = "enc:"          # prefix on every encrypted value stored in DB
_ENV_KEY_VAR       = "ENCRYPTION_KEY"
# Fixed per-app PBKDF2 salt for passphrase stretching.
# In production: store this in a secrets manager, not in source code.
_PBKDF2_SALT       = b"medguard-v1-salt-2024"
_PBKDF2_ITERATIONS = 480_000        # NIST recommendation for SHA-256 (2023)


# ── Key management ────────────────────────────────────────────────────────────

def generate_key() -> str:
    """
    Generate a new Fernet key suitable for ENCRYPTION_KEY in .env.

    Run once and store the output securely:
        python -c "from security.encryption import generate_key; print(generate_key())"

    Never commit the key to version control.
    """
    from cryptography.fernet import Fernet
    return Fernet.generate_key().decode()


@lru_cache(maxsize=1)
def _get_fernet():
    """
    Return the Fernet instance for this process, or None if unavailable.

    Cached after first call — reading the env var and deriving the key is done
    once at startup.  Call _get_fernet.cache_clear() in tests to reset.

    SECURITY INVARIANT: the key is NEVER hardcoded here or anywhere in source.
    ───────────────────────────────────────────────────────
    The key flows in exclusively via the ENCRYPTION_KEY environment variable.
    In production this variable should be injected by a secrets manager
    (GCP Secret Manager, AWS Secrets Manager, HashiCorp Vault) at container
    startup, never via a committed .env file.

    Graceful-degradation design (demo) vs fatal-error (production):
    ───────────────────────────────────────────────────────
    When ENCRYPTION_KEY is absent, this function returns None and callers
    store data unencrypted with a WARNING in the logs.  This is intentional
    for the Kaggle demo (no key needed to run --demo mode).  In production,
    replace the `return None` with `raise RuntimeError(...)` so that a missing
    key is a hard startup failure rather than a silent data-exposure risk.
    """
    raw_key = os.getenv(_ENV_KEY_VAR, "").strip()

    if not raw_key:
        logger.warning(
            "⚠️  %s is not set — patient PII will be stored UNENCRYPTED. "
            "Set this variable in .env for production use. "
            "Generate a key with: python -c \"from security.encryption import "
            "generate_key; print(generate_key())\"",
            _ENV_KEY_VAR,
        )
        return None

    try:
        from cryptography.fernet import Fernet, InvalidToken

        # ── SWAP POINT ─────────────────────────────────────────────────────────
        # If integrating a KMS (AWS Secrets Manager, GCP Secret Manager,
        # HashiCorp Vault), fetch the key here instead of from os.environ.
        # ──────────────────────────────────────────────────────────────────────

        # Attempt to use raw_key directly as a Fernet key (44-char base64url)
        try:
            fernet = Fernet(raw_key.encode())
            # Verify it works by doing a round-trip on a tiny value
            fernet.decrypt(fernet.encrypt(b"ping"))
            logger.info("Encryption: Fernet key loaded from %s.", _ENV_KEY_VAR)
            return fernet
        except Exception:
            pass  # Not a valid Fernet key → treat as passphrase

        # Derive a Fernet key from the passphrase via PBKDF2
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=_PBKDF2_SALT,
            iterations=_PBKDF2_ITERATIONS,
        )
        derived = base64.urlsafe_b64encode(kdf.derive(raw_key.encode()))
        fernet = Fernet(derived)
        logger.info(
            "Encryption: Fernet key DERIVED from passphrase in %s "
            "(use generate_key() for production).",
            _ENV_KEY_VAR,
        )
        return fernet

    except ImportError:
        logger.error(
            "cryptography package not installed — run: pip install cryptography. "
            "Patient PII will be stored UNENCRYPTED."
        )
        return None
    except Exception as exc:
        logger.error("Encryption init failed (%s) — data will be UNENCRYPTED.", exc)
        return None


# ── Core API ──────────────────────────────────────────────────────────────────

def encrypt_field(value: Optional[str]) -> Optional[str]:
    """
    Encrypt a string field for storage in the database.

    Returns the original value unchanged if:
    - value is None or empty
    - value is already encrypted (has _ENC_PREFIX)
    - ENCRYPTION_KEY is not configured (logs a warning once)

    Parameters
    ----------
    value : str | None
        Plaintext value to encrypt (e.g. "Asha", "+91-XXXXXXXXXX").

    Returns
    -------
    str | None
        "enc:<base64-ciphertext>" suitable for storing in SQLite, or the
        original value if encryption is unavailable.
    """
    if not value:
        return value
    if value.startswith(_ENC_PREFIX):
        return value   # already encrypted — idempotent

    fernet = _get_fernet()
    if fernet is None:
        return value   # degraded mode: store plaintext (warning already logged)

    ciphertext = fernet.encrypt(value.encode("utf-8"))
    return _ENC_PREFIX + ciphertext.decode("ascii")


def decrypt_field(value: Optional[str]) -> Optional[str]:
    """
    Decrypt a field value read from the database.

    Returns the original value unchanged if:
    - value is None or empty
    - value does NOT have the _ENC_PREFIX (already plaintext / never encrypted)
    - decryption fails (logs an error; returns "**DECRYPTION_ERROR**")

    Parameters
    ----------
    value : str | None
        Raw value from the database column.

    Returns
    -------
    str | None
        Decrypted plaintext, or the original value if not encrypted.
    """
    if not value:
        return value
    if not value.startswith(_ENC_PREFIX):
        return value   # plaintext — return as-is (backward compatible)

    fernet = _get_fernet()
    if fernet is None:
        # We can't decrypt — return a redacted placeholder rather than crashing
        logger.error(
            "decrypt_field: ENCRYPTION_KEY missing but value is encrypted. "
            "Set %s to decrypt stored data.",
            _ENV_KEY_VAR,
        )
        return "**DECRYPTION_ERROR**"

    try:
        from cryptography.fernet import InvalidToken
        ciphertext = value[len(_ENC_PREFIX):].encode("ascii")
        return fernet.decrypt(ciphertext).decode("utf-8")
    except Exception as exc:
        logger.error("decrypt_field: decryption failed — %s", exc)
        return "**DECRYPTION_ERROR**"


def is_encrypted(value: Optional[str]) -> bool:
    """Return True if value carries the encryption prefix."""
    return bool(value and value.startswith(_ENC_PREFIX))


def encryption_available() -> bool:
    """Return True if a valid encryption key is loaded and ready."""
    return _get_fernet() is not None


def encryption_status() -> dict:
    """
    Return a dict describing the current encryption configuration.
    Safe to include in health-check output — never exposes key material.
    """
    available = encryption_available()
    key_set   = bool(os.getenv(_ENV_KEY_VAR, "").strip())
    return {
        "encryption_available": available,
        "key_configured": key_set,
        "algorithm": "AES-128-CBC + HMAC-SHA256 (Fernet)" if available else "none",
        "encrypted_fields": [
            "patient_profiles.display_name",
            "caregiver.contact_value",
            "dose_events.notes",
        ],
        "warning": (
            None if available
            else f"Set {_ENV_KEY_VAR} in .env to enable encryption."
        ),
    }
