"""
tests/test_security.py
───────────────────────
Security module tests.

Covered:
  TestEncryption          — encrypt/decrypt round-trip, prefix, idempotency,
                            missing key degradation, key generation
  TestAuditLog            — write, typed methods, thread safety, no PHI
  TestAccessControl       — ViewLevel enum, apply_view_filter field stripping,
                            caregiver → count transformation, grant mechanism,
                            check_access permission gates
  TestScheduleDBSecurity  — display_name encrypted at rest,
                            notes encrypted at rest / decrypted on read,
                            audit entries created for each DB operation
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

_PROJECT_ROOT = Path(__file__).parent.parent
_DEMO_JSON    = _PROJECT_ROOT / "data" / "demo_patients.json"
_DEMO_PATIENT = "pt-001"


# ─────────────────────────────────────────────────────────────────────────────
# TestEncryption
# ─────────────────────────────────────────────────────────────────────────────

class TestEncryption:
    @pytest.fixture(autouse=True)
    def fresh_fernet(self, monkeypatch):
        """Each test gets a fresh key (no cache contamination)."""
        from security import encryption as enc
        enc._get_fernet.cache_clear()
        yield
        enc._get_fernet.cache_clear()

    def _set_key(self, monkeypatch):
        from security.encryption import generate_key
        monkeypatch.setenv("ENCRYPTION_KEY", generate_key())
        from security import encryption as enc
        enc._get_fernet.cache_clear()

    # ── Core round-trip ──────────────────────────────────────────────────────

    def test_round_trip_string(self, monkeypatch):
        self._set_key(monkeypatch)
        from security.encryption import encrypt_field, decrypt_field
        plain = "Asha"
        assert decrypt_field(encrypt_field(plain)) == plain

    def test_round_trip_unicode(self, monkeypatch):
        self._set_key(monkeypatch)
        from security.encryption import encrypt_field, decrypt_field
        plain = "Priya (বাংলা)"
        assert decrypt_field(encrypt_field(plain)) == plain

    def test_round_trip_phone_number(self, monkeypatch):
        self._set_key(monkeypatch)
        from security.encryption import encrypt_field, decrypt_field
        plain = "+91-98765-43210"
        assert decrypt_field(encrypt_field(plain)) == plain

    # ── Prefix / format ──────────────────────────────────────────────────────

    def test_encrypted_value_has_enc_prefix(self, monkeypatch):
        self._set_key(monkeypatch)
        from security.encryption import encrypt_field
        result = encrypt_field("test")
        assert result.startswith("enc:")

    def test_plaintext_does_not_get_enc_prefix_without_key(self, monkeypatch):
        monkeypatch.setenv("ENCRYPTION_KEY", "")
        from security.encryption import encrypt_field
        result = encrypt_field("test")
        assert not result.startswith("enc:")
        assert result == "test"   # degraded mode: passthrough

    def test_decrypt_plaintext_returns_plaintext(self, monkeypatch):
        """decrypt_field on a non-encrypted value must return it unchanged."""
        self._set_key(monkeypatch)
        from security.encryption import decrypt_field
        assert decrypt_field("plaintext") == "plaintext"

    def test_encrypt_none_returns_none(self, monkeypatch):
        self._set_key(monkeypatch)
        from security.encryption import encrypt_field
        assert encrypt_field(None) is None

    def test_decrypt_none_returns_none(self, monkeypatch):
        self._set_key(monkeypatch)
        from security.encryption import decrypt_field
        assert decrypt_field(None) is None

    # ── Idempotency ──────────────────────────────────────────────────────────

    def test_encrypt_already_encrypted_is_idempotent(self, monkeypatch):
        self._set_key(monkeypatch)
        from security.encryption import encrypt_field, decrypt_field
        once = encrypt_field("Asha")
        twice = encrypt_field(once)   # should not double-encrypt
        assert decrypt_field(twice) == "Asha"

    # ── is_encrypted / encryption_available ──────────────────────────────────

    def test_is_encrypted_true_for_enc_prefix(self, monkeypatch):
        self._set_key(monkeypatch)
        from security.encryption import encrypt_field, is_encrypted
        assert is_encrypted(encrypt_field("test")) is True

    def test_is_encrypted_false_for_plaintext(self):
        from security.encryption import is_encrypted
        assert is_encrypted("hello") is False

    def test_encryption_available_true_with_key(self, monkeypatch):
        self._set_key(monkeypatch)
        from security.encryption import encryption_available
        assert encryption_available() is True

    def test_encryption_available_false_without_key(self, monkeypatch):
        monkeypatch.setenv("ENCRYPTION_KEY", "")
        from security.encryption import encryption_available
        assert encryption_available() is False

    # ── Key generation ────────────────────────────────────────────────────────

    def test_generate_key_returns_string(self):
        from security.encryption import generate_key
        key = generate_key()
        assert isinstance(key, str)
        assert len(key) == 44   # Fernet key length in base64

    def test_two_generated_keys_are_different(self):
        from security.encryption import generate_key
        assert generate_key() != generate_key()

    def test_generated_key_works_for_round_trip(self, monkeypatch):
        from security.encryption import generate_key, encrypt_field, decrypt_field
        monkeypatch.setenv("ENCRYPTION_KEY", generate_key())
        from security import encryption as enc
        enc._get_fernet.cache_clear()
        assert decrypt_field(encrypt_field("Asha")) == "Asha"

    # ── Status dict ───────────────────────────────────────────────────────────

    def test_encryption_status_dict_has_required_keys(self, monkeypatch):
        self._set_key(monkeypatch)
        from security.encryption import encryption_status
        status = encryption_status()
        for key in ("encryption_available", "key_configured", "algorithm", "encrypted_fields"):
            assert key in status

    def test_encryption_status_never_exposes_key(self, monkeypatch):
        self._set_key(monkeypatch)
        from security.encryption import encryption_status, generate_key
        real_key = generate_key()
        monkeypatch.setenv("ENCRYPTION_KEY", real_key)
        from security import encryption as enc
        enc._get_fernet.cache_clear()
        status = json.dumps(encryption_status())
        assert real_key not in status


# ─────────────────────────────────────────────────────────────────────────────
# TestAuditLog
# ─────────────────────────────────────────────────────────────────────────────

class TestAuditLog:
    @pytest.fixture()
    def audit_log(self, tmp_path):
        from security.audit_log import AuditLog
        return AuditLog(log_path=tmp_path / "audit_test.jsonl")

    def _read_entries(self, log_path: Path) -> list[dict]:
        if not log_path.exists():
            return []
        return [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]

    # ── Write and read back ───────────────────────────────────────────────────

    def test_log_creates_file(self, audit_log, tmp_path):
        audit_log.log("read", "dose_events", "pt-001")
        assert (tmp_path / "audit_test.jsonl").exists()

    def test_log_entry_has_timestamp(self, audit_log, tmp_path):
        audit_log.log("read", "medications", "pt-001")
        entries = self._read_entries(tmp_path / "audit_test.jsonl")
        assert len(entries) == 1
        assert "timestamp_utc" in entries[0]

    def test_log_entry_has_patient_id(self, audit_log, tmp_path):
        audit_log.log("read", "medications", "pt-001")
        entries = self._read_entries(tmp_path / "audit_test.jsonl")
        assert entries[0]["patient_id"] == "pt-001"

    def test_log_entry_has_action(self, audit_log, tmp_path):
        audit_log.log("write", "medications", "pt-001")
        entries = self._read_entries(tmp_path / "audit_test.jsonl")
        assert entries[0]["action"] == "write"

    def test_multiple_entries_all_written(self, audit_log, tmp_path):
        for i in range(5):
            audit_log.log("read", f"resource_{i}", "pt-001")
        entries = self._read_entries(tmp_path / "audit_test.jsonl")
        assert len(entries) == 5

    def test_append_only_does_not_truncate(self, audit_log, tmp_path):
        audit_log.log("read", "medications", "pt-001")
        audit_log.log("write", "dose_events", "pt-001")
        # Verify both lines are present
        entries = self._read_entries(tmp_path / "audit_test.jsonl")
        assert len(entries) == 2

    # ── Typed methods ─────────────────────────────────────────────────────────

    def test_log_dose_event_produces_entry(self, audit_log, tmp_path):
        audit_log.log_dose_event("pt-001", "med-001", "taken")
        entries = self._read_entries(tmp_path / "audit_test.jsonl")
        assert len(entries) == 1
        assert "med-001" in entries[0]["details"]
        assert "taken" in entries[0]["details"]

    def test_log_escalation_produces_entry(self, audit_log, tmp_path):
        audit_log.log_escalation("pt-001", "med-001", "Priya", "console", 35)
        entries = self._read_entries(tmp_path / "audit_test.jsonl")
        assert entries[0]["action"] == "escalation_sent"

    def test_log_interaction_check_produces_entry(self, audit_log, tmp_path):
        audit_log.log_interaction_check("pt-001", "metformin", "ibuprofen", "moderate")
        entries = self._read_entries(tmp_path / "audit_test.jsonl")
        assert "metformin" in entries[0]["details"]
        assert "moderate" in entries[0]["details"]

    def test_log_medication_add_approved_true(self, audit_log, tmp_path):
        audit_log.log_medication_add("pt-001", "med-005", "losartan", approved=True)
        entries = self._read_entries(tmp_path / "audit_test.jsonl")
        assert "approved=True" in entries[0]["details"]

    def test_log_medication_add_approved_false(self, audit_log, tmp_path):
        audit_log.log_medication_add("pt-001", "med-005", "ibuprofen", approved=False)
        entries = self._read_entries(tmp_path / "audit_test.jsonl")
        assert "approved=False" in entries[0]["details"]

    # ── No PHI in log ─────────────────────────────────────────────────────────

    def test_log_never_stores_phone_number(self, audit_log, tmp_path):
        audit_log.log_escalation("pt-001", "med-001", "Priya", "console", 35)
        raw = (tmp_path / "audit_test.jsonl").read_text()
        # A phone number should never appear in the audit log
        assert "+91" not in raw
        assert "98765" not in raw

    def test_log_never_stores_patient_real_name(self, audit_log, tmp_path):
        audit_log.log_data_read("medications", "pt-001", row_count=4)
        raw = (tmp_path / "audit_test.jsonl").read_text()
        # Real name "Asha" should not appear — we only store patient_id
        assert "Asha" not in raw

    # ── Thread safety ─────────────────────────────────────────────────────────

    def test_concurrent_writes_produce_valid_jsonl(self, audit_log, tmp_path):
        errors: list = []
        def writer(i):
            try:
                audit_log.log("read", f"resource_{i}", "pt-001")
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=writer, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        entries = self._read_entries(tmp_path / "audit_test.jsonl")
        assert len(entries) == 20   # all 20 writes must succeed

    # ── Module-level singleton ────────────────────────────────────────────────

    def test_get_audit_log_returns_same_instance(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AUDIT_LOG_PATH", str(tmp_path / "singleton_test.jsonl"))
        from security import audit_log as al_mod
        al_mod._default_audit_log = None   # reset singleton
        from security.audit_log import get_audit_log
        a = get_audit_log()
        b = get_audit_log()
        assert a is b

    def test_log_data_access_convenience_function(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AUDIT_LOG_PATH", str(tmp_path / "conv_test.jsonl"))
        from security import audit_log as al_mod
        al_mod._default_audit_log = None
        from security.audit_log import log_data_access, DataAction, ActorType
        log_data_access(DataAction.READ, "dose_events", "pt-001",
                        actor_type=ActorType.AGENT, actor_id="scheduler_agent")
        entries = self._read_entries(tmp_path / "conv_test.jsonl")
        assert len(entries) == 1
        assert entries[0]["resource"] == "dose_events"


# ─────────────────────────────────────────────────────────────────────────────
# TestAccessControl
# ─────────────────────────────────────────────────────────────────────────────

class TestAccessControl:
    # ── Context constructors ──────────────────────────────────────────────────

    def test_patient_context_view_level(self):
        from security.access_control import patient_context, ViewLevel
        ctx = patient_context("pt-001")
        assert ctx.view_level == ViewLevel.PATIENT
        assert ctx.actor_type == "patient"

    def test_caregiver_context_view_level(self):
        from security.access_control import caregiver_context, ViewLevel
        ctx = caregiver_context("priya", "pt-001")
        assert ctx.view_level == ViewLevel.CAREGIVER_BASIC
        assert ctx.actor_type == "caregiver"

    def test_system_context_view_level(self):
        from security.access_control import system_context, ViewLevel
        ctx = system_context("pt-001")
        assert ctx.view_level == ViewLevel.SYSTEM

    # ── apply_view_filter — PATIENT sees everything ───────────────────────────

    def test_patient_gets_full_data(self):
        from security.access_control import patient_context, apply_view_filter
        ctx = patient_context("pt-001")
        data = {"dosage_mg": 500, "indication": "diabetes", "display_name": "Asha"}
        result = apply_view_filter(data, ctx)
        assert result == data   # no filtering for patient

    # ── apply_view_filter — CAREGIVER_BASIC strips PII ───────────────────────

    def test_caregiver_basic_strips_dosage(self):
        from security.access_control import caregiver_context, apply_view_filter
        ctx = caregiver_context("priya", "pt-001")
        data = {"dosage_mg": 500, "generic_name": "metformin", "status": "missed"}
        result = apply_view_filter(data, ctx)
        assert "dosage_mg" not in result
        assert result["generic_name"] == "metformin"   # drug name allowed in escalation
        assert result["status"] == "missed"

    def test_caregiver_basic_strips_indication(self):
        from security.access_control import caregiver_context, apply_view_filter
        ctx = caregiver_context("priya", "pt-001")
        data = {"indication": "type-2 diabetes", "status": "missed"}
        result = apply_view_filter(data, ctx)
        assert "indication" not in result

    def test_caregiver_basic_strips_display_name(self):
        from security.access_control import caregiver_context, apply_view_filter
        ctx = caregiver_context("priya", "pt-001")
        data = {"display_name": "Asha", "status": "missed"}
        result = apply_view_filter(data, ctx)
        assert "display_name" not in result

    def test_caregiver_basic_strips_notes(self):
        from security.access_control import caregiver_context, apply_view_filter
        ctx = caregiver_context("priya", "pt-001")
        data = {"notes": "took with food", "status": "taken"}
        result = apply_view_filter(data, ctx)
        assert "notes" not in result

    def test_caregiver_basic_strips_prescriber_note(self):
        from security.access_control import caregiver_context, apply_view_filter
        ctx = caregiver_context("priya", "pt-001")
        data = {"prescriber_note": "take at night", "status": "missed"}
        result = apply_view_filter(data, ctx)
        assert "prescriber_note" not in result

    def test_caregiver_basic_converts_med_list_to_count(self):
        from security.access_control import caregiver_context, apply_view_filter
        ctx = caregiver_context("priya", "pt-001")
        data = {
            "by_medication": [
                {"generic_name": "metformin", "taken": 5},
                {"generic_name": "amlodipine", "taken": 3},
            ]
        }
        result = apply_view_filter(data, ctx)
        assert "by_medication" not in result
        assert result.get("medication_count") == 2

    def test_caregiver_basic_allows_adherence_pct(self):
        from security.access_control import caregiver_context, apply_view_filter
        ctx = caregiver_context("priya", "pt-001")
        data = {"adherence_pct": 85.0, "total_taken": 6, "total_missed": 1}
        result = apply_view_filter(data, ctx)
        assert result["adherence_pct"] == 85.0
        assert result["total_taken"] == 6

    # ── apply_view_filter — CAREGIVER_EXTENDED ────────────────────────────────

    def test_caregiver_extended_allows_schedule(self):
        from security.access_control import AccessContext, ViewLevel, apply_view_filter
        ctx = AccessContext(
            actor_type="caregiver", actor_id="priya",
            patient_id="pt-001", view_level=ViewLevel.CAREGIVER_EXTENDED
        )
        data = {"generic_name": "metformin", "times_of_day": "[\"08:00\"]",
                "status": "taken", "dosage_mg": 500}
        result = apply_view_filter(data, ctx)
        assert result["generic_name"] == "metformin"
        assert "dosage_mg" not in result   # still stripped at extended level

    def test_caregiver_extended_still_strips_indication(self):
        from security.access_control import AccessContext, ViewLevel, apply_view_filter
        ctx = AccessContext(
            actor_type="caregiver", actor_id="priya",
            patient_id="pt-001", view_level=ViewLevel.CAREGIVER_EXTENDED
        )
        data = {"indication": "diabetes", "generic_name": "metformin"}
        result = apply_view_filter(data, ctx)
        assert "indication" not in result

    # ── SYSTEM passes through unfiltered ─────────────────────────────────────

    def test_system_context_no_filter(self):
        from security.access_control import system_context, apply_view_filter
        ctx = system_context("pt-001")
        data = {"dosage_mg": 500, "indication": "diabetes", "secret_field": "value"}
        result = apply_view_filter(data, ctx)
        assert result == data   # no filtering for system

    # ── List of dicts ─────────────────────────────────────────────────────────

    def test_apply_filter_on_list(self):
        from security.access_control import caregiver_context, apply_view_filter
        ctx = caregiver_context("priya", "pt-001")
        data = [
            {"dosage_mg": 500, "status": "missed"},
            {"dosage_mg": 100, "status": "taken"},
        ]
        result = apply_view_filter(data, ctx)
        assert isinstance(result, list)
        assert len(result) == 2
        for item in result:
            assert "dosage_mg" not in item

    # ── Grant mechanism ───────────────────────────────────────────────────────

    def test_grant_extended_returns_new_context(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AUDIT_LOG_PATH", str(tmp_path / "grant_test.jsonl"))
        from security import audit_log as al_mod
        al_mod._default_audit_log = None
        from security.access_control import (
            caregiver_context, grant_extended_access, ViewLevel
        )
        basic = caregiver_context("priya", "pt-001")
        extended = grant_extended_access(basic, reason="Doctor visit today")
        assert extended.view_level == ViewLevel.CAREGIVER_EXTENDED
        assert basic.view_level == ViewLevel.CAREGIVER_BASIC   # original unchanged

    def test_grant_extended_requires_reason(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AUDIT_LOG_PATH", str(tmp_path / "grant_test2.jsonl"))
        from security import audit_log as al_mod
        al_mod._default_audit_log = None
        from security.access_control import caregiver_context, grant_extended_access
        basic = caregiver_context("priya", "pt-001")
        with pytest.raises(ValueError):
            grant_extended_access(basic, reason="")   # empty reason must raise

    def test_grant_extended_rejects_patient_actor(self, tmp_path, monkeypatch):
        from security.access_control import patient_context, grant_extended_access
        ctx = patient_context("pt-001")
        with pytest.raises(ValueError):
            grant_extended_access(ctx, reason="Trying to escalate own access")

    # ── check_access ──────────────────────────────────────────────────────────

    def test_check_access_patient_always_allowed(self):
        from security.access_control import patient_context, check_access
        ctx = patient_context("pt-001")
        assert check_access(ctx, "dose_events", "read") is True
        assert check_access(ctx, "medications", "write") is True

    def test_check_access_caregiver_write_raises(self):
        from security.access_control import caregiver_context, check_access
        ctx = caregiver_context("priya", "pt-001")
        with pytest.raises(PermissionError):
            check_access(ctx, "medications", "write")

    def test_check_access_caregiver_basic_forbidden_resource_raises(self):
        from security.access_control import caregiver_context, check_access
        ctx = caregiver_context("priya", "pt-001")
        with pytest.raises(PermissionError):
            check_access(ctx, "medications", "read")   # not in caregiver_basic allowlist


# ─────────────────────────────────────────────────────────────────────────────
# TestScheduleDBSecurity — integration: encryption + audit wired into DB
# ─────────────────────────────────────────────────────────────────────────────

class TestScheduleDBSecurity:
    @pytest.fixture()
    def env(self, tmp_path, monkeypatch):
        from security.encryption import generate_key
        monkeypatch.setenv("ENCRYPTION_KEY", generate_key())
        monkeypatch.setenv("MEDICATIONS_DB_PATH", str(tmp_path / "sec_test.db"))
        monkeypatch.setenv("DEMO_PATIENTS_FILE", str(_DEMO_JSON))
        monkeypatch.setenv("AUDIT_LOG_PATH", str(tmp_path / "audit.jsonl"))
        # Clear singleton caches
        from security import encryption as enc
        from security import audit_log as al_mod
        enc._get_fernet.cache_clear()
        al_mod._default_audit_log = None
        from agents.schedule_db import ScheduleDB
        db = ScheduleDB(db_path=tmp_path / "sec_test.db")
        db.seed_from_json(json_path=_DEMO_JSON)
        return db, tmp_path

    def _read_audit(self, tmp_path: Path) -> list[dict]:
        p = tmp_path / "audit.jsonl"
        if not p.exists():
            return []
        return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]

    def _read_raw_display_name(self, tmp_path: Path) -> str:
        import sqlite3
        conn = sqlite3.connect(str(tmp_path / "sec_test.db"))
        row = conn.execute("SELECT display_name FROM patient_profiles LIMIT 1").fetchone()
        conn.close()
        return row[0]

    def test_display_name_encrypted_at_rest(self, env):
        db, tmp_path = env
        raw = self._read_raw_display_name(tmp_path)
        # Raw value in DB must not be plaintext "Asha"
        assert raw != "Asha", "display_name must be encrypted at rest!"
        assert raw.startswith("enc:"), f"Expected 'enc:' prefix, got: {raw[:20]}"

    def test_display_name_decrypted_on_read(self, env):
        """The notifier's patient name lookup must return the decrypted name."""
        db, tmp_path = env
        import sqlite3
        with db._conn() as conn:
            row = conn.execute(
                "SELECT display_name FROM patient_profiles WHERE patient_id = ?",
                (_DEMO_PATIENT,),
            ).fetchone()
        from security.encryption import decrypt_field
        name = decrypt_field(row["display_name"])
        assert name == "Asha"

    def test_audit_entry_created_for_seed(self, env):
        db, tmp_path = env
        entries = self._read_audit(tmp_path)
        resources = [e["resource"] for e in entries]
        assert "patient_profiles" in resources

    def test_audit_entry_created_for_get_medications(self, env):
        db, tmp_path = env
        db.get_medications(_DEMO_PATIENT)
        entries = self._read_audit(tmp_path)
        resources = [e["resource"] for e in entries]
        assert "medications" in resources

    def test_audit_entry_created_for_get_today_schedule(self, env):
        db, tmp_path = env
        db.get_today_schedule(_DEMO_PATIENT)
        entries = self._read_audit(tmp_path)
        resources = [e["resource"] for e in entries]
        assert "dose_events" in resources

    def test_audit_entry_created_for_get_adherence_summary(self, env):
        db, tmp_path = env
        db.get_adherence_summary(_DEMO_PATIENT, days=7)
        entries = self._read_audit(tmp_path)
        adherence_entries = [e for e in entries
                              if e.get("resource") == "dose_events"
                              and "adherence" in e.get("details", "")]
        assert len(adherence_entries) >= 1

    def test_notes_encrypted_on_mark_dose_taken(self, env):
        db, tmp_path = env
        db._ensure_today_events(_DEMO_PATIENT)
        schedule = db.get_today_schedule(_DEMO_PATIENT)
        if not schedule:
            pytest.skip("No events today")
        event = schedule[0]
        db.mark_dose_taken(
            patient_id=_DEMO_PATIENT,
            medication_id=event["medication_id"],
            scheduled_at_str=event["scheduled_at"],
            notes="Took with breakfast",
        )
        import sqlite3
        conn = sqlite3.connect(str(tmp_path / "sec_test.db"))
        row = conn.execute(
            "SELECT notes FROM dose_events WHERE event_id = ?",
            (event["event_id"],)
        ).fetchone()
        conn.close()
        if row and row[0]:
            assert row[0].startswith("enc:"), (
                "Patient notes must be encrypted at rest! Got: " + row[0][:30]
            )

    def test_audit_entry_created_for_mark_dose_taken(self, env):
        db, tmp_path = env
        db._ensure_today_events(_DEMO_PATIENT)
        schedule = db.get_today_schedule(_DEMO_PATIENT)
        if not schedule:
            pytest.skip("No events today")
        event = schedule[0]
        db.mark_dose_taken(
            patient_id=_DEMO_PATIENT,
            medication_id=event["medication_id"],
            scheduled_at_str=event["scheduled_at"],
        )
        entries = self._read_audit(tmp_path)
        taken_entries = [e for e in entries if e.get("action") == "dose_marked"]
        assert len(taken_entries) >= 1
        assert "mark_dose_taken" in taken_entries[-1]["details"]
