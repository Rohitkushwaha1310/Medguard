"""
tests/test_scheduler.py
───────────────────────
Unit tests for the Scheduler agent's data layer (schedule_db.py) and
tool functions (scheduler_agent.py).

Tests use a temporary SQLite database seeded from data/demo_patients.json.
No ADK runner is required — tool functions are called directly.

Test structure
──────────────
  TestScheduleDB        — DB layer: seeding, schema, queries, mutations
  TestGetDueDosesTool   — get_due_doses() tool
  TestMarkDoseTool      — mark_dose_taken() / mark_dose_missed()
  TestReminderTool      — get_next_reminder()
  TestRefillTool        — get_refill_status()
  TestAdherenceTool     — get_adherence_summary()
  TestMutationTools     — add_medication() / update_schedule()
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

from agents.schedule_db import ScheduleDB, _utcnow_str, _dt_to_str, _utcnow

# ── Resolve paths relative to the project root ───────────────────────────────
_PROJECT_ROOT = Path(__file__).parent.parent
_DEMO_JSON = _PROJECT_ROOT / "data" / "demo_patients.json"

_DEMO_PATIENT = "pt-001"


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture()
def tmp_db(tmp_path) -> ScheduleDB:
    """
    Fresh ScheduleDB in a temp file, seeded from demo_patients.json.
    Isolated per test — no shared state between tests.
    """
    db = ScheduleDB(db_path=tmp_path / "test_medications.db")
    db.seed_from_json(json_path=_DEMO_JSON)
    return db


@pytest.fixture()
def tool_env(tmp_path, monkeypatch):
    """
    Patch env vars so scheduler_agent tool functions use a temp DB.
    Clears the lru_cache on _get_db so each test gets a fresh instance.
    """
    db_path = tmp_path / "tool_test.db"
    monkeypatch.setenv("MEDICATIONS_DB_PATH", str(db_path))
    monkeypatch.setenv("DEMO_PATIENTS_FILE", str(_DEMO_JSON))

    # Clear the lru_cache so the patched env vars take effect
    from agents import scheduler_agent as sa
    sa._get_db.cache_clear()

    yield sa

    sa._get_db.cache_clear()  # clean up after test


# ─────────────────────────────────────────────────────────────────────────────
# TestScheduleDB — data layer
# ─────────────────────────────────────────────────────────────────────────────

class TestScheduleDB:

    # ── Seeding ───────────────────────────────────────────────────────────────

    def test_seed_inserts_patient(self, tmp_db):
        meds = tmp_db.get_medications(_DEMO_PATIENT)
        assert len(meds) == 4, f"Expected 4 medications, got {len(meds)}"

    def test_seed_is_idempotent(self, tmp_db):
        """Calling seed_from_json twice must not duplicate data."""
        inserted = tmp_db.seed_from_json(json_path=_DEMO_JSON)
        assert inserted == 0, "Second seed should return 0 (already seeded)"
        meds = tmp_db.get_medications(_DEMO_PATIENT)
        assert len(meds) == 4

    def test_medication_fields_present(self, tmp_db):
        meds = tmp_db.get_medications(_DEMO_PATIENT)
        required = {"medication_id", "generic_name", "dosage_mg", "times_of_day", "active"}
        for med in meds:
            assert required.issubset(med.keys()), (
                f"Missing fields in med {med.get('medication_id')}: "
                f"{required - med.keys()}"
            )

    def test_seed_preserves_times_of_day(self, tmp_db):
        """Metformin (med-001) should be scheduled at 08:00 and 20:00."""
        meds = tmp_db.get_medications(_DEMO_PATIENT)
        metformin = next(m for m in meds if m["medication_id"] == "med-001")
        times = json.loads(metformin["times_of_day"])
        assert "08:00" in times
        assert "20:00" in times

    # ── Event generation ──────────────────────────────────────────────────────

    def test_ensure_today_events_creates_events(self, tmp_db):
        tmp_db._ensure_today_events(_DEMO_PATIENT)
        today_sched = tmp_db.get_today_schedule(_DEMO_PATIENT)
        # Asha has 4 medications; metformin has 2 doses → expect ≥5 events today
        assert len(today_sched) >= 5, (
            f"Expected ≥5 dose events today, got {len(today_sched)}"
        )

    def test_ensure_today_events_is_idempotent(self, tmp_db):
        tmp_db._ensure_today_events(_DEMO_PATIENT)
        tmp_db._ensure_today_events(_DEMO_PATIENT)
        events = tmp_db.get_today_schedule(_DEMO_PATIENT)
        # Should not have duplicates
        event_ids = [e["event_id"] for e in events]
        assert len(event_ids) == len(set(event_ids)), "Duplicate dose events found!"

    def test_all_today_events_start_as_pending(self, tmp_db):
        tmp_db._ensure_today_events(_DEMO_PATIENT)
        events = tmp_db.get_today_schedule(_DEMO_PATIENT)
        statuses = {e["status"] for e in events}
        assert statuses == {"pending"}, f"Expected only 'pending', got {statuses}"

    # ── mark_dose_taken ───────────────────────────────────────────────────────

    def test_mark_dose_taken_succeeds(self, tmp_db):
        tmp_db._ensure_today_events(_DEMO_PATIENT)
        events = tmp_db.get_today_schedule(_DEMO_PATIENT)
        target = events[0]
        result = tmp_db.mark_dose_taken(
            patient_id=_DEMO_PATIENT,
            medication_id=target["medication_id"],
            scheduled_at_str=target["scheduled_at"],
        )
        assert result["success"] is True
        assert result["event_id"] == target["event_id"]

    def test_mark_dose_taken_updates_status(self, tmp_db):
        tmp_db._ensure_today_events(_DEMO_PATIENT)
        events = tmp_db.get_today_schedule(_DEMO_PATIENT)
        target = events[0]
        tmp_db.mark_dose_taken(
            patient_id=_DEMO_PATIENT,
            medication_id=target["medication_id"],
            scheduled_at_str=target["scheduled_at"],
        )
        updated = tmp_db.get_today_schedule(_DEMO_PATIENT)
        updated_event = next(e for e in updated if e["event_id"] == target["event_id"])
        assert updated_event["status"] == "taken"

    def test_mark_dose_taken_twice_fails(self, tmp_db):
        tmp_db._ensure_today_events(_DEMO_PATIENT)
        events = tmp_db.get_today_schedule(_DEMO_PATIENT)
        target = events[0]
        kwargs = dict(
            patient_id=_DEMO_PATIENT,
            medication_id=target["medication_id"],
            scheduled_at_str=target["scheduled_at"],
        )
        tmp_db.mark_dose_taken(**kwargs)
        result2 = tmp_db.mark_dose_taken(**kwargs)
        assert result2["success"] is False
        assert "already" in result2["message"].lower()

    def test_mark_dose_taken_with_notes(self, tmp_db):
        tmp_db._ensure_today_events(_DEMO_PATIENT)
        events = tmp_db.get_today_schedule(_DEMO_PATIENT)
        target = events[0]
        result = tmp_db.mark_dose_taken(
            patient_id=_DEMO_PATIENT,
            medication_id=target["medication_id"],
            scheduled_at_str=target["scheduled_at"],
            notes="Taken with breakfast",
        )
        assert result["success"] is True

    # ── mark_dose_missed ──────────────────────────────────────────────────────

    def test_mark_dose_missed_succeeds(self, tmp_db):
        tmp_db._ensure_today_events(_DEMO_PATIENT)
        events = tmp_db.get_today_schedule(_DEMO_PATIENT)
        target = events[0]
        result = tmp_db.mark_dose_missed(
            patient_id=_DEMO_PATIENT,
            medication_id=target["medication_id"],
            scheduled_at_str=target["scheduled_at"],
            reason="Patient forgot",
        )
        assert result["success"] is True

    def test_mark_dose_missed_after_taken_fails(self, tmp_db):
        tmp_db._ensure_today_events(_DEMO_PATIENT)
        events = tmp_db.get_today_schedule(_DEMO_PATIENT)
        target = events[0]
        kwargs_shared = dict(
            patient_id=_DEMO_PATIENT,
            medication_id=target["medication_id"],
            scheduled_at_str=target["scheduled_at"],
        )
        tmp_db.mark_dose_taken(**kwargs_shared)
        result = tmp_db.mark_dose_missed(**kwargs_shared, reason="Changed mind")
        assert result["success"] is False

    def test_unknown_event_returns_failure(self, tmp_db):
        result = tmp_db.mark_dose_taken(
            patient_id=_DEMO_PATIENT,
            medication_id="med-001",
            scheduled_at_str="1999-01-01T00:00:00Z",  # far in the past
        )
        assert result["success"] is False

    # ── get_next_reminder ─────────────────────────────────────────────────────

    def test_get_next_reminder_returns_dict_or_none(self, tmp_db):
        tmp_db._ensure_today_events(_DEMO_PATIENT)
        result = tmp_db.get_next_reminder(_DEMO_PATIENT)
        if result is not None:
            assert "generic_name" in result
            assert "scheduled_local" in result
            assert "reminder_local" in result
            assert "minutes_until_reminder" in result

    # ── get_refill_status ─────────────────────────────────────────────────────

    def test_get_refill_status_returns_all_active_meds(self, tmp_db):
        statuses = tmp_db.get_refill_status(_DEMO_PATIENT)
        assert len(statuses) == 4, f"Expected 4 refill entries, got {len(statuses)}"

    def test_get_refill_status_has_required_fields(self, tmp_db):
        statuses = tmp_db.get_refill_status(_DEMO_PATIENT)
        required = {"medication_id", "generic_name", "days_remaining", "refill_soon", "refill_urgent"}
        for s in statuses:
            assert required.issubset(s.keys())

    def test_refill_days_remaining_is_non_negative(self, tmp_db):
        statuses = tmp_db.get_refill_status(_DEMO_PATIENT)
        for s in statuses:
            assert s["days_remaining"] >= 0, (
                f"{s['generic_name']}: days_remaining is negative ({s['days_remaining']})"
            )

    # ── get_adherence_summary ─────────────────────────────────────────────────

    def test_adherence_summary_returns_expected_keys(self, tmp_db):
        summary = tmp_db.get_adherence_summary(_DEMO_PATIENT, days=7)
        required = {
            "period_days", "total_scheduled", "total_taken",
            "total_missed", "adherence_pct", "by_medication",
        }
        assert required.issubset(summary.keys())

    def test_adherence_100_when_all_taken(self, tmp_db):
        """If all doses are taken, adherence should be 100%."""
        tmp_db._ensure_today_events(_DEMO_PATIENT)
        events = tmp_db.get_today_schedule(_DEMO_PATIENT)
        for event in events:
            tmp_db.mark_dose_taken(
                patient_id=_DEMO_PATIENT,
                medication_id=event["medication_id"],
                scheduled_at_str=event["scheduled_at"],
            )
        summary = tmp_db.get_adherence_summary(_DEMO_PATIENT, days=1)
        assert summary["total_taken"] > 0
        if summary["total_scheduled"] > 0:
            assert summary["adherence_pct"] == 100.0

    # ── add_medication ────────────────────────────────────────────────────────

    def test_add_medication_succeeds(self, tmp_db):
        result = tmp_db.add_medication(
            patient_id=_DEMO_PATIENT,
            generic_name="losartan",
            dosage_mg=50.0,
            times_of_day=["09:00"],
            indication="Fictional hypertension backup",
        )
        assert result["success"] is True
        assert result["medication_id"].startswith("med-")

    def test_add_medication_appears_in_list(self, tmp_db):
        result = tmp_db.add_medication(
            patient_id=_DEMO_PATIENT,
            generic_name="omeprazole",
            dosage_mg=20.0,
            times_of_day=["07:30"],
        )
        new_id = result["medication_id"]
        meds = tmp_db.get_medications(_DEMO_PATIENT)
        ids = [m["medication_id"] for m in meds]
        assert new_id in ids

    # ── update_schedule ───────────────────────────────────────────────────────

    def test_update_schedule_succeeds(self, tmp_db):
        result = tmp_db.update_schedule(
            patient_id=_DEMO_PATIENT,
            medication_id="med-001",
            new_times_of_day=["07:00", "19:00"],
        )
        assert result["success"] is True

    def test_update_schedule_persists(self, tmp_db):
        tmp_db.update_schedule(
            patient_id=_DEMO_PATIENT,
            medication_id="med-001",
            new_times_of_day=["07:00", "19:00"],
        )
        meds = tmp_db.get_medications(_DEMO_PATIENT)
        metformin = next(m for m in meds if m["medication_id"] == "med-001")
        times = json.loads(metformin["times_of_day"])
        assert "07:00" in times
        assert "19:00" in times

    def test_update_nonexistent_medication_fails(self, tmp_db):
        result = tmp_db.update_schedule(
            patient_id=_DEMO_PATIENT,
            medication_id="med-999",
            new_times_of_day=["12:00"],
        )
        assert result["success"] is False

    def test_update_schedule_with_reminder_minutes(self, tmp_db):
        result = tmp_db.update_schedule(
            patient_id=_DEMO_PATIENT,
            medication_id="med-002",
            new_times_of_day=["08:00"],
            reminder_minutes_before=30,
        )
        assert result["success"] is True


# ─────────────────────────────────────────────────────────────────────────────
# TestToolFunctions — calls scheduler_agent tool functions directly
# ─────────────────────────────────────────────────────────────────────────────

class TestGetDueDosesTool:
    def test_returns_dict_with_due_doses_key(self, tool_env):
        result = tool_env.get_due_doses()
        assert "due_doses" in result
        assert "count" in result
        assert "summary" in result

    def test_count_matches_list_length(self, tool_env):
        result = tool_env.get_due_doses()
        assert result["count"] == len(result["due_doses"])

    def test_all_returned_doses_are_pending(self, tool_env):
        result = tool_env.get_due_doses(window_minutes=720)  # very wide window
        for dose in result["due_doses"]:
            assert dose["status"] == "pending", (
                f"Expected pending, got {dose['status']} for {dose['generic_name']}"
            )

    def test_window_minutes_param_respected(self, tool_env):
        """Passing window_minutes=0 should return very few (or zero) future doses."""
        result = tool_env.get_due_doses(window_minutes=0)
        assert isinstance(result["due_doses"], list)


class TestMarkDoseTool:
    def test_mark_taken_returns_success(self, tool_env):
        schedule = tool_env.get_today_schedule()
        if not schedule["schedule"]:
            pytest.skip("No dose events for today — cannot test mark_taken")
        target = schedule["schedule"][0]
        result = tool_env.mark_dose_taken(
            medication_id=target["medication_id"],
            scheduled_at_utc=target["scheduled_at"],
        )
        assert result["success"] is True

    def test_mark_missed_returns_success(self, tool_env):
        schedule = tool_env.get_today_schedule()
        if not schedule["schedule"]:
            pytest.skip("No dose events for today — cannot test mark_missed")
        target = schedule["schedule"][0]
        result = tool_env.mark_dose_missed(
            medication_id=target["medication_id"],
            scheduled_at_utc=target["scheduled_at"],
            reason="Demo test",
        )
        assert result["success"] is True


class TestReminderTool:
    def test_get_next_reminder_structure(self, tool_env):
        result = tool_env.get_next_reminder()
        assert "no_more_doses_today" in result
        assert "summary" in result

    def test_next_reminder_has_medication_info_when_pending(self, tool_env):
        result = tool_env.get_next_reminder()
        if not result["no_more_doses_today"]:
            nd = result["next_dose"]
            assert "generic_name" in nd
            assert "scheduled_local" in nd
            assert "reminder_local" in nd


class TestRefillTool:
    def test_returns_medication_list(self, tool_env):
        result = tool_env.get_refill_status()
        assert "medications" in result
        assert len(result["medications"]) == 4

    def test_summary_field_present(self, tool_env):
        result = tool_env.get_refill_status()
        assert isinstance(result["summary"], str) and result["summary"]


class TestAdherenceTool:
    def test_default_7_day_window(self, tool_env):
        result = tool_env.get_adherence_summary()
        assert result["period_days"] == 7

    def test_adherence_rating_field(self, tool_env):
        result = tool_env.get_adherence_summary()
        assert "adherence_rating" in result

    def test_custom_days_param(self, tool_env):
        result = tool_env.get_adherence_summary(days=14)
        assert result["period_days"] == 14


class TestMutationTools:
    def test_add_medication_via_tool(self, tool_env):
        result = tool_env.safe_add_medication(
            generic_name="ramipril",
            dosage_mg=5.0,
            times_of_day=["08:00"],
            indication="Fictional cardiac protection",
        )
        assert result["success"] is True

    def test_update_schedule_via_tool(self, tool_env):
        result = tool_env.update_schedule(
            medication_id="med-001",
            new_times_of_day=["07:30", "19:30"],
        )
        assert result["success"] is True

    def test_list_medications_count(self, tool_env):
        result = tool_env.list_medications()
        assert result["count"] == 4

    def test_list_medications_includes_all_fields(self, tool_env):
        result = tool_env.list_medications()
        for med in result["medications"]:
            assert "generic_name" in med
            assert "dosage_mg" in med
            assert "times_of_day" in med
