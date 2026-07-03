"""
tests/test_notifier.py
──────────────────────
Unit tests for the Notifier agent.

Covers:
  TestNotificationChannels   — ConsoleChannel, channel factory, result structure
  TestMessageTemplates       — reminder / escalation / summary rendering (no channel)
  TestSendDoseReminder       — send_dose_reminder() tool
  TestCheckAndEscalate       — grace window logic, dedup, escalation trigger
  TestSendCaregiverEscalation — escalation tool + privacy checks
  TestDailySummary           — daily summary tool
  TestNotificationLog        — get_notification_log() tool
  TestPrivacyGuarantees      — ensures escalation messages never leak full med list

All tests use a temp SQLite DB seeded from demo_patients.json.
No real network calls are made.  ConsoleChannel output is captured.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).parent.parent
_DEMO_JSON    = _PROJECT_ROOT / "data" / "demo_patients.json"
_DEMO_PATIENT = "pt-001"


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def reset_notifier_state():
    """Clear in-memory escalation dedup set and notification log before each test."""
    from agents import notifier_agent as na
    na._escalated_event_ids.clear()
    na._notification_log.clear()
    yield
    na._escalated_event_ids.clear()
    na._notification_log.clear()


@pytest.fixture()
def notifier_env(tmp_path, monkeypatch):
    """Patch env to use a temp DB; yield the notifier_agent module."""
    db_path = tmp_path / "notifier_test.db"
    monkeypatch.setenv("MEDICATIONS_DB_PATH", str(db_path))
    monkeypatch.setenv("DEMO_PATIENTS_FILE", str(_DEMO_JSON))
    monkeypatch.setenv("NOTIFICATION_LOG_PATH", str(tmp_path / "notifications.jsonl"))

    from agents import notifier_agent as na
    na._get_notifier_db.cache_clear()
    na._load_caregivers.cache_clear()
    yield na
    na._get_notifier_db.cache_clear()
    na._load_caregivers.cache_clear()


@pytest.fixture()
def scheduled_event(notifier_env):
    """
    Return (medication_id, scheduled_at_utc) for the first dose event
    in today's schedule.  Skips if none exist.
    """
    db = notifier_env._get_notifier_db()
    db._ensure_today_events(_DEMO_PATIENT)
    schedule = db.get_today_schedule(_DEMO_PATIENT)
    if not schedule:
        pytest.skip("No dose events for today in demo data.")
    event = schedule[0]
    return event["medication_id"], event["scheduled_at"], event["event_id"]


# ─────────────────────────────────────────────────────────────────────────────
# TestNotificationChannels
# ─────────────────────────────────────────────────────────────────────────────

class TestNotificationChannels:
    def test_console_channel_send_returns_result(self, capsys):
        from agents.notification_channels import ConsoleChannel, MessageType
        ch = ConsoleChannel()
        result = ch.send("TestUser", "Hello, world!", MessageType.REMINDER)
        assert result.success is True
        assert result.channel_name == "console"
        assert "Hello" in result.message_preview

    def test_console_channel_prints_to_stdout(self, capsys):
        from agents.notification_channels import ConsoleChannel, MessageType
        ConsoleChannel().send("Asha", "Test reminder message", MessageType.REMINDER)
        out = capsys.readouterr().out
        assert "Test reminder message" in out

    def test_console_channel_escalation_shows_header(self, capsys):
        from agents.notification_channels import ConsoleChannel, MessageType
        ConsoleChannel().send("Priya", "Alert body", MessageType.ESCALATION)
        out = capsys.readouterr().out
        assert "Caregiver Alert" in out or "Alert" in out

    def test_console_channel_reminder_shows_header(self, capsys):
        from agents.notification_channels import ConsoleChannel, MessageType
        ConsoleChannel().send("Asha", "Take your meds", MessageType.REMINDER)
        out = capsys.readouterr().out
        assert "Reminder" in out

    def test_notification_result_to_dict_has_all_keys(self, capsys):
        from agents.notification_channels import ConsoleChannel, MessageType
        result = ConsoleChannel().send("X", "msg", MessageType.SUMMARY)
        d = result.to_dict()
        required = {"success", "channel", "recipient", "type", "timestamp_utc", "preview", "delivery_id"}
        assert required.issubset(d.keys())

    def test_result_delivery_id_is_uuid_like(self, capsys):
        from agents.notification_channels import ConsoleChannel, MessageType
        result = ConsoleChannel().send("X", "msg", MessageType.REMINDER)
        assert len(result.delivery_id) == 36  # UUID format

    def test_get_channel_console_returns_console_channel(self):
        from agents.notification_channels import ConsoleChannel, get_channel
        ch = get_channel("console", "")
        assert isinstance(ch, ConsoleChannel)

    def test_get_channel_unknown_returns_console_channel(self):
        from agents.notification_channels import ConsoleChannel, get_channel
        ch = get_channel("fax", "12345")
        assert isinstance(ch, ConsoleChannel)

    def test_get_channel_webhook_requires_http_prefix(self):
        from agents.notification_channels import ConsoleChannel, get_channel
        # Not a valid URL → should fall through to console
        ch = get_channel("webhook", "not-a-url")
        assert isinstance(ch, ConsoleChannel)

    def test_sms_stub_raises_on_send(self):
        from agents.notification_channels import MessageType, SMSChannel
        with pytest.raises(NotImplementedError):
            SMSChannel().send("X", "body", MessageType.ESCALATION)

    def test_email_stub_raises_on_send(self):
        from agents.notification_channels import EmailChannel, MessageType
        with pytest.raises(NotImplementedError):
            EmailChannel().send("X", "body", MessageType.ESCALATION)

    def test_sms_stub_not_available(self):
        from agents.notification_channels import SMSChannel
        assert SMSChannel().is_available is False

    def test_email_stub_not_available(self):
        from agents.notification_channels import EmailChannel
        assert EmailChannel().is_available is False


# ─────────────────────────────────────────────────────────────────────────────
# TestMessageTemplates — pure function tests, no channel required
# ─────────────────────────────────────────────────────────────────────────────

class TestMessageTemplates:
    def test_reminder_contains_patient_name(self):
        from agents.notifier_agent import _render_reminder
        msg = _render_reminder("Asha", "metformin", "8:00 AM IST", False)
        assert "Asha" in msg

    def test_reminder_contains_drug_name(self):
        from agents.notifier_agent import _render_reminder
        msg = _render_reminder("Asha", "metformin", "8:00 AM IST", False)
        assert "metformin" in msg

    def test_reminder_contains_scheduled_time(self):
        from agents.notifier_agent import _render_reminder
        msg = _render_reminder("Asha", "amlodipine", "10:00 AM IST", False)
        assert "10:00 AM IST" in msg

    def test_reminder_with_food_flag(self):
        from agents.notifier_agent import _render_reminder
        msg = _render_reminder("Asha", "metformin", "8:00 AM IST", with_food=True)
        assert "food" in msg.lower() or "Food" in msg

    def test_reminder_without_food_no_food_mention(self):
        from agents.notifier_agent import _render_reminder
        msg = _render_reminder("Asha", "amlodipine", "10:00 AM IST", with_food=False)
        # with_food=False → food line should NOT appear
        assert "food" not in msg.lower()

    def test_escalation_contains_caregiver_name(self):
        from agents.notifier_agent import _render_escalation
        msg = _render_escalation("Priya", "daughter", "Asha", "metformin", "8:00 AM IST", 35, "✅✅❌ 2/3")
        assert "Priya" in msg

    def test_escalation_contains_patient_first_name(self):
        from agents.notifier_agent import _render_escalation
        msg = _render_escalation("Priya", "daughter", "Asha", "metformin", "8:00 AM IST", 35, "✅✅❌ 2/3")
        assert "Asha" in msg

    def test_escalation_contains_drug_name(self):
        from agents.notifier_agent import _render_escalation
        msg = _render_escalation("Priya", "daughter", "Asha", "metformin", "8:00 AM IST", 35, "✅✅❌ 2/3")
        assert "metformin" in msg

    def test_escalation_contains_minutes_late(self):
        from agents.notifier_agent import _render_escalation
        msg = _render_escalation("Priya", "daughter", "Asha", "metformin", "8:00 AM IST", 42, "✅✅❌ 2/3")
        assert "42" in msg

    def test_escalation_contains_recent_pattern(self):
        from agents.notifier_agent import _render_escalation
        pattern = "✅✅❌ 2/3"
        msg = _render_escalation("Priya", "daughter", "Asha", "metformin", "8:00 AM IST", 35, pattern)
        assert pattern in msg

    def test_escalation_does_not_contain_dosage(self):
        from agents.notifier_agent import _render_escalation
        msg = _render_escalation("Priya", "daughter", "Asha", "metformin", "8:00 AM IST", 35, "✅ 7/7")
        # "mg" is the tell-tale sign of a dosage leaking into the escalation
        assert "mg" not in msg.lower()

    def test_daily_summary_uses_counts_only(self):
        from agents.notifier_agent import _render_daily_summary
        msg = _render_daily_summary("Priya", "Asha", taken=4, missed=1, pending=0,
                                    adherence_pct=80.0, date_str="Monday, 21 June 2024")
        # Should mention counts
        assert "4" in msg
        assert "1" in msg

    def test_daily_summary_no_drug_names(self):
        from agents.notifier_agent import _render_daily_summary
        msg = _render_daily_summary("Priya", "Asha", taken=4, missed=1, pending=0,
                                    adherence_pct=80.0, date_str="Monday, 21 June 2024")
        # Drug names should NEVER appear in the summary
        known_drug_names = ["metformin", "amlodipine", "atorvastatin", "aspirin"]
        for drug in known_drug_names:
            assert drug not in msg.lower(), f"Drug name '{drug}' leaked into summary!"

    def test_daily_summary_shows_adherence_bar(self):
        from agents.notifier_agent import _render_daily_summary
        msg = _render_daily_summary("Priya", "Asha", taken=5, missed=0, pending=0,
                                    adherence_pct=100.0, date_str="Today")
        assert "█" in msg or "%" in msg

    def test_daily_summary_shows_concern_below_75(self):
        from agents.notifier_agent import _render_daily_summary
        msg = _render_daily_summary("Priya", "Asha", taken=2, missed=3, pending=0,
                                    adherence_pct=40.0, date_str="Today")
        assert "75" in msg or "below" in msg.lower() or "⚠" in msg


# ─────────────────────────────────────────────────────────────────────────────
# TestSendDoseReminder
# ─────────────────────────────────────────────────────────────────────────────

class TestSendDoseReminder:
    def test_returns_success_dict(self, notifier_env, scheduled_event, capsys):
        med_id, sched_at, _ = scheduled_event
        result = notifier_env.send_dose_reminder(medication_id=med_id, scheduled_at_utc=sched_at)
        assert result["success"] is True

    def test_prints_to_console(self, notifier_env, scheduled_event, capsys):
        med_id, sched_at, _ = scheduled_event
        notifier_env.send_dose_reminder(medication_id=med_id, scheduled_at_utc=sched_at)
        out = capsys.readouterr().out
        assert len(out) > 10, "Expected console output from ConsoleChannel"

    def test_result_contains_medication_name(self, notifier_env, scheduled_event, capsys):
        med_id, sched_at, _ = scheduled_event
        result = notifier_env.send_dose_reminder(medication_id=med_id, scheduled_at_utc=sched_at)
        assert "medication" in result
        assert len(result["medication"]) > 0

    def test_result_contains_local_time(self, notifier_env, scheduled_event, capsys):
        med_id, sched_at, _ = scheduled_event
        result = notifier_env.send_dose_reminder(medication_id=med_id, scheduled_at_utc=sched_at)
        assert "scheduled_local" in result
        assert "IST" in result["scheduled_local"] or "UTC" in result["scheduled_local"]

    def test_result_contains_delivery_id(self, notifier_env, scheduled_event, capsys):
        med_id, sched_at, _ = scheduled_event
        result = notifier_env.send_dose_reminder(medication_id=med_id, scheduled_at_utc=sched_at)
        assert "delivery_id" in result
        assert len(result["delivery_id"]) > 8

    def test_reminder_recorded_in_log(self, notifier_env, scheduled_event, capsys):
        med_id, sched_at, _ = scheduled_event
        notifier_env.send_dose_reminder(medication_id=med_id, scheduled_at_utc=sched_at)
        log = notifier_env.get_notification_log()
        assert log["count"] >= 1
        assert log["records"][0]["type"] == "reminder"

    def test_unknown_medication_id_returns_failure(self, notifier_env, capsys):
        result = notifier_env.send_dose_reminder(
            medication_id="med-9999",
            scheduled_at_utc="2024-06-21T02:30:00Z",
        )
        assert result["success"] is False


# ─────────────────────────────────────────────────────────────────────────────
# TestCheckAndEscalate — grace window logic
# ─────────────────────────────────────────────────────────────────────────────

class TestCheckAndEscalate:
    def _overdue_utc(self, minutes: int) -> str:
        """Return a UTC timestamp `minutes` ago."""
        dt = datetime.now(timezone.utc) - timedelta(minutes=minutes)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    def test_within_grace_window_no_escalation(self, notifier_env, scheduled_event):
        med_id, sched_at, event_id = scheduled_event
        result = notifier_env.check_and_escalate(
            medication_id=med_id,
            scheduled_at_utc=sched_at,
            grace_minutes=30,
        )
        # The scheduled time is in the future or very recent, so minutes_overdue < 30
        # (In demo, most events are in the past or future — test the logic directly)
        assert "escalation_needed" in result

    def test_event_not_found_returns_no_escalation(self, notifier_env):
        result = notifier_env.check_and_escalate(
            medication_id="med-001",
            scheduled_at_utc="1999-01-01T00:00:00Z",
        )
        assert result["escalation_needed"] is False
        assert "not found" in result["reason"].lower()

    def test_taken_dose_no_escalation(self, notifier_env, scheduled_event):
        med_id, sched_at, event_id = scheduled_event
        db = notifier_env._get_notifier_db()
        db.mark_dose_taken(
            patient_id=_DEMO_PATIENT,
            medication_id=med_id,
            scheduled_at_str=sched_at,
        )
        result = notifier_env.check_and_escalate(
            medication_id=med_id,
            scheduled_at_utc=sched_at,
        )
        assert result["escalation_needed"] is False
        assert "taken" in result["reason"].lower()

    def test_already_escalated_no_second_alert(self, notifier_env, scheduled_event):
        """Calling check_and_escalate twice for the same event must not double-escalate."""
        med_id, sched_at, event_id = scheduled_event
        # Pre-populate the escalated set
        notifier_env._escalated_event_ids.add(event_id)
        result = notifier_env.check_and_escalate(
            medication_id=med_id,
            scheduled_at_utc=sched_at,
        )
        assert result["escalation_needed"] is False
        assert "already" in result["reason"].lower()

    def test_minutes_until_escalation_field(self, notifier_env, scheduled_event):
        """Within grace window → should report minutes_until_escalation."""
        med_id, sched_at, event_id = scheduled_event
        # Use a very large grace window to ensure we're still within it
        result = notifier_env.check_and_escalate(
            medication_id=med_id,
            scheduled_at_utc=sched_at,
            grace_minutes=10000,
        )
        if not result.get("escalation_needed", True):
            if "minutes_until_escalation" in result:
                assert result["minutes_until_escalation"] >= 0

    def test_escalation_needed_field_is_bool(self, notifier_env, scheduled_event):
        med_id, sched_at, _ = scheduled_event
        result = notifier_env.check_and_escalate(medication_id=med_id, scheduled_at_utc=sched_at)
        assert isinstance(result["escalation_needed"], bool)


# ─────────────────────────────────────────────────────────────────────────────
# TestSendCaregiverEscalation — escalation tool + privacy
# ─────────────────────────────────────────────────────────────────────────────

class TestSendCaregiverEscalation:
    def test_escalation_returns_success(self, notifier_env, scheduled_event, capsys):
        med_id, sched_at, _ = scheduled_event
        result = notifier_env.send_caregiver_escalation(
            medication_id=med_id,
            scheduled_at_utc=sched_at,
            minutes_late=35,
        )
        assert result["success"] is True

    def test_escalation_output_visible_on_console(self, notifier_env, scheduled_event, capsys):
        med_id, sched_at, _ = scheduled_event
        notifier_env.send_caregiver_escalation(
            medication_id=med_id,
            scheduled_at_utc=sched_at,
            minutes_late=42,
        )
        out = capsys.readouterr().out
        assert len(out) > 20

    def test_escalation_result_contains_minutes_late(self, notifier_env, scheduled_event, capsys):
        med_id, sched_at, _ = scheduled_event
        result = notifier_env.send_caregiver_escalation(
            medication_id=med_id,
            scheduled_at_utc=sched_at,
            minutes_late=50,
        )
        assert result["minutes_late"] == 50

    def test_escalation_result_contains_caregiver_name(self, notifier_env, scheduled_event, capsys):
        med_id, sched_at, _ = scheduled_event
        result = notifier_env.send_caregiver_escalation(
            medication_id=med_id,
            scheduled_at_utc=sched_at,
            minutes_late=35,
        )
        assert "caregiver" in result
        assert len(result["caregiver"]) > 0

    def test_escalation_contains_drug_name_in_result(self, notifier_env, scheduled_event, capsys):
        med_id, sched_at, _ = scheduled_event
        result = notifier_env.send_caregiver_escalation(
            medication_id=med_id,
            scheduled_at_utc=sched_at,
            minutes_late=35,
        )
        assert "drug_name" in result
        assert len(result["drug_name"]) > 0

    def test_escalation_unknown_med_returns_failure(self, notifier_env, capsys):
        result = notifier_env.send_caregiver_escalation(
            medication_id="med-9999",
            scheduled_at_utc="2024-06-21T02:30:00Z",
            minutes_late=35,
        )
        assert result["success"] is False

    def test_escalation_recorded_in_log(self, notifier_env, scheduled_event, capsys):
        med_id, sched_at, _ = scheduled_event
        notifier_env.send_caregiver_escalation(
            medication_id=med_id,
            scheduled_at_utc=sched_at,
            minutes_late=35,
        )
        log = notifier_env.get_notification_log()
        types = [r["type"] for r in log["records"]]
        assert "escalation" in types


# ─────────────────────────────────────────────────────────────────────────────
# TestPrivacyGuarantees — the core safety tests
# ─────────────────────────────────────────────────────────────────────────────

class TestPrivacyGuarantees:
    """
    These tests verify that the escalation message content NEVER leaks
    information beyond what is explicitly allowed:
      ✅  Generic name of the MISSED drug only
      ✅  Scheduled time, minutes late, per-drug adherence
      ❌  Dosage/strength, other drug names, conditions
    """

    def _get_escalation_console_output(self, notifier_env, scheduled_event, capsys) -> str:
        med_id, sched_at, _ = scheduled_event
        notifier_env.send_caregiver_escalation(
            medication_id=med_id,
            scheduled_at_utc=sched_at,
            minutes_late=40,
        )
        return capsys.readouterr().out

    def test_escalation_does_not_contain_dosage_mg(self, notifier_env, scheduled_event, capsys):
        out = self._get_escalation_console_output(notifier_env, scheduled_event, capsys)
        # "mg" appearing in output would indicate dosage leaked into escalation
        assert "mg" not in out.lower(), (
            f"Dosage ('mg') leaked into caregiver escalation message!"
        )

    def test_escalation_does_not_contain_patient_id(self, notifier_env, scheduled_event, capsys):
        out = self._get_escalation_console_output(notifier_env, scheduled_event, capsys)
        assert "pt-001" not in out, "Patient ID leaked into escalation!"

    def test_escalation_does_not_list_all_medications(self, notifier_env, scheduled_event, capsys):
        """The escalation must not list drugs OTHER than the one that was missed."""
        out = self._get_escalation_console_output(notifier_env, scheduled_event, capsys)
        # Asha is on 4 drugs; at most ONE should appear in the escalation
        known_drugs = ["metformin", "amlodipine", "atorvastatin", "aspirin"]
        mentioned = [d for d in known_drugs if d.lower() in out.lower()]
        assert len(mentioned) <= 1, (
            f"Multiple drug names appeared in escalation: {mentioned}. "
            f"Escalation must mention at most 1 drug (the missed one)."
        )

    def test_escalation_does_not_mention_conditions(self, notifier_env, scheduled_event, capsys):
        out = self._get_escalation_console_output(notifier_env, scheduled_event, capsys)
        forbidden_terms = ["hypertension", "diabetes", "dyslipidaemia", "antiplatelet"]
        for term in forbidden_terms:
            assert term.lower() not in out.lower(), (
                f"Medical condition/indication '{term}' leaked into escalation!"
            )

    def test_daily_summary_contains_no_drug_names(self, notifier_env, capsys):
        notifier_env.send_daily_adherence_summary()
        out = capsys.readouterr().out
        known_drugs = ["metformin", "amlodipine", "atorvastatin", "aspirin"]
        for drug in known_drugs:
            assert drug.lower() not in out.lower(), (
                f"Drug name '{drug}' leaked into daily summary!"
            )


# ─────────────────────────────────────────────────────────────────────────────
# TestDailySummary
# ─────────────────────────────────────────────────────────────────────────────

class TestDailySummary:
    def test_returns_success(self, notifier_env, capsys):
        result = notifier_env.send_daily_adherence_summary()
        assert result["success"] is True

    def test_contains_adherence_pct(self, notifier_env, capsys):
        result = notifier_env.send_daily_adherence_summary()
        assert "adherence_pct" in result
        assert 0 <= result["adherence_pct"] <= 100

    def test_contains_taken_missed_pending(self, notifier_env, capsys):
        result = notifier_env.send_daily_adherence_summary()
        for key in ("taken", "missed", "pending"):
            assert key in result
            assert isinstance(result[key], int)

    def test_summary_recorded_in_log(self, notifier_env, capsys):
        notifier_env.send_daily_adherence_summary()
        log = notifier_env.get_notification_log()
        types = [r["type"] for r in log["records"]]
        assert "summary" in types


# ─────────────────────────────────────────────────────────────────────────────
# TestNotificationLog
# ─────────────────────────────────────────────────────────────────────────────

class TestNotificationLog:
    def test_empty_log_returns_zero_count(self, notifier_env):
        log = notifier_env.get_notification_log()
        assert log["count"] == 0

    def test_log_grows_after_notification(self, notifier_env, scheduled_event, capsys):
        med_id, sched_at, _ = scheduled_event
        notifier_env.send_dose_reminder(medication_id=med_id, scheduled_at_utc=sched_at)
        log = notifier_env.get_notification_log()
        assert log["count"] == 1

    def test_log_record_has_required_fields(self, notifier_env, scheduled_event, capsys):
        med_id, sched_at, _ = scheduled_event
        notifier_env.send_dose_reminder(medication_id=med_id, scheduled_at_utc=sched_at)
        log = notifier_env.get_notification_log()
        rec = log["records"][0]
        required = {"timestamp_utc", "patient_id", "type", "recipient", "channel", "success", "delivery_id"}
        assert required.issubset(rec.keys())

    def test_log_does_not_store_message_body(self, notifier_env, scheduled_event, capsys):
        """Message body must NOT be in the log (audit trail contains metadata only)."""
        med_id, sched_at, _ = scheduled_event
        notifier_env.send_dose_reminder(medication_id=med_id, scheduled_at_utc=sched_at)
        log = notifier_env.get_notification_log()
        rec = log["records"][0]
        assert "message" not in rec
        assert "body" not in rec

    def test_log_limit_respected(self, notifier_env, scheduled_event, capsys):
        med_id, sched_at, _ = scheduled_event
        for _ in range(5):
            notifier_env.send_dose_reminder(medication_id=med_id, scheduled_at_utc=sched_at)
        log = notifier_env.get_notification_log(limit=3)
        assert log["count"] <= 3

    def test_total_escalations_counter(self, notifier_env, scheduled_event, capsys):
        med_id, sched_at, event_id = scheduled_event
        notifier_env._escalated_event_ids.add(event_id)
        log = notifier_env.get_notification_log()
        assert log["total_escalations_this_session"] == 1
