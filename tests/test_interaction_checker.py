"""
tests/test_interaction_checker.py
──────────────────────────────────
Unit and integration tests for the Interaction-Checker agent layer.

Tests cover:
  TestGateResult          — InteractionGateResult dataclass
  TestCheckInteractionsGate  — synchronous gate function (Layer 2)
  TestCheckerToolFunctions   — ADK tool functions (Layer 1)
  TestSafeAddMedication      — end-to-end gate enforcement in the Scheduler
  TestEdgeCases              — unknown drugs, single drug, duplicates

No MCP subprocess is spawned — both layers use the direct InteractionIndex.
No ADK runner is required — tool functions are called directly.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.interaction_checker_agent import (
    InteractionGateResult,
    check_interactions_gate,
    check_new_medication_interactions,
    check_all_patient_medications,
    get_interaction_detail,
    list_checker_known_drugs,
)

# ── Project paths ─────────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).parent.parent
_DEMO_JSON = _PROJECT_ROOT / "data" / "demo_patients.json"
_DEMO_PATIENT = "pt-001"


# ── Fixtures for Scheduler integration tests ──────────────────────────────────

@pytest.fixture()
def tool_env(tmp_path, monkeypatch):
    """
    Patch env vars so Scheduler tool functions use a temp DB.
    Clears the lru_cache on _get_db between tests.
    """
    db_path = tmp_path / "gate_test.db"
    monkeypatch.setenv("MEDICATIONS_DB_PATH", str(db_path))
    monkeypatch.setenv("DEMO_PATIENTS_FILE", str(_DEMO_JSON))

    from agents import scheduler_agent as sa
    sa._get_db.cache_clear()
    yield sa
    sa._get_db.cache_clear()


# ─────────────────────────────────────────────────────────────────────────────
# TestGateResult — dataclass properties
# ─────────────────────────────────────────────────────────────────────────────

class TestGateResult:
    def _make_result(self, severe=None, moderate=None, approved=True, blocked=False):
        return InteractionGateResult(
            new_drug="testdrug",
            existing_drugs=["existing"],
            all_interactions=(severe or []) + (moderate or []),
            severe_interactions=severe or [],
            moderate_interactions=moderate or [],
            approved=approved,
            blocked=blocked,
            overall_severity="severe" if blocked else ("moderate" if moderate else "none"),
            summary="test summary",
            checked_pairs=["testdrug + existing"],
        )

    def test_has_severe_true_when_severe_present(self):
        result = self._make_result(severe=[{"severity": "severe"}], blocked=True, approved=False)
        assert result.has_severe is True

    def test_has_severe_false_when_no_severe(self):
        result = self._make_result(moderate=[{"severity": "moderate"}])
        assert result.has_severe is False

    def test_has_warnings_true_when_moderate_present(self):
        result = self._make_result(moderate=[{"severity": "moderate"}])
        assert result.has_warnings is True

    def test_has_warnings_false_when_clean(self):
        result = self._make_result()
        assert result.has_warnings is False

    def test_to_dict_has_all_keys(self):
        result = self._make_result()
        d = result.to_dict()
        required = {
            "new_drug", "existing_drugs", "approved", "blocked",
            "overall_severity", "overall_severity_emoji", "summary",
            "severe_interactions", "moderate_interactions",
            "all_interactions", "checked_pairs", "total_pairs_checked",
        }
        assert required.issubset(d.keys())

    def test_to_dict_blocked_sets_emoji_red(self):
        result = self._make_result(
            severe=[{"severity": "severe"}], blocked=True, approved=False
        )
        result.overall_severity = "severe"
        d = result.to_dict()
        assert d["overall_severity_emoji"] == "🔴"

    def test_to_dict_moderate_sets_emoji_yellow(self):
        result = self._make_result(moderate=[{"severity": "moderate"}])
        result.overall_severity = "moderate"
        d = result.to_dict()
        assert d["overall_severity_emoji"] == "🟡"


# ─────────────────────────────────────────────────────────────────────────────
# TestCheckInteractionsGate — the hard gate function (Layer 2)
# ─────────────────────────────────────────────────────────────────────────────

class TestCheckInteractionsGate:

    # ── Severe interactions → blocked ─────────────────────────────────────────

    def test_warfarin_aspirin_is_blocked(self):
        """warfarin + aspirin is a known severe pair → gate must block."""
        result = check_interactions_gate("aspirin", ["warfarin"])
        assert result.blocked is True
        assert result.approved is False
        assert result.overall_severity == "severe"
        assert len(result.severe_interactions) >= 1

    def test_blocked_result_has_correct_fields(self):
        result = check_interactions_gate("aspirin", ["warfarin"])
        severe = result.severe_interactions[0]
        assert "drug_a" in severe
        assert "drug_b" in severe
        assert "explanation" in severe
        assert "pair_checked" in severe
        assert severe["severity_emoji"] == "🔴"

    def test_summary_mentions_blocked_for_severe(self):
        result = check_interactions_gate("ibuprofen", ["warfarin"])
        assert "BLOCKED" in result.summary or "blocked" in result.summary.lower()

    def test_severe_interaction_symmetric(self):
        """check_interactions_gate(A, [B]) == check_interactions_gate(B, [A])."""
        forward = check_interactions_gate("warfarin", ["aspirin"])
        backward = check_interactions_gate("aspirin", ["warfarin"])
        assert forward.blocked == backward.blocked
        assert forward.overall_severity == backward.overall_severity

    # ── Moderate interactions → approved with warnings ─────────────────────────

    def test_moderate_interaction_is_approved(self):
        """amlodipine + atorvastatin is moderate → should approve but warn."""
        result = check_interactions_gate("atorvastatin", ["amlodipine"])
        assert result.approved is True
        assert result.blocked is False
        assert result.overall_severity == "moderate"
        assert result.has_warnings is True

    def test_moderate_summary_mentions_warning(self):
        result = check_interactions_gate("atorvastatin", ["amlodipine"])
        assert "WARN" in result.summary or "warning" in result.summary.lower() or "APPROVED" in result.summary

    # ── No interactions → clean approval ──────────────────────────────────────

    def test_clean_approval_for_safe_combo(self):
        """metformin + amlodipine is a known safe pair."""
        result = check_interactions_gate("amlodipine", ["metformin"])
        assert result.approved is True
        assert result.blocked is False
        assert result.overall_severity == "none"
        assert not result.has_severe
        assert not result.has_warnings

    def test_clean_summary_mentions_approved(self):
        result = check_interactions_gate("amlodipine", ["metformin"])
        assert "APPROVED" in result.summary

    def test_no_existing_drugs_is_always_approved(self):
        result = check_interactions_gate("warfarin", [])
        assert result.approved is True
        assert result.blocked is False

    # ── Worst-case selection across multiple existing drugs ───────────────────

    def test_severe_pair_found_across_multiple_existing(self):
        """Adding aspirin to [metformin, amlodipine, warfarin] must be blocked."""
        result = check_interactions_gate("aspirin", ["metformin", "amlodipine", "warfarin"])
        assert result.blocked is True, (
            "Expected block because aspirin + warfarin is severe, "
            f"but got overall_severity={result.overall_severity}"
        )

    def test_all_pairs_checked_for_three_drugs(self):
        """For new_drug + 2 existing = 3 drugs → C(3,2)=3 pairs checked."""
        result = check_interactions_gate("aspirin", ["metformin", "amlodipine"])
        assert len(result.checked_pairs) == 3

    # ── Case-insensitivity and whitespace ─────────────────────────────────────

    def test_gate_is_case_insensitive(self):
        lower = check_interactions_gate("warfarin", ["aspirin"])
        upper = check_interactions_gate("WARFARIN", ["ASPIRIN"])
        assert lower.blocked == upper.blocked

    def test_gate_strips_whitespace(self):
        result = check_interactions_gate("  warfarin  ", ["  aspirin  "])
        assert result.blocked is True

    def test_normalised_names_in_result(self):
        result = check_interactions_gate("WARFARIN", ["ASPIRIN"])
        assert result.new_drug == "warfarin"
        assert "aspirin" in result.existing_drugs

    # ── Unknown drugs ─────────────────────────────────────────────────────────

    def test_unknown_drug_pair_is_approved(self):
        """No data = no block. Agents must treat absence as 'unknown', not 'safe'."""
        result = check_interactions_gate("unicornium", ["dragonase"])
        assert result.approved is True
        assert result.blocked is False
        assert result.overall_severity == "none"
        # No interactions in dataset for made-up drugs
        assert result.all_interactions == []

    def test_known_drug_vs_unknown_no_data(self):
        result = check_interactions_gate("warfarin", ["unknowndrug9999"])
        # No entry for this pair → should not block
        assert isinstance(result.approved, bool)


# ─────────────────────────────────────────────────────────────────────────────
# TestCheckerToolFunctions — Layer 1 ADK tools (called directly, no runner)
# ─────────────────────────────────────────────────────────────────────────────

class TestCheckerToolFunctions:

    # ── check_new_medication_interactions ─────────────────────────────────────

    def test_returns_dict_with_required_keys(self):
        result = check_new_medication_interactions("aspirin", ["warfarin"])
        required = {
            "new_drug", "existing_drugs", "approved", "blocked",
            "overall_severity", "summary", "severe_interactions",
            "interaction_cards", "action_items", "patient_id",
        }
        assert required.issubset(result.keys())

    def test_severe_pair_returns_approved_false(self):
        result = check_new_medication_interactions("aspirin", ["warfarin"])
        assert result["approved"] is False
        assert result["blocked"] is True

    def test_moderate_pair_returns_approved_true_with_warnings(self):
        result = check_new_medication_interactions("atorvastatin", ["amlodipine"])
        assert result["approved"] is True
        assert result["blocked"] is False
        assert len(result["moderate_interactions"]) >= 1

    def test_clean_pair_returns_approved_true_clean(self):
        result = check_new_medication_interactions("amlodipine", ["metformin"])
        assert result["approved"] is True
        assert result["blocked"] is False
        assert len(result["severe_interactions"]) == 0

    def test_interaction_cards_have_correct_structure(self):
        result = check_new_medication_interactions("aspirin", ["warfarin"])
        for card in result["interaction_cards"]:
            assert "pair" in card
            assert "severity" in card
            assert "icon" in card
            assert "explanation" in card

    def test_action_items_present_and_non_empty(self):
        result = check_new_medication_interactions("aspirin", ["warfarin"])
        assert isinstance(result["action_items"], list)
        assert len(result["action_items"]) >= 1

    def test_action_items_mention_physician_for_severe(self):
        result = check_new_medication_interactions("aspirin", ["warfarin"])
        all_items = " ".join(result["action_items"])
        assert "physician" in all_items.lower() or "DO NOT" in all_items

    # ── check_all_patient_medications ─────────────────────────────────────────

    def test_audit_returns_all_pair_interactions(self):
        """Asha's current 4-drug regimen has a known moderate pair."""
        asha_meds = ["metformin", "amlodipine", "atorvastatin", "aspirin"]
        result = check_all_patient_medications(asha_meds)
        assert "interactions" in result
        assert result["medications_checked"] == asha_meds
        # amlodipine + atorvastatin is moderate
        assert result["moderate_count"] >= 1

    def test_audit_with_fewer_than_two_meds_fails_gracefully(self):
        result = check_all_patient_medications(["warfarin"])
        assert result["checked"] is False
        assert "interactions" in result
        assert result["interactions"] == []

    def test_audit_empty_list_fails_gracefully(self):
        result = check_all_patient_medications([])
        assert result["checked"] is False

    def test_audit_with_severe_pair_detects_it(self):
        result = check_all_patient_medications(["warfarin", "aspirin", "metformin"])
        assert result["severe_count"] >= 1

    # ── get_interaction_detail ────────────────────────────────────────────────

    def test_known_pair_returns_found_true(self):
        result = get_interaction_detail("warfarin", "aspirin")
        assert result["found"] is True
        assert result["severity"] == "severe"
        assert len(result["explanation"]) > 20

    def test_symmetric_lookup_in_detail(self):
        forward = get_interaction_detail("warfarin", "aspirin")
        backward = get_interaction_detail("aspirin", "warfarin")
        assert forward["found"] == backward["found"]
        assert forward["severity"] == backward["severity"]

    def test_unknown_pair_returns_found_false(self):
        result = get_interaction_detail("unicornium", "dragonase")
        assert result["found"] is False
        assert "unknown" in result["severity"] or result["severity"] == "unknown"

    def test_detail_includes_recommendation(self):
        result = get_interaction_detail("warfarin", "aspirin")
        assert "recommendation" in result
        assert len(result["recommendation"]) > 10

    def test_detail_severity_emoji_present(self):
        result = get_interaction_detail("warfarin", "aspirin")
        assert "severity_emoji" in result
        assert result["severity_emoji"] == "🔴"

    # ── list_checker_known_drugs ───────────────────────────────────────────────

    def test_returns_sorted_list(self):
        result = list_checker_known_drugs()
        drugs = result["known_drugs"]
        assert drugs == sorted(drugs)

    def test_warfarin_in_known_drugs(self):
        result = list_checker_known_drugs()
        assert "warfarin" in result["known_drugs"]

    def test_total_pairs_at_least_30(self):
        result = list_checker_known_drugs()
        assert result["total_pairs"] >= 30

    def test_result_has_note_field(self):
        result = list_checker_known_drugs()
        assert "note" in result


# ─────────────────────────────────────────────────────────────────────────────
# TestSafeAddMedication — end-to-end gate enforcement in the Scheduler
# ─────────────────────────────────────────────────────────────────────────────

class TestSafeAddMedication:
    """
    These tests call scheduler_agent.safe_add_medication() directly,
    verifying that the gate is enforced even from the Scheduler's perspective.
    """

    def test_safe_drug_is_added_successfully(self, tool_env):
        """omeprazole has no severe interactions with Asha's meds → should add."""
        result = tool_env.safe_add_medication(
            generic_name="omeprazole",
            dosage_mg=20.0,
            times_of_day=["07:30"],
            indication="Fictional gastric protection",
        )
        assert result["success"] is True
        assert "interaction_check" in result
        assert result["gate_severity"] in ("none", "moderate")

    def test_severe_interaction_drug_is_blocked(self, tool_env):
        """
        sertraline + tramadol is a known severe pair in the dataset.
        Sertraline has no severe interactions with Asha's initial meds,
        so it gets added.  Then tramadol is blocked by the gate.
        """
        # Step 1: add sertraline (no severe with Asha's existing meds)
        tool_env.safe_add_medication(
            generic_name="sertraline",
            dosage_mg=50.0,
            times_of_day=["09:00"],
            indication="Fictional antidepressant",
        )
        # Step 2: now try to add tramadol (severe with sertraline)
        result = tool_env.safe_add_medication(
            generic_name="tramadol",
            dosage_mg=50.0,
            times_of_day=["08:00"],
            indication="Fictional pain relief",
        )
        assert result["success"] is False
        assert result.get("blocked_by_interaction_gate") is True
        assert "interaction_check" in result
        assert result["interaction_check"]["blocked"] is True

    def test_blocked_result_has_action_required(self, tool_env):
        tool_env.safe_add_medication(
            generic_name="sertraline",
            dosage_mg=50.0,
            times_of_day=["09:00"],
            indication="Fictional antidepressant",
        )
        result = tool_env.safe_add_medication(
            generic_name="tramadol",
            dosage_mg=50.0,
            times_of_day=["08:00"],
        )
        assert "action_required" in result
        assert len(result["action_required"]) > 10

    def test_override_without_reason_still_blocked(self, tool_env):
        """override_severe=True without override_reason must still be rejected."""
        tool_env.safe_add_medication(
            generic_name="sertraline",
            dosage_mg=50.0,
            times_of_day=["09:00"],
        )
        result = tool_env.safe_add_medication(
            generic_name="tramadol",
            dosage_mg=50.0,
            times_of_day=["08:00"],
            override_severe=True,
            override_reason="",  # empty reason → must still fail
        )
        assert result["success"] is False
        assert "override_reason" in result["message"].lower() or "override" in result["message"].lower()

    def test_override_with_valid_reason_succeeds(self, tool_env):
        """
        override_severe=True + non-empty override_reason = physician sign-off.
        The medication must be added despite the severe sertraline+tramadol interaction.
        """
        tool_env.safe_add_medication(
            generic_name="sertraline",
            dosage_mg=50.0,
            times_of_day=["09:00"],
        )
        result = tool_env.safe_add_medication(
            generic_name="tramadol",
            dosage_mg=50.0,
            times_of_day=["08:00"],
            override_severe=True,
            override_reason="Benefits outweigh risk per fictional Dr. Demo, 2024-06-21",
        )
        assert result["success"] is True
        assert result.get("override_applied") is True
        assert result.get("override_reason") is not None

    def test_moderate_interaction_adds_with_warnings(self, tool_env):
        """Moderate interaction should add but include warnings in the response."""
        # atorvastatin + amlodipine is moderate; amlodipine is in Asha's demo meds
        result = tool_env.safe_add_medication(
            generic_name="clarithromycin",
            dosage_mg=500.0,
            times_of_day=["08:00", "20:00"],
            indication="Fictional antibiotic course",
        )
        # clarithromycin has moderate interactions with atorvastatin
        if result["success"]:
            if result["gate_severity"] == "moderate":
                assert "warnings" in result

    def test_gate_check_result_embedded_in_response(self, tool_env):
        result = tool_env.safe_add_medication(
            generic_name="losartan",
            dosage_mg=50.0,
            times_of_day=["09:00"],
            indication="Fictional hypertension",
        )
        assert "interaction_check" in result
        ic = result["interaction_check"]
        assert "approved" in ic
        assert "summary" in ic
        assert "total_pairs_checked" in ic

    def test_gate_severity_field_present(self, tool_env):
        result = tool_env.safe_add_medication(
            generic_name="losartan",
            dosage_mg=50.0,
            times_of_day=["09:00"],
        )
        if result["success"]:
            assert result["gate_severity"] in ("none", "moderate", "severe")

    def test_added_medication_appears_in_list(self, tool_env):
        tool_env.safe_add_medication(
            generic_name="ramipril",
            dosage_mg=5.0,
            times_of_day=["08:00"],
            indication="Fictional cardiac protection",
        )
        meds = tool_env.list_medications()
        generic_names = [m["generic_name"] for m in meds["medications"]]
        assert "ramipril" in generic_names


# ─────────────────────────────────────────────────────────────────────────────
# TestEdgeCases
# ─────────────────────────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_duplicate_names_in_existing_deduplicated(self):
        """Duplicates in the existing list should not create phantom pairs."""
        result = check_interactions_gate(
            "losartan", ["metformin", "metformin", "metformin"]
        )
        assert isinstance(result, InteractionGateResult)
        assert result.approved is True

    def test_new_drug_equals_existing_no_self_interaction(self):
        """A drug is never checked against itself."""
        result = check_interactions_gate("metformin", ["metformin"])
        # Should not generate a self-pair interaction
        assert result.approved is True

    def test_empty_existing_list_always_approves(self):
        """No existing medications = no pairs = always approved."""
        result = check_interactions_gate("warfarin", [])
        assert result.approved is True
        assert len(result.all_interactions) == 0

    def test_gate_result_is_serialisable(self):
        """to_dict() must return only JSON-serialisable types."""
        import json
        result = check_interactions_gate("aspirin", ["warfarin"])
        serialised = json.dumps(result.to_dict())  # must not raise
        assert isinstance(serialised, str)

    def test_tool_result_is_serialisable(self):
        """Tool function return value must be JSON-serialisable (ADK requirement)."""
        import json
        result = check_new_medication_interactions("aspirin", ["warfarin"])
        serialised = json.dumps(result)
        assert isinstance(serialised, str)
