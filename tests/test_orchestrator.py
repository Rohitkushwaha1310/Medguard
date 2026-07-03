"""
tests/test_orchestrator.py
──────────────────────────
Unit tests for the Orchestrator agent tools.

These tests cover the orchestrator's OWN tools (session management, health
check, routing guide, intent logging).  End-to-end ADK routing tests are NOT
included here — those require a live Gemini API key and are run manually via
`python main.py --demo`.

Covered:
  TestSessionTools        — get_session_context, set_active_patient
  TestSystemHealthCheck   — component detection, overall status
  TestRoutingGuide        — structure and completeness
  TestIntentLog           — log_intent accumulation, bounded size
  TestOrchestratorWiring  — agent has correct sub_agents and tools registered
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).parent.parent


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def reset_session_state():
    """Reset the orchestrator's module-level session state before each test."""
    from agents import orchestrator as orch
    orch._session_state.clear()
    orch._session_state.update({
        "patient_id": "pt-001",
        "session_start_utc": "2024-06-21T00:00:00+00:00",
        "message_count": 0,
        "last_intent": "unknown",
        "intent_log": [],
    })
    yield
    orch._session_state.clear()


# ─────────────────────────────────────────────────────────────────────────────
# TestSessionTools
# ─────────────────────────────────────────────────────────────────────────────

class TestSessionTools:
    def test_get_session_context_returns_dict(self):
        from agents.orchestrator import get_session_context
        ctx = get_session_context()
        assert isinstance(ctx, dict)

    def test_get_session_context_has_required_keys(self):
        from agents.orchestrator import get_session_context
        ctx = get_session_context()
        required = {
            "active_patient_id", "session_start_utc",
            "elapsed_minutes", "message_count",
            "last_intent", "recent_intents",
        }
        assert required.issubset(ctx.keys())

    def test_get_session_context_default_patient(self):
        from agents.orchestrator import get_session_context
        ctx = get_session_context()
        assert ctx["active_patient_id"] == "pt-001"

    def test_get_session_context_elapsed_minutes_non_negative(self):
        from agents.orchestrator import get_session_context
        ctx = get_session_context()
        assert ctx["elapsed_minutes"] >= 0

    def test_get_session_context_recent_intents_is_list(self):
        from agents.orchestrator import get_session_context
        ctx = get_session_context()
        assert isinstance(ctx["recent_intents"], list)

    def test_set_active_patient_returns_success(self):
        from agents.orchestrator import set_active_patient
        result = set_active_patient("pt-002")
        assert result["success"] is True
        assert result["active_patient_id"] == "pt-002"

    def test_set_active_patient_updates_context(self):
        from agents.orchestrator import set_active_patient, get_session_context
        set_active_patient("pt-002")
        ctx = get_session_context()
        assert ctx["active_patient_id"] == "pt-002"

    def test_set_active_patient_demo_default(self):
        from agents.orchestrator import set_active_patient, get_session_context
        set_active_patient("pt-001")
        ctx = get_session_context()
        assert ctx["active_patient_id"] == "pt-001"


# ─────────────────────────────────────────────────────────────────────────────
# TestSystemHealthCheck
# ─────────────────────────────────────────────────────────────────────────────

class TestSystemHealthCheck:
    def test_returns_dict_with_overall(self):
        from agents.orchestrator import system_health_check
        result = system_health_check()
        assert "overall" in result
        assert result["overall"] in ("healthy", "degraded", "down")

    def test_returns_components_dict(self):
        from agents.orchestrator import system_health_check
        result = system_health_check()
        assert "components" in result
        assert isinstance(result["components"], dict)

    def test_components_include_medications_db(self):
        from agents.orchestrator import system_health_check
        result = system_health_check()
        assert "medications_db" in result["components"]

    def test_components_include_demo_patients_json(self):
        from agents.orchestrator import system_health_check
        result = system_health_check()
        assert "demo_patients_json" in result["components"]

    def test_components_include_interactions_dataset(self):
        from agents.orchestrator import system_health_check
        result = system_health_check()
        assert "interactions_dataset" in result["components"]

    def test_components_include_gemini_api_key(self):
        from agents.orchestrator import system_health_check
        result = system_health_check()
        assert "gemini_api_key" in result["components"]

    def test_api_key_not_logged(self):
        """The API key value must never appear in the health check output."""
        from agents.orchestrator import system_health_check
        import json
        result = system_health_check()
        output_str = json.dumps(result)
        # The key should not be in the output (note: in CI there may be no key set)
        api_key = os.getenv("GOOGLE_API_KEY", "")
        if api_key and len(api_key) > 10:
            assert api_key not in output_str, "API key value leaked into health check!"

    def test_summary_field_present(self):
        from agents.orchestrator import system_health_check
        result = system_health_check()
        assert "summary" in result
        assert len(result["summary"]) > 5

    def test_health_check_with_missing_interactions_json(self, monkeypatch):
        monkeypatch.setenv("INTERACTIONS_JSON_PATH", "/tmp/does_not_exist_xyz.json")
        from agents.orchestrator import system_health_check
        result = system_health_check()
        assert result["components"]["interactions_dataset"]["status"] == "missing"
        assert result["overall"] in ("degraded", "down")

    def test_health_check_demo_patients_ok(self, monkeypatch):
        monkeypatch.setenv("DEMO_PATIENTS_FILE", str(_PROJECT_ROOT / "data" / "demo_patients.json"))
        from agents.orchestrator import system_health_check
        result = system_health_check()
        assert result["components"]["demo_patients_json"]["status"] == "ok"

    def test_result_is_json_serialisable(self):
        import json
        from agents.orchestrator import system_health_check
        result = system_health_check()
        serialised = json.dumps(result)
        assert isinstance(serialised, str)


# ─────────────────────────────────────────────────────────────────────────────
# TestRoutingGuide
# ─────────────────────────────────────────────────────────────────────────────

class TestRoutingGuide:
    def test_returns_routing_rules_list(self):
        from agents.orchestrator import get_routing_guide
        guide = get_routing_guide()
        assert "routing_rules" in guide
        assert isinstance(guide["routing_rules"], list)

    def test_at_least_8_routing_rules(self):
        from agents.orchestrator import get_routing_guide
        guide = get_routing_guide()
        assert len(guide["routing_rules"]) >= 8

    def test_each_rule_has_required_keys(self):
        from agents.orchestrator import get_routing_guide
        guide = get_routing_guide()
        required = {"intent", "examples", "route_to", "tool"}
        for rule in guide["routing_rules"]:
            assert required.issubset(rule.keys()), (
                f"Rule missing keys: {required - rule.keys()}"
            )

    def test_add_medication_route_includes_interaction_checker(self):
        from agents.orchestrator import get_routing_guide
        guide = get_routing_guide()
        add_rules = [
            r for r in guide["routing_rules"]
            if "add" in r["intent"].lower() or "medication" in r["intent"].lower()
        ]
        assert len(add_rules) >= 1
        for rule in add_rules:
            assert "interaction_checker" in rule["route_to"].lower(), (
                "ADD MEDICATION route must include interaction_checker_agent"
            )

    def test_safety_overrides_present(self):
        from agents.orchestrator import get_routing_guide
        guide = get_routing_guide()
        assert "safety_overrides" in guide
        assert len(guide["safety_overrides"]) >= 1

    def test_guide_is_json_serialisable(self):
        import json
        from agents.orchestrator import get_routing_guide
        guide = get_routing_guide()
        json.dumps(guide)  # must not raise


# ─────────────────────────────────────────────────────────────────────────────
# TestIntentLog
# ─────────────────────────────────────────────────────────────────────────────

class TestIntentLog:
    def test_log_intent_returns_logged_true(self):
        from agents.orchestrator import log_intent
        result = log_intent("dose_confirmation", "scheduler_agent")
        assert result["logged"] is True

    def test_log_intent_stores_intent(self):
        from agents.orchestrator import log_intent, get_session_context
        log_intent("adherence_query", "scheduler_agent")
        ctx = get_session_context()
        assert ctx["last_intent"] == "adherence_query"

    def test_log_intent_increments_message_count(self):
        from agents.orchestrator import log_intent, get_session_context
        before = get_session_context()["message_count"]
        log_intent("test_intent", "test_agent")
        after = get_session_context()["message_count"]
        assert after == before + 1

    def test_log_intent_appears_in_recent_intents(self):
        from agents.orchestrator import log_intent, get_session_context
        log_intent("refill_query", "scheduler_agent")
        ctx = get_session_context()
        intents = [e["intent"] for e in ctx["recent_intents"]]
        assert "refill_query" in intents

    def test_multiple_intents_accumulate(self):
        from agents.orchestrator import log_intent, get_session_context
        for intent in ["a", "b", "c"]:
            log_intent(intent, "test_agent")
        ctx = get_session_context()
        logged = [e["intent"] for e in ctx["recent_intents"]]
        for intent in ["a", "b", "c"]:
            assert intent in logged

    def test_recent_intents_capped_at_5(self):
        """get_session_context only returns last 5 intents."""
        from agents.orchestrator import log_intent, get_session_context
        for i in range(10):
            log_intent(f"intent_{i}", "agent")
        ctx = get_session_context()
        assert len(ctx["recent_intents"]) <= 5

    def test_intent_log_bounded_at_50(self):
        """Full intent log is capped at 50 entries."""
        from agents.orchestrator import log_intent
        from agents import orchestrator as orch
        for i in range(60):
            log_intent(f"intent_{i}", "agent")
        assert len(orch._session_state["intent_log"]) <= 50

    def test_intent_log_entry_has_timestamp(self):
        from agents.orchestrator import log_intent
        from agents import orchestrator as orch
        log_intent("test", "test_agent")
        entry = orch._session_state["intent_log"][-1]
        assert "timestamp_utc" in entry
        assert "T" in entry["timestamp_utc"]


# ─────────────────────────────────────────────────────────────────────────────
# TestOrchestratorWiring
# ─────────────────────────────────────────────────────────────────────────────

class TestOrchestratorWiring:
    def test_orchestrator_agent_exists(self):
        from agents.orchestrator import orchestrator_agent
        assert orchestrator_agent is not None

    def test_orchestrator_has_three_sub_agents(self):
        from agents.orchestrator import orchestrator_agent
        assert len(orchestrator_agent.sub_agents) == 3

    def test_sub_agent_names(self):
        from agents.orchestrator import orchestrator_agent
        names = {a.name for a in orchestrator_agent.sub_agents}
        assert "scheduler_agent" in names
        assert "interaction_checker_agent" in names
        assert "notifier_agent" in names

    def test_orchestrator_has_session_tools(self):
        from agents.orchestrator import orchestrator_agent
        # ADK stores tools as a list of callables or FunctionTool objects
        tool_names = {
            (t.name if hasattr(t, "name") else getattr(t, "__name__", ""))
            for t in orchestrator_agent.tools
        }
        expected = {
            "get_session_context", "set_active_patient",
            "system_health_check", "get_routing_guide", "log_intent",
        }
        assert expected.issubset(tool_names), (
            f"Missing tools: {expected - tool_names}"
        )

    def test_orchestrator_name(self):
        from agents.orchestrator import orchestrator_agent
        assert orchestrator_agent.name == "medguard_orchestrator"

    def test_package_init_exports_orchestrator(self):
        from agents import orchestrator_agent as oa
        assert oa is not None

    def test_package_init_exports_all_agents(self):
        from agents import (
            orchestrator_agent,
            scheduler_agent,
            interaction_checker_agent,
            notifier_agent,
        )
        for agent in (orchestrator_agent, scheduler_agent,
                      interaction_checker_agent, notifier_agent):
            assert agent is not None

    def test_scheduler_not_in_orchestrator_tools(self):
        """Orchestrator tools must NOT include direct data-access tools."""
        from agents.orchestrator import orchestrator_agent
        tool_names = {
            (t.name if hasattr(t, "name") else getattr(t, "__name__", ""))
            for t in orchestrator_agent.tools
        }
        # These belong to sub-agents, NOT the orchestrator
        data_tools = {
            "get_today_schedule", "mark_dose_taken", "mark_dose_missed",
            "check_interactions_gate", "send_caregiver_escalation",
        }
        leaked = data_tools & tool_names
        assert not leaked, (
            f"Data-access tools leaked into orchestrator: {leaked}. "
            "Orchestrator must only have session-management tools."
        )
