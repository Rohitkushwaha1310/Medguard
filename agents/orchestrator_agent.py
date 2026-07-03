"""
agents/orchestrator_agent.py
─────────────────────────────────────────────────────────────────────────────
MedGuard root orchestrator — public entry-point re-exported from
agents/orchestrator.py.

This module provides the canonical import path expected by the project:

    from agents.orchestrator_agent import orchestrator_agent

Architecture
────────────
                    ┌─────────────────────────────┐
                    │      orchestrator_agent      │
                    │  (ADK root agent — this file)│
                    │                              │
                    │  tools: session metadata only│
                    │  never: raw patient data     │
                    └───────────┬─────────────────┘
                                │ delegates via ADK sub-agents
               ┌────────────────┼─────────────────┐
               ▼                ▼                  ▼
   ┌──────────────────┐ ┌──────────────┐ ┌─────────────────┐
   │ scheduler_agent  │ │ interaction  │ │  notifier_agent │
   │                  │ │ _checker     │ │                 │
   │ schedule / doses │ │ drug safety  │ │ reminders /     │
   │ adherence refill │ │ MCP-backed   │ │ escalation      │
   └──────────────────┘ └──────────────┘ └─────────────────┘

Routing rules (enforced in system instruction + code):
  • SCHEDULE / ADHERENCE / REFILL queries → scheduler_agent
  • DOSE CONFIRMATION (taken/missed)      → scheduler_agent
                                            + notifier_agent for missed doses
  • ADD MEDICATION                        → interaction_checker_agent FIRST
                                            then scheduler_agent.safe_add_medication
  • INTERACTION queries                   → interaction_checker_agent
  • REMINDERS / ESCALATION               → notifier_agent

All session-level tools (get_session_context, set_active_patient,
system_health_check, get_routing_guide, log_intent) are defined in
agents/orchestrator.py and wired here via re-export.
"""

# Re-export the fully-wired orchestrator agent and its session tools so
# that callers can import from either agents.orchestrator or here.
from agents.orchestrator import (
    orchestrator_agent,
    get_session_context,
    set_active_patient,
    system_health_check,
    get_routing_guide,
    log_intent,
)

__all__ = [
    "orchestrator_agent",
    "get_session_context",
    "set_active_patient",
    "system_health_check",
    "get_routing_guide",
    "log_intent",
]
