"""
agents/__init__.py
──────────────────
MedGuard agents package.

Import sub-modules explicitly to get the module object:

    import agents.scheduler_agent as sa            # module
    import agents.interaction_checker_agent as ic  # module
    import agents.notifier_agent as na             # module

Or import the agent objects directly:

    from agents.orchestrator_agent import orchestrator_agent
    from agents.scheduler_agent import scheduler_agent
    from agents.interaction_checker_agent import interaction_checker_agent
    from agents.notifier_agent import notifier_agent

The orchestrator_agent already has the three sub-agents wired as
sub_agents=[...], so importing just orchestrator_agent is sufficient
to run the full system.
"""

# Do NOT re-export agent objects here — tests rely on
# `from agents import scheduler_agent` resolving to the MODULE,
# not the LlmAgent object defined inside it.
