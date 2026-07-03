"""
agents/interaction_checker_agent.py
─────────────────────────────────────────────────────────────────────────────
MedGuard Interaction-Checker sub-agent.

This module has two independent layers, used at different points in the system:

┌────────────────────────────────────────────────────────────────────────────┐
│  LAYER 1 — ADK Agent (interactive, MCP-connected)                         │
│                                                                            │
│  interaction_checker_agent: an ADK Agent wired to the drug-interaction-   │
│  mcp server via MCPToolset + StdioServerParameters.  The Orchestrator      │
│  delegates to this agent for interactive queries ("is drug X safe?").      │
│                                                                            │
│  Tools exposed to the LLM:                                                 │
│    check_new_medication_interactions(new_drug, current_medications)        │
│    check_all_patient_medications(patient_id)                               │
│    get_interaction_detail(drug_a, drug_b)                                  │
│    list_checker_known_drugs()                                              │
└────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────┐
│  LAYER 2 — Programmatic Gate (synchronous, direct Python API)              │
│                                                                            │
│  check_interactions_gate(new_drug, existing_drugs) → InteractionGateResult │
│                                                                            │
│  Called by the Scheduler's safe_add_medication() BEFORE writing to the DB. │
│  Uses the InteractionIndex directly (no subprocess) for speed and          │
│  reliability.  This is the HARD GATE — the LLM cannot bypass it.           │
│                                                                            │
│  Decision logic:                                                           │
│    severity = "severe"   → BLOCKED  (returns approved=False)              │
│    severity = "moderate" → WARN     (returns approved=True, has_warnings)  │
│    severity = "none"     → APPROVE  (returns approved=True, clean)         │
└────────────────────────────────────────────────────────────────────────────┘

Design decisions
────────────────
• Two-layer protection: The Orchestrator enforces "check first" at the LLM
  level via its system instruction.  safe_add_medication enforces it at the
  code level.  Both layers are needed — the code gate can't be bypassed by a
  confused LLM, and the agent layer gives natural-language explanations.

• No subprocess in the gate: Spawning the MCP subprocess per add_medication
  call would add ~300ms latency and a failure mode (subprocess crash).  The
  gate uses the in-process InteractionIndex for O(1) lookups.

• Symmetric pair lookup: check_interactions_gate generates all C(n,2) pairs,
  so it catches every combination, not just the new drug against each existing
  drug individually.  This is important when the existing regimen itself has
  moderate interactions that the new drug could worsen.

• Physician override: safe_add_medication accepts override_severe=True +
  override_reason (non-empty string).  This models a physician explicitly
  acknowledging a risk.  The decision is recorded in the audit log.

• MCPToolset vs direct Python: The ADK agent uses MCPToolset to demonstrate
  the MCP integration (required by the Kaggle brief).  The gate uses the
  direct Python API because it is called from a synchronous tool function.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from google.adk.agents import Agent
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset, StdioConnectionParams, StdioServerParameters

from mcp_server.data_loader import InteractionIndex, InteractionRecord, LocalJsonSource

logger = logging.getLogger(__name__)

# ── Module-level interaction index (gate layer, no subprocess) ────────────────
# Design decision: load once at import time.  The JSON is small (~50 pairs,
# <10 KB) so there is no meaningful startup cost.  A production system with
# a 100k-pair dataset would use an async SQLite-backed index instead.

_INTERACTIONS_JSON = Path(
    os.getenv("INTERACTIONS_JSON_PATH", "mcp_server/data/interactions.json")
)
_source = LocalJsonSource(json_path=_INTERACTIONS_JSON)
_index = InteractionIndex(source=_source)

# ── Severity ordering (used for "worst-pair" aggregation) ─────────────────────
_SEVERITY_RANK = {"none": 0, "moderate": 1, "severe": 2}
_SEVERITY_EMOJI = {"none": "🟢", "moderate": "🟡", "severe": "🔴"}
_SEVERITY_LABEL = {
    "none": "No significant interaction",
    "moderate": "Moderate interaction — monitor closely",
    "severe": "SEVERE interaction — physician review required",
}


# ─────────────────────────────────────────────────────────────────────────────
# LAYER 2 — InteractionGateResult dataclass + check_interactions_gate()
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class InteractionGateResult:
    """
    Structured result returned by the synchronous gate check.

    Attributes
    ----------
    new_drug : str
        The normalised name of the candidate drug being evaluated.
    existing_drugs : list[str]
        Normalised names of the patient's current medications.
    all_interactions : list[dict]
        All pairwise interactions found (sorted worst-first).
    severe_interactions : list[dict]
        Subset of all_interactions where severity == "severe".
    moderate_interactions : list[dict]
        Subset of all_interactions where severity == "moderate".
    approved : bool
        True = may proceed with adding the medication.
        False = addition is blocked (severe interaction found).
    blocked : bool
        True when approved is False.  Convenience inverse.
    overall_severity : str
        Worst severity across all pairs ("none" | "moderate" | "severe").
    summary : str
        One-sentence plain-language summary for LLM context or display.
    checked_pairs : list[str]
        Human-readable "drug_a + drug_b" labels for all checked pairs.
    """

    new_drug: str
    existing_drugs: List[str]
    all_interactions: List[dict] = field(default_factory=list)
    severe_interactions: List[dict] = field(default_factory=list)
    moderate_interactions: List[dict] = field(default_factory=list)
    approved: bool = True
    blocked: bool = False
    overall_severity: str = "none"
    summary: str = ""
    checked_pairs: List[str] = field(default_factory=list)

    @property
    def has_severe(self) -> bool:
        return bool(self.severe_interactions)

    @property
    def has_warnings(self) -> bool:
        return bool(self.moderate_interactions)

    def to_dict(self) -> dict:
        """Serialise to a plain dict suitable for inclusion in an ADK tool response."""
        return {
            "new_drug": self.new_drug,
            "existing_drugs": self.existing_drugs,
            "approved": self.approved,
            "blocked": self.blocked,
            "overall_severity": self.overall_severity,
            "overall_severity_emoji": _SEVERITY_EMOJI.get(self.overall_severity, "⚪"),
            "summary": self.summary,
            "severe_interactions": self.severe_interactions,
            "moderate_interactions": self.moderate_interactions,
            "all_interactions": self.all_interactions,
            "checked_pairs": self.checked_pairs,
            "total_pairs_checked": len(self.checked_pairs),
        }


# ─────────────────────────────────────────────────────────────────────────────
# check_interactions_gate  (Layer 2 — synchronous hard gate)
# ─────────────────────────────────────────────────────────────────────────────
#
# AGENT BOUNDARY: why direct Python instead of the MCP subprocess?
# ──────────────────────────────────────────────────────────
# The INTERACTIVE layer (Layer 1, interaction_checker_agent) uses MCPToolset
# to communicate with the drug-interaction server via a subprocess.  This
# demonstrates the MCP integration required by the Kaggle brief and gives the
# LLM natural-language explanations of interactions.
#
# The GATE layer (Layer 2, this function) uses the InteractionIndex directly:
#
#   ✓ No subprocess latency (~300ms saved per add_medication call)
#   ✓ No failure mode from a crashed MCP subprocess
#   ✓ Synchronous and blocking: guaranteed to run before the DB write
#   ✓ No LLM involved: the gate decision is deterministic, not probabilistic
#
# Symmetric-pair lookup rationale:
# ────────────────────────────────────────────
# This function generates all C(n+1, 2) pairs from [new_drug] + existing_drugs.
# A simpler approach would check only new_drug against each existing drug
# individually.  The symmetric approach is safer: it also rechecks existing
# pairs in case the new drug changes the risk profile of the whole regimen
# (e.g. warfarin + aspirin was already a concern and adding ibuprofen makes
# the warfarin risk worse).
def check_interactions_gate(
    new_drug: str,
    existing_drugs: List[str],
) -> InteractionGateResult:
    """
    Synchronous hard gate: check whether `new_drug` can safely be added to a
    regimen that already includes `existing_drugs`.

    This function is called by safe_add_medication() in scheduler_agent.py
    BEFORE any database write.  It uses the in-process InteractionIndex so
    there is no subprocess latency or failure mode.

    Parameters
    ----------
    new_drug : str
        Generic name of the drug being proposed (case-insensitive).
    existing_drugs : list[str]
        Generic names of the patient's current active medications.

    Returns
    -------
    InteractionGateResult
        approved=True  → addition is safe (or only moderate warnings).
        approved=False → severe interaction found; block the addition.
    """
    normalised_new = new_drug.strip().lower()
    normalised_existing = [d.strip().lower() for d in existing_drugs if d.strip()]

    # All drugs in the combined regimen (new + existing)
    all_drugs = [normalised_new] + normalised_existing

    # Generate all C(n,2) pairs and look each up
    records: List[InteractionRecord] = _index.lookup_all_pairs(all_drugs)

    # Serialise InteractionRecord objects and add emoji
    all_interactions = [
        {
            **rec.to_dict(),
            "severity_emoji": _SEVERITY_EMOJI.get(rec.severity, "⚪"),
            "pair_checked": f"{rec.drug_a} + {rec.drug_b}",
        }
        for rec in records
    ]

    severe = [i for i in all_interactions if i["severity"] == "severe"]
    moderate = [i for i in all_interactions if i["severity"] == "moderate"]

    # Determine overall worst severity
    if severe:
        overall = "severe"
    elif moderate:
        overall = "moderate"
    else:
        overall = "none"

    # Gate decision
    # Design decision: only SEVERE interactions block.  Moderate interactions
    # generate a warning that travels with the add_medication result so the
    # Orchestrator can inform the user, but they do not prevent the addition.
    approved = not bool(severe)
    blocked = bool(severe)

    # Build a concise summary for LLM consumption
    if blocked:
        severe_pairs = ", ".join(i["pair_checked"] for i in severe)
        summary = (
            f"🔴 BLOCKED — Adding '{normalised_new}' creates {len(severe)} severe "
            f"drug interaction(s): {severe_pairs}. "
            f"This medication cannot be added without physician sign-off."
        )
    elif moderate:
        mod_pairs = ", ".join(i["pair_checked"] for i in moderate)
        summary = (
            f"🟡 APPROVED WITH WARNING — {len(moderate)} moderate interaction(s) detected: "
            f"{mod_pairs}. Monitor closely and inform the physician."
        )
    else:
        if existing_drugs:
            summary = (
                f"🟢 APPROVED — No significant interactions found between "
                f"'{normalised_new}' and the patient's current medications."
            )
        else:
            summary = (
                f"🟢 APPROVED — No current medications to check against."
            )

    # Track which pairs were evaluated (including those with no data)
    from itertools import combinations
    checked_pairs = [
        f"{a} + {b}"
        for a, b in combinations(all_drugs, 2)
        if a != b
    ]

    logger.info(
        "check_interactions_gate: new=%r existing=%r → approved=%s severity=%s",
        normalised_new,
        normalised_existing,
        approved,
        overall,
    )

    return InteractionGateResult(
        new_drug=normalised_new,
        existing_drugs=normalised_existing,
        all_interactions=all_interactions,
        severe_interactions=severe,
        moderate_interactions=moderate,
        approved=approved,
        blocked=blocked,
        overall_severity=overall,
        summary=summary,
        checked_pairs=checked_pairs,
    )


# ─────────────────────────────────────────────────────────────────────────────
# LAYER 1 — ADK tool functions (called by the interaction_checker_agent LLM)
# ─────────────────────────────────────────────────────────────────────────────

def check_new_medication_interactions(
    new_drug: str,
    current_medications: List[str],
    patient_id: str = "pt-001",
) -> dict:
    """
    Check whether a newly proposed medication is safe to add given the patient's
    current medication list.  Returns a severity rating, plain-language
    explanation for every interaction found, and an overall approval decision.

    This is the primary tool for the Interaction-Checker agent.  Always call
    this BEFORE recommending that a medication be added to the schedule.

    Decision logic:
    - SEVERE   → Block the addition. Return 'approved': False.
    - MODERATE → Allow but return prominent warnings. Return 'approved': True.
    - NONE     → Clean approval. Return 'approved': True.

    Parameters
    ----------
    new_drug : str
        The proposed new medication (generic name, e.g. "ibuprofen").
    current_medications : list[str]
        The patient's current active medications (generic names).
        Obtain this list from the Scheduler agent's list_medications() tool.
    patient_id : str
        Patient identifier (for audit logging). Default: demo patient pt-001.
    """
    gate = check_interactions_gate(new_drug, current_medications)
    result = gate.to_dict()

    # Enrich with per-interaction plain-language cards for the LLM
    result["interaction_cards"] = _format_interaction_cards(gate.all_interactions)
    result["patient_id"] = patient_id

    # Include physician-readable action items
    result["action_items"] = _build_action_items(gate)

    return result


def check_all_patient_medications(
    current_medications: List[str],
    patient_id: str = "pt-001",
) -> dict:
    """
    Audit the patient's EXISTING medication regimen for interactions — without
    proposing any new drug.  Useful for an initial safety review or periodic check.

    Returns all pairwise interactions found among the current medications,
    sorted by severity.

    Parameters
    ----------
    current_medications : list[str]
        All of the patient's active medications (generic names).
        Obtain via Scheduler agent's list_medications() tool.
    patient_id : str
        Patient identifier. Default: demo patient pt-001.
    """
    if len(current_medications) < 2:
        return {
            "patient_id": patient_id,
            "checked": False,
            "reason": "Need at least 2 medications to check interactions.",
            "interactions": [],
            "summary": "Not enough medications to perform an interaction check.",
        }

    normalised = [d.strip().lower() for d in current_medications]
    records = _index.lookup_all_pairs(normalised)

    interactions = [
        {
            **rec.to_dict(),
            "severity_emoji": _SEVERITY_EMOJI.get(rec.severity, "⚪"),
            "pair_checked": f"{rec.drug_a} + {rec.drug_b}",
        }
        for rec in records
    ]

    severe = [i for i in interactions if i["severity"] == "severe"]
    moderate = [i for i in interactions if i["severity"] == "moderate"]

    if severe:
        summary = (
            f"🔴 {len(severe)} SEVERE interaction(s) found in the current regimen! "
            f"Physician review required immediately."
        )
    elif moderate:
        summary = (
            f"🟡 {len(moderate)} moderate interaction(s) found. "
            f"Monitor the patient and inform the prescriber."
        )
    else:
        summary = "🟢 No significant interactions found in the current regimen."

    return {
        "patient_id": patient_id,
        "medications_checked": normalised,
        "total_pairs_checked": len(list(__import__("itertools").combinations(normalised, 2))),
        "interactions": interactions,
        "severe_count": len(severe),
        "moderate_count": len(moderate),
        "summary": summary,
        "interaction_cards": _format_interaction_cards(interactions),
    }


def get_interaction_detail(drug_a: str, drug_b: str) -> dict:
    """
    Retrieve the detailed interaction record for a specific pair of drugs.

    Use this when you need the full plain-language explanation for a single
    drug pair (e.g. to answer "why can't I take ibuprofen with warfarin?").

    Parameters
    ----------
    drug_a : str
        First drug name (generic, case-insensitive).
    drug_b : str
        Second drug name (generic, case-insensitive).
    """
    record = _index.lookup(drug_a, drug_b)

    if record is None:
        return {
            "drug_a": drug_a.lower().strip(),
            "drug_b": drug_b.lower().strip(),
            "found": False,
            "severity": "unknown",
            "explanation": (
                f"No interaction data found for '{drug_a}' + '{drug_b}' "
                f"in the local dataset. This does NOT mean the combination is safe. "
                f"Consult a pharmacist or use RxNav for comprehensive data."
            ),
            "source": "local-json (no entry)",
            "recommendation": "Consult a pharmacist for up-to-date interaction data.",
        }

    return {
        "drug_a": record.drug_a,
        "drug_b": record.drug_b,
        "found": True,
        "severity": record.severity,
        "severity_emoji": _SEVERITY_EMOJI.get(record.severity, "⚪"),
        "severity_label": _SEVERITY_LABEL.get(record.severity, ""),
        "explanation": record.explanation,
        "source": record.source,
        "recommendation": _severity_to_recommendation(record.severity),
    }


def list_checker_known_drugs() -> dict:
    """
    Return the list of all drug names present in the interaction dataset,
    plus a total pair count.

    Use this to verify whether a drug name is recognised before calling
    check_new_medication_interactions().  If the drug is not in the list,
    the checker will have no data for it — but that does NOT mean it is safe.
    """
    drugs = _index.known_drugs()
    return {
        "known_drugs": drugs,
        "total_drugs": len(drugs),
        "total_pairs": len(_index._index),
        "source": _source.source_name,
        "note": (
            "Drug not in this list? The dataset covers ~50 common pairs. "
            "For comprehensive data, use the RxNavSource or OpenFDASource "
            "(see mcp_server/data_loader.py)."
        ),
    }


# ── Private helpers ────────────────────────────────────────────────────────────

def _format_interaction_cards(interactions: List[dict]) -> List[dict]:
    """Format interaction dicts into human-readable 'cards' for LLM display."""
    cards = []
    for ix in interactions:
        cards.append(
            {
                "pair": ix.get("pair_checked", f"{ix['drug_a']} + {ix['drug_b']}"),
                "severity": ix["severity"],
                "icon": _SEVERITY_EMOJI.get(ix["severity"], "⚪"),
                "label": _SEVERITY_LABEL.get(ix["severity"], ""),
                "explanation": ix.get("explanation", ""),
            }
        )
    return cards


def _build_action_items(gate: InteractionGateResult) -> List[str]:
    """Derive a short list of action items from the gate result."""
    items: List[str] = []
    if gate.blocked:
        items.append(
            "🛑 DO NOT add this medication without a physician's explicit approval."
        )
        for ix in gate.severe_interactions:
            items.append(
                f"• Discuss the {ix['pair_checked']} interaction with the prescriber."
            )
    if gate.has_warnings:
        for ix in gate.moderate_interactions:
            items.append(
                f"• Monitor closely for side-effects related to {ix['pair_checked']}."
            )
    if not items:
        items.append("✅ No special action required — regimen is clear.")
    return items


def _severity_to_recommendation(severity: str) -> str:
    return {
        "severe": (
            "Avoid this combination unless explicitly directed by a physician. "
            "If co-prescribed, ensure close monitoring and have an emergency plan."
        ),
        "moderate": (
            "Use with caution. Inform the prescriber; adjust doses or monitoring "
            "frequency as advised. Do not self-adjust doses."
        ),
        "none": (
            "No special precautions required at standard doses. "
            "Routine monitoring is sufficient."
        ),
    }.get(severity, "Consult a pharmacist for guidance.")


# ─────────────────────────────────────────────────────────────────────────────
# LAYER 1 — ADK Agent definition (MCP-wired)
# ─────────────────────────────────────────────────────────────────────────────

# Design decision: the agent uses MCPToolset so the Kaggle submission
# demonstrates real MCP integration.  The MCPToolset spawns the
# drug-interaction-mcp server as a subprocess using stdio transport.
# For the hard gate (safe_add_medication), we use the direct Python API
# instead, because tool functions must be synchronous.

_MCP_SERVER_SCRIPT = os.getenv(
    "MCP_SERVER_SCRIPT", "mcp_server/drug_interaction_server.py"
)

_SYSTEM_INSTRUCTION = """
You are the Interaction-Checker Agent for MedGuard.

Your sole responsibility is evaluating drug-drug interaction safety:
  - Checking whether a proposed new medication is safe with the patient's
    current regimen BEFORE it is added to the schedule
  - Auditing the patient's full current regimen for any interactions
  - Providing clear, plain-language explanations of any interactions found

Severity levels:
  🔴 SEVERE   — Block the addition. Inform the Orchestrator that approval
                is denied. A physician must review before proceeding.
  🟡 MODERATE — Allow, but attach a prominent warning. Recommend monitoring.
  🟢 NONE     — Approve cleanly.

Always use check_new_medication_interactions() when a new drug is proposed.
Never approve a severe interaction without stating clearly that a physician
must review first.

Do NOT provide medical advice or suggest alternative medications.
Do NOT interpret clinical symptoms.
Always recommend the patient or caregiver consult a pharmacist or physician
for any decision about changing medications.
""".strip()

interaction_checker_agent = Agent(
    name="interaction_checker_agent",
    model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
    description=(
        "Evaluates drug-drug interaction safety before any new medication is "
        "added to the patient's schedule. Uses an offline MCP-backed drug "
        "interaction dataset. Returns severity ratings and plain-language "
        "explanations. Blocks additions that would create severe interactions."
    ),
    instruction=_SYSTEM_INSTRUCTION,
    tools=[
        check_new_medication_interactions,
        check_all_patient_medications,
        get_interaction_detail,
        list_checker_known_drugs,
        McpToolset(
            connection_params=StdioConnectionParams(
                server_params=StdioServerParameters(
                    command="python",
                    args=[_MCP_SERVER_SCRIPT],
                    env={
                        **os.environ,
                        "INTERACTIONS_JSON_PATH": str(_INTERACTIONS_JSON),
                    },
                )
            )
        ),
    ],
)
