"""
mcp_server/drug_interaction_server.py
─────────────────────────────────────────────────────────────────────────────
MedGuard — drug-interaction MCP server.

Exposes one MCP tool:

    check_interaction(drug_list: list[str]) -> list[dict]

        Given a list of drug names (1–20 entries), returns all pairwise
        interaction records found in the dataset, sorted by descending
        severity (severe → moderate → none).

        If a pair has no entry in the dataset the absence is NOT returned —
        agents should treat missing data as "unknown", not "safe".

Usage (stdio — used by ADK MCPToolset):
    python mcp_server/drug_interaction_server.py

Usage (optional HTTP mode for Docker/debugging):
    python mcp_server/drug_interaction_server.py --http [--port 8081]

Data source:
    Default: mcp_server/data/interactions.json  (offline, no API key needed)

    ┌──────────────────────────────────────────────────────────────────────┐
    │  SWAP POINT                                                          │
    │                                                                      │
    │  To use a live API instead of the local JSON file, change the        │
    │  `source` argument passed to InteractionIndex() on line marked       │
    │  "── SWAP POINT ──" below.                                           │
    │                                                                      │
    │  Available alternatives (see data_loader.py for setup instructions): │
    │    • RxNavSource()        — free NIH RxNorm Interaction API          │
    │    • OpenFDASource(key)   — free openFDA drug label API              │
    │                                                                      │
    │  No changes to this file's tool interface are required.              │
    └──────────────────────────────────────────────────────────────────────┘

Dependencies:
    mcp>=1.0.0   (installed via requirements.txt)
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from pathlib import Path
from typing import Any, Dict, List

# ── MCP SDK ───────────────────────────────────────────────────────────────────
from mcp.server.fastmcp import FastMCP

# ── Local data layer ──────────────────────────────────────────────────────────
from mcp_server.data_loader import (
    InteractionIndex,
    InteractionRecord,
    LocalJsonSource,
    # RxNavSource,      # ← uncomment to switch to live RxNav API
    # OpenFDASource,    # ← uncomment to switch to live openFDA API
)

# ── Health-check endpoints (HTTP mode only) ───────────────────────────────────
from mcp_server.health import make_health_router

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("drug-interaction-mcp")

# ── Constants ─────────────────────────────────────────────────────────────────
SERVER_NAME = "drug-interaction-mcp"
SERVER_VERSION = "0.1.0"
MAX_DRUG_LIST_SIZE = 20  # guard against combinatorial explosion

_SEVERITY_EMOJI = {
    "severe": "🔴",
    "moderate": "🟡",
    "none": "🟢",
}

# ─────────────────────────────────────────────────────────────────────────────
# Data source initialisation
#
# ── SWAP POINT ────────────────────────────────────────────────────────────────
# Replace `LocalJsonSource()` with `RxNavSource()` or `OpenFDASource(api_key)`
# to use a live drug-interaction API.  The InteractionIndex interface is the
# same regardless of which source you choose.
# ─────────────────────────────────────────────────────────────────────────────
_json_path = Path(
    os.getenv("INTERACTIONS_JSON_PATH", "mcp_server/data/interactions.json")
)
_source = LocalJsonSource(json_path=_json_path)          # ← swap here
_index = InteractionIndex(source=_source)

# ── FastMCP server ─────────────────────────────────────────────────────────────
mcp = FastMCP(name=SERVER_NAME)


# ── Tool definition ───────────────────────────────────────────────────────────

@mcp.tool()
def check_interaction(drug_list: List[str]) -> List[Dict[str, Any]]:
    """
    Check all pairwise drug-drug interactions for a given list of medications.

    For every unique pair (A, B) drawn from *drug_list*, the tool queries the
    interaction dataset and returns a record when one exists.  Pairs not found
    in the dataset are silently omitted — agents should treat absence of data
    as **unknown risk**, not as confirmation of safety.

    Results are sorted by descending severity: severe → moderate → none.

    Parameters
    ----------
    drug_list : list[str]
        Between 2 and 20 drug names (generic or brand).  Names are
        case-insensitive and trimmed automatically.
        Example: ["warfarin", "aspirin", "atorvastatin"]

    Returns
    -------
    list[dict]
        A list of interaction objects, each containing:

        - drug_a (str)       — first drug in the pair (normalised)
        - drug_b (str)       — second drug in the pair (normalised)
        - severity (str)     — "none" | "moderate" | "severe"
        - severity_emoji (str) — visual indicator: 🟢 | 🟡 | 🔴
        - explanation (str)  — plain-language description of the interaction
        - source (str)       — data source that provided this record
        - pair_checked (str) — human-readable "drug_a + drug_b" label

        Returns an empty list if no interactions are found or if fewer than
        two distinct drug names are provided.

    Examples
    --------
    Input:  ["warfarin", "aspirin"]
    Output: [
      {
        "drug_a": "warfarin",
        "drug_b": "aspirin",
        "severity": "severe",
        "severity_emoji": "🔴",
        "explanation": "Warfarin and aspirin together dramatically ...",
        "source": "local-json:interactions.json",
        "pair_checked": "warfarin + aspirin"
      }
    ]
    """
    # ── Input validation ──────────────────────────────────────────────────────
    if not isinstance(drug_list, list):
        logger.warning("check_interaction received non-list input; wrapping it")
        drug_list = [str(drug_list)]

    # Deduplicate and strip while preserving order
    seen: set[str] = set()
    clean: List[str] = []
    for name in drug_list:
        n = str(name).strip().lower()
        if n and n not in seen:
            seen.add(n)
            clean.append(n)

    if len(clean) < 2:
        logger.info("check_interaction: fewer than 2 distinct drugs provided — returning empty")
        return []

    if len(clean) > MAX_DRUG_LIST_SIZE:
        logger.warning(
            "check_interaction: drug_list trimmed from %d to %d entries",
            len(clean),
            MAX_DRUG_LIST_SIZE,
        )
        clean = clean[:MAX_DRUG_LIST_SIZE]

    logger.info("check_interaction: querying %d drugs → %s", len(clean), clean)

    # ── Lookup ────────────────────────────────────────────────────────────────
    records: List[InteractionRecord] = _index.lookup_all_pairs(clean)

    logger.info(
        "check_interaction: found %d interaction records for input %s",
        len(records),
        clean,
    )

    # ── Serialise to dict for MCP response ───────────────────────────────────
    return [
        {
            **record.to_dict(),
            "severity_emoji": _SEVERITY_EMOJI.get(record.severity, "⚪"),
            "pair_checked": f"{record.drug_a} + {record.drug_b}",
        }
        for record in records
    ]


# ── Optional utility tool — list known drugs ─────────────────────────────────

@mcp.tool()
def list_known_drugs() -> Dict[str, Any]:
    """
    Return the list of all drug names present in the interaction dataset.

    Useful for agents to verify whether a drug name is recognised before
    calling check_interaction().

    Returns
    -------
    dict
        - known_drugs (list[str]) — sorted list of drug names in the index
        - total_pairs (int)       — number of interaction pairs in the dataset
        - source (str)            — data source identifier
    """
    drugs = _index.known_drugs()
    return {
        "known_drugs": drugs,
        "total_pairs": len(_index._index),
        "source": _source.source_name,
    }


# ── Entry-point ───────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MedGuard drug-interaction MCP server"
    )
    parser.add_argument(
        "--http",
        action="store_true",
        default=False,
        help="Run in HTTP/SSE mode instead of stdio (for Docker/debugging)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("MCP_HTTP_PORT", "8081")),
        help="Port for HTTP mode (default: 8081)",
    )
    parser.add_argument(
        "--host",
        default=os.getenv("MCP_HTTP_HOST", "0.0.0.0"),
        help="Host for HTTP mode (default: 0.0.0.0)",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    if args.http:
        logger.info(
            "Starting %s v%s in HTTP/SSE mode on %s:%d",
            SERVER_NAME,
            SERVER_VERSION,
            args.host,
            args.port,
        )
        mcp_http = FastMCP(name=SERVER_NAME, host=args.host, port=args.port)
        # Re-register tools on the HTTP instance
        mcp_http._tool_manager = mcp._tool_manager

        # ── Mount health-check endpoints ─────────────────────────────────────
        # /health        — liveness  (docker-compose HEALTHCHECK, Cloud Run liveness)
        # /health/ready  — readiness (Cloud Run startup probe)
        health_router = make_health_router(
            service_name=SERVER_NAME,
            version=SERVER_VERSION,
            readiness_check=lambda: len(_index._index) > 0,
        )
        # FastMCP exposes the underlying Starlette/FastAPI app via .app
        try:
            mcp_http.app.include_router(health_router)
        except AttributeError:
            # Fallback: older FastMCP versions may not expose .app directly
            logger.warning(
                "Could not mount health router — FastMCP version may not "
                "expose .app; /health will not be available"
            )

        mcp_http.run(transport="sse")
    else:
        logger.info(
            "Starting %s v%s in stdio mode (ADK MCPToolset transport)",
            SERVER_NAME,
            SERVER_VERSION,
        )
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
