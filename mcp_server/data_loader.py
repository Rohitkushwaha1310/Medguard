"""
mcp_server/data_loader.py
─────────────────────────────────────────────────────────────────────────────
Abstract drug-interaction data source and its concrete implementations.

┌─────────────────────────────────────────────────────────────────────────┐
│  SWAP POINT                                                             │
│                                                                         │
│  To replace the local JSON dataset with a live API, implement a new     │
│  subclass of DrugInteractionSource and pass an instance of it to        │
│  InteractionIndex.__init__().                                           │
│                                                                         │
│  Two ready-to-extend stubs are provided below:                          │
│    • RxNavSource  — https://rxnav.nlm.nih.gov/RxNormAPIs.html          │
│    • OpenFDASource — https://open.fda.gov/apis/drug/label/             │
│                                                                         │
│  No changes to drug_interaction_server.py or interaction_tool.py are   │
│  required — only the source object passed to InteractionIndex changes.  │
└─────────────────────────────────────────────────────────────────────────┘
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ── Domain types ──────────────────────────────────────────────────────────────

class InteractionRecord:
    """
    A single resolved drug-drug interaction.

    Attributes
    ----------
    drug_a, drug_b : str
        Normalised (lowercase, stripped) drug names.
    severity : str
        One of "none" | "moderate" | "severe".
    explanation : str
        Plain-language description suitable for direct display to patients/agents.
    source : str
        Identifies which data source produced this record (useful for audit).
    """

    __slots__ = ("drug_a", "drug_b", "severity", "explanation", "source")

    SEVERITY_RANK: Dict[str, int] = {"none": 0, "moderate": 1, "severe": 2}

    def __init__(
        self,
        drug_a: str,
        drug_b: str,
        severity: str,
        explanation: str,
        source: str = "unknown",
    ) -> None:
        self.drug_a = drug_a
        self.drug_b = drug_b
        self.severity = severity
        self.explanation = explanation
        self.source = source

    def to_dict(self) -> Dict:
        return {
            "drug_a": self.drug_a,
            "drug_b": self.drug_b,
            "severity": self.severity,
            "explanation": self.explanation,
            "source": self.source,
        }

    @property
    def severity_rank(self) -> int:
        return self.SEVERITY_RANK.get(self.severity, -1)

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"InteractionRecord({self.drug_a!r} + {self.drug_b!r}, "
            f"severity={self.severity!r})"
        )


# ── Abstract base — the swap point ────────────────────────────────────────────

class DrugInteractionSource(ABC):
    """
    Abstract interface for a drug-interaction data source.

    Concrete implementations must override `load_all()`.  The rest of the
    system only depends on this interface, so swapping implementations
    requires zero changes outside this file.
    """

    @abstractmethod
    def load_all(self) -> List[InteractionRecord]:
        """
        Return every interaction record available from this source.

        The caller (InteractionIndex) builds an in-memory index from the
        returned list on startup.  For live-API sources this is called once
        per server start; implement caching inside the source if desired.

        Returns
        -------
        list[InteractionRecord]
            All known interaction pairs (including "none" severity entries).
        """
        ...

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Human-readable identifier for audit logging."""
        ...


# ── Concrete implementation 1 — local JSON (current) ─────────────────────────

class LocalJsonSource(DrugInteractionSource):
    """
    Loads drug interactions from a local JSON file.

    This is the default source used for the MedGuard demo.
    The JSON file path is configured via the INTERACTIONS_JSON_PATH
    environment variable (default: mcp_server/data/interactions.json).

    ── SWAP POINT ─────────────────────────────────────────────────────────────
    Replace this class with RxNavSource or OpenFDASource (see below) to use a
    live API.  Pass the new instance to InteractionIndex() in server.py.
    ───────────────────────────────────────────────────────────────────────────
    """

    DEFAULT_PATH = Path(__file__).parent / "data" / "interactions.json"

    def __init__(self, json_path: Optional[Path] = None) -> None:
        self._path = Path(json_path) if json_path else self.DEFAULT_PATH

    @property
    def source_name(self) -> str:
        return f"local-json:{self._path.name}"

    def load_all(self) -> List[InteractionRecord]:
        logger.info("LocalJsonSource: loading interactions from %s", self._path)
        with open(self._path, encoding="utf-8") as fh:
            raw = json.load(fh)

        records: List[InteractionRecord] = []
        for entry in raw:
            # Skip the metadata object (has no drug_a/drug_b keys)
            if "_meta" in entry or "drug_a" not in entry:
                continue
            records.append(
                InteractionRecord(
                    drug_a=entry["drug_a"].strip().lower(),
                    drug_b=entry["drug_b"].strip().lower(),
                    severity=entry.get("severity", "none"),
                    explanation=entry.get("explanation", ""),
                    source=self.source_name,
                )
            )
        logger.info("LocalJsonSource: loaded %d interaction records", len(records))
        return records


# ── Concrete implementation 2 — RxNav (stub) ─────────────────────────────────

class RxNavSource(DrugInteractionSource):
    """
    STUB — live RxNav drug-interaction API source.

    ── HOW TO ACTIVATE ─────────────────────────────────────────────────────────
    1.  pip install httpx
    2.  Implement the `load_all()` method below using the RxNorm Interaction API:
        GET https://rxnav.nlm.nih.gov/REST/interaction/list.json?rxcuis=<ids>
    3.  Map RxNav severity strings ("high", "moderate", "low") to
        ("severe", "moderate", "none") to stay consistent with the schema.
    4.  Pass RxNavSource() to InteractionIndex() in drug_interaction_server.py.
    ─────────────────────────────────────────────────────────────────────────────

    No API key is required — RxNav is a free NIH public API.
    Documentation: https://rxnav.nlm.nih.gov/InteractionAPIs.html
    """

    BASE_URL = "https://rxnav.nlm.nih.gov/REST"

    @property
    def source_name(self) -> str:
        return "rxnav-live"

    def load_all(self) -> List[InteractionRecord]:
        # ── SWAP POINT — implement live RxNav lookup here ──────────────────
        raise NotImplementedError(
            "RxNavSource is a stub.  Implement load_all() using the RxNorm "
            "Interaction API at https://rxnav.nlm.nih.gov/InteractionAPIs.html"
        )


# ── Concrete implementation 3 — openFDA (stub) ───────────────────────────────

class OpenFDASource(DrugInteractionSource):
    """
    STUB — live openFDA drug label API source.

    ── HOW TO ACTIVATE ─────────────────────────────────────────────────────────
    1.  Request a free API key at https://open.fda.gov/apis/authentication/
    2.  Set OPENFDA_API_KEY in your .env file.
    3.  Implement load_all() using the drug label endpoint:
        GET https://api.fda.gov/drug/label.json?search=drug_interactions:<name>
    4.  Parse the "drug_interactions" free-text field and classify severity.
    5.  Pass OpenFDASource(api_key=os.getenv("OPENFDA_API_KEY")) to
        InteractionIndex() in drug_interaction_server.py.
    ─────────────────────────────────────────────────────────────────────────────

    Documentation: https://open.fda.gov/apis/drug/label/
    """

    BASE_URL = "https://api.fda.gov/drug/label.json"

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._api_key = api_key  # optional for low-rate requests

    @property
    def source_name(self) -> str:
        return "openfda-live"

    def load_all(self) -> List[InteractionRecord]:
        # ── SWAP POINT — implement live openFDA lookup here ───────────────
        raise NotImplementedError(
            "OpenFDASource is a stub.  Implement load_all() using the openFDA "
            "drug label API at https://open.fda.gov/apis/drug/label/"
        )


# ── Index — normalised in-memory lookup table ─────────────────────────────────

class InteractionIndex:
    """
    Builds and queries an in-memory lookup table from a DrugInteractionSource.

    Key design decisions
    ──────────────────────
    • Symmetric lookup: (warfarin, aspirin) == (aspirin, warfarin).
    • Keys are normalised to lowercase stripped strings.
    • The index is populated once at server start and held in RAM.
      For very large datasets (>100 k pairs) consider SQLite or a trie.
    """

    def __init__(self, source: DrugInteractionSource) -> None:
        self._source = source
        # index key: frozenset({drug_a, drug_b}) → InteractionRecord
        self._index: Dict[frozenset, InteractionRecord] = {}
        self._build_index()

    def _build_index(self) -> None:
        records = self._source.load_all()
        for record in records:
            key = frozenset({record.drug_a, record.drug_b})
            # Keep the higher-severity record if duplicates exist
            existing = self._index.get(key)
            if existing is None or record.severity_rank > existing.severity_rank:
                self._index[key] = record
        logger.info(
            "InteractionIndex: indexed %d unique drug pairs from '%s'",
            len(self._index),
            self._source.source_name,
        )

    @staticmethod
    def _normalise(name: str) -> str:
        return name.strip().lower()

    def lookup(self, drug_a: str, drug_b: str) -> Optional[InteractionRecord]:
        """
        Look up a single drug pair.  Returns None if not in the dataset.
        """
        key = frozenset({self._normalise(drug_a), self._normalise(drug_b)})
        return self._index.get(key)

    def lookup_all_pairs(
        self, drug_names: List[str]
    ) -> List[InteractionRecord]:
        """
        Return all recorded interactions among every pair in *drug_names*.

        Generates C(n, 2) pairs (combinations, not permutations) and returns
        only the pairs found in the index.  Pairs with no data are silently
        omitted — agents should treat absence of data as "unknown", not "safe".
        """
        from itertools import combinations

        results: List[InteractionRecord] = []
        normalised = [self._normalise(d) for d in drug_names]

        for a, b in combinations(normalised, 2):
            if a == b:
                continue
            record = self.lookup(a, b)
            if record is not None:
                results.append(record)

        # Sort by descending severity so agents see the worst risks first
        results.sort(key=lambda r: r.severity_rank, reverse=True)
        return results

    def known_drugs(self) -> List[str]:
        """Return a sorted list of all drug names present in the index."""
        names: set[str] = set()
        for record in self._index.values():
            names.add(record.drug_a)
            names.add(record.drug_b)
        return sorted(names)
