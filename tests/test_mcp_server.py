"""
tests/test_mcp_server.py
────────────────────────
Unit tests for the drug-interaction MCP server layer.

Tests cover:
  • LocalJsonSource loads and parses the dataset correctly
  • InteractionIndex builds a symmetric lookup table
  • check_interaction() tool logic (via direct function call, no network)
  • Edge cases: single drug, unknown drug, duplicate names, large list
"""

from __future__ import annotations

import pytest
from pathlib import Path

# ── Import the data layer and tool directly (no MCP subprocess needed) ────────
from mcp_server.data_loader import (
    InteractionIndex,
    InteractionRecord,
    LocalJsonSource,
)
from mcp_server.drug_interaction_server import check_interaction, list_known_drugs


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def index() -> InteractionIndex:
    """Load the real local JSON dataset once for the test module."""
    source = LocalJsonSource()
    return InteractionIndex(source=source)


# ── LocalJsonSource tests ─────────────────────────────────────────────────────

class TestLocalJsonSource:
    def test_loads_without_error(self):
        source = LocalJsonSource()
        records = source.load_all()
        assert isinstance(records, list)
        assert len(records) > 0, "Dataset should contain at least one record"

    def test_all_records_have_required_fields(self):
        source = LocalJsonSource()
        for record in source.load_all():
            assert isinstance(record.drug_a, str) and record.drug_a
            assert isinstance(record.drug_b, str) and record.drug_b
            assert record.severity in {"none", "moderate", "severe"}
            assert isinstance(record.explanation, str) and record.explanation

    def test_names_are_normalised_to_lowercase(self):
        source = LocalJsonSource()
        for record in source.load_all():
            assert record.drug_a == record.drug_a.lower()
            assert record.drug_b == record.drug_b.lower()

    def test_dataset_has_at_least_30_pairs(self):
        source = LocalJsonSource()
        records = source.load_all()
        assert len(records) >= 30, (
            f"Expected ≥30 interaction pairs, found {len(records)}"
        )

    def test_custom_path_raises_on_missing_file(self):
        source = LocalJsonSource(json_path=Path("/nonexistent/path.json"))
        with pytest.raises(FileNotFoundError):
            source.load_all()


# ── InteractionIndex tests ────────────────────────────────────────────────────

class TestInteractionIndex:
    def test_known_severe_interaction_found(self, index):
        result = index.lookup("warfarin", "aspirin")
        assert result is not None
        assert result.severity == "severe"

    def test_lookup_is_symmetric(self, index):
        """(aspirin, warfarin) should return the same record as (warfarin, aspirin)."""
        forward = index.lookup("warfarin", "aspirin")
        backward = index.lookup("aspirin", "warfarin")
        assert forward is not None
        assert backward is not None
        assert forward.severity == backward.severity

    def test_lookup_is_case_insensitive(self, index):
        result = index.lookup("WARFARIN", "ASPIRIN")
        assert result is not None
        assert result.severity == "severe"

    def test_lookup_strips_whitespace(self, index):
        result = index.lookup("  warfarin  ", "  aspirin  ")
        assert result is not None

    def test_unknown_pair_returns_none(self, index):
        result = index.lookup("unicornium", "dragonase")
        assert result is None

    def test_none_severity_pair_exists(self, index):
        """Safe combinations are stored with severity='none'."""
        result = index.lookup("metformin", "amlodipine")
        assert result is not None
        assert result.severity == "none"

    def test_lookup_all_pairs_returns_sorted_by_severity(self, index):
        """Severe interactions should appear before moderate, then none."""
        drugs = ["warfarin", "aspirin", "atorvastatin", "metformin", "amlodipine"]
        results = index.lookup_all_pairs(drugs)
        severities = [r.severity for r in results]
        rank = {"severe": 2, "moderate": 1, "none": 0}
        ranked = [rank[s] for s in severities]
        assert ranked == sorted(ranked, reverse=True), (
            f"Results not sorted by severity: {severities}"
        )

    def test_single_drug_returns_empty(self, index):
        results = index.lookup_all_pairs(["warfarin"])
        assert results == []

    def test_known_drugs_includes_dataset_entries(self, index):
        drugs = index.known_drugs()
        assert "warfarin" in drugs
        assert "aspirin" in drugs
        assert "metformin" in drugs


# ── check_interaction tool tests ──────────────────────────────────────────────

class TestCheckInteractionTool:
    def test_severe_pair_detected(self):
        result = check_interaction(["warfarin", "aspirin"])
        assert len(result) >= 1
        severities = {r["severity"] for r in result}
        assert "severe" in severities

    def test_result_schema_is_correct(self):
        result = check_interaction(["warfarin", "aspirin"])
        assert len(result) > 0
        record = result[0]
        expected_keys = {
            "drug_a", "drug_b", "severity", "severity_emoji",
            "explanation", "source", "pair_checked"
        }
        assert expected_keys.issubset(record.keys())

    def test_severity_emoji_mapping(self):
        result = check_interaction(["warfarin", "aspirin"])
        severe_records = [r for r in result if r["severity"] == "severe"]
        assert all(r["severity_emoji"] == "🔴" for r in severe_records)

    def test_moderate_interaction_detected(self):
        result = check_interaction(["warfarin", "atorvastatin"])
        assert len(result) >= 1
        assert result[0]["severity"] == "moderate"

    def test_three_drug_list_generates_pairs(self):
        """For ["warfarin", "aspirin", "atorvastatin"], all three pairs are checked."""
        result = check_interaction(["warfarin", "aspirin", "atorvastatin"])
        # We expect at least the warfarin+aspirin (severe) pair
        assert len(result) >= 1

    def test_no_interaction_pair_returns_none_severity(self):
        result = check_interaction(["metformin", "amlodipine"])
        assert len(result) >= 1
        assert result[0]["severity"] == "none"

    def test_single_drug_returns_empty(self):
        result = check_interaction(["warfarin"])
        assert result == []

    def test_empty_list_returns_empty(self):
        result = check_interaction([])
        assert result == []

    def test_duplicate_drugs_deduplicated(self):
        """Duplicate entries should be collapsed to unique drugs."""
        result_dedup = check_interaction(["warfarin", "warfarin", "aspirin"])
        result_normal = check_interaction(["warfarin", "aspirin"])
        assert len(result_dedup) == len(result_normal)

    def test_case_insensitive_input(self):
        result = check_interaction(["WARFARIN", "ASPIRIN"])
        assert len(result) >= 1
        assert result[0]["severity"] == "severe"

    def test_unknown_drugs_return_empty(self):
        result = check_interaction(["unicornium", "dragonase"])
        assert result == []

    def test_large_list_capped_at_max(self):
        """Lists longer than MAX_DRUG_LIST_SIZE should not raise an error."""
        big_list = [f"drug_{i}" for i in range(25)]
        result = check_interaction(big_list)
        assert isinstance(result, list)

    def test_pair_checked_label_format(self):
        result = check_interaction(["warfarin", "aspirin"])
        assert len(result) > 0
        assert " + " in result[0]["pair_checked"]


# ── list_known_drugs tool tests ───────────────────────────────────────────────

class TestListKnownDrugsTool:
    def test_returns_expected_structure(self):
        result = list_known_drugs()
        assert "known_drugs" in result
        assert "total_pairs" in result
        assert "source" in result

    def test_known_drugs_is_sorted_list(self):
        result = list_known_drugs()
        drugs = result["known_drugs"]
        assert drugs == sorted(drugs)

    def test_total_pairs_matches_dataset(self):
        result = list_known_drugs()
        assert result["total_pairs"] >= 30

    def test_warfarin_in_known_drugs(self):
        result = list_known_drugs()
        assert "warfarin" in result["known_drugs"]
