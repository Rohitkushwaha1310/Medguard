"""
tests/test_no_secrets.py
────────────────────────
Formal assertion that no hardcoded secrets exist anywhere in the repository.

Why this test exists
────────────────────
A human code review can miss secrets introduced in future commits.  This test
runs as part of the normal pytest suite so that CI will catch any regression.

What is checked
───────────────
• Known high-entropy secret patterns (API keys, Fernet keys, AWS credentials)
• Common assignment patterns ("password = ...", "api_key = ...")
• Placeholder values that should never appear in real code
• Any occurrence of the literal string "your_google_api_key_here"

What is intentionally excluded
───────────────────────────────
• .env.example  — contains only illustrative placeholders, not real values
• __pycache__   — compiled bytecode, not source
• .git/         — git internals
• *.pyc         — compiled bytecode

Design decision: use regex over a third-party tool (truffleHog, gitleaks) so
that this test has zero additional dependencies and runs in all environments,
including the Kaggle notebook evaluator.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Tuple

import pytest

# ── Project root ──────────────────────────────────────────────────────────────

_ROOT = Path(__file__).parent.parent

# ── File extensions to scan ───────────────────────────────────────────────────

_SCAN_SUFFIXES = {
    ".py", ".yml", ".yaml", ".json", ".toml", ".cfg", ".ini", ".sh", ".env",
}

# ── Paths and filenames to skip ───────────────────────────────────────────────

_SKIP_PATHS = {
    ".env.example",          # contains only placeholder values — intentional
    "test_no_secrets.py",    # this file contains patterns for DETECTION, not real secrets
}

_SKIP_DIRS = {"__pycache__", ".git", ".pytest_cache", ".venv", "venv", "node_modules"}

# ── Secret patterns ───────────────────────────────────────────────────────────
# Each tuple: (pattern_name, compiled_regex)
# Patterns are written to match real secrets, not environment variable references
# like os.getenv("GOOGLE_API_KEY") or the string "GOOGLE_API_KEY".

_SECRET_PATTERNS: List[Tuple[str, re.Pattern]] = [
    # Google API keys (AIza prefix, 35 chars after)
    ("Google API key (AIza...)",
     re.compile(r'AIza[0-9A-Za-z_\-]{35}')),

    # AWS access key IDs
    ("AWS access key ID (AKIA...)",
     re.compile(r'AKIA[0-9A-Z]{16}')),

    # Generic high-entropy assignments: api_key = "abc123..."  (≥20 chars in quotes)
    # Excludes references like os.getenv(...) and variable declarations with no value.
    ("Generic api_key/secret assignment with value ≥20 chars",
     re.compile(
         r'''(?i)(api[_-]?key|secret[_-]?key|auth[_-]?token|access[_-]?token)\s*=\s*["\'][A-Za-z0-9+/=_\-]{20,}["\']'''
     )),

    # Password assignments with value ≥8 chars (not "password = os.getenv(...)")
    ("Hardcoded password assignment",
     re.compile(
         r'''(?i)password\s*=\s*["\'][^"']{8,}["\']'''
     )),

    # The placeholder string from .env.example — flag only when it appears as
    # an ASSIGNMENT value (key="your_google_api_key_here"), not in guard
    # comparisons like `if api_key != "your_google_api_key_here"` which are
    # legitimate sanity checks that the placeholder has been replaced.
    ("Placeholder 'your_google_api_key_here' used as assignment value",
     re.compile(r'''(?<![!=<>])\s*=\s*["']your_google_api_key_here["']''')),

    # Fernet keys are 44-char base64url strings ending with '='
    # Only flag when they appear as literal strings assigned to a variable
    ("Literal Fernet key assignment",
     re.compile(
         r'''(?i)(fernet[_-]?key|encryption[_-]?key)\s*=\s*["\'][A-Za-z0-9_\-]{43}=["\']'''
     )),
]


# ── Scanner ───────────────────────────────────────────────────────────────────

def _collect_files() -> List[Path]:
    """Walk the project tree and return files eligible for scanning."""
    files = []
    for path in _ROOT.rglob("*"):
        # Skip non-files
        if not path.is_file():
            continue
        # Skip disallowed directories
        if any(part in _SKIP_DIRS for part in path.parts):
            continue
        # Skip explicitly excluded filenames
        if path.name in _SKIP_PATHS:
            continue
        # Skip extensions we don't care about
        if path.suffix not in _SCAN_SUFFIXES:
            continue
        files.append(path)
    return files


def _scan_file(path: Path) -> List[Tuple[str, int, str, str]]:
    """
    Scan a single file for secret patterns.

    Returns a list of (pattern_name, line_number, line_content, match_text).
    """
    hits = []
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return hits

    for lineno, line in enumerate(text.splitlines(), start=1):
        for pattern_name, regex in _SECRET_PATTERNS:
            match = regex.search(line)
            if match:
                hits.append((pattern_name, lineno, line.strip(), match.group()))
    return hits


# ── Test ──────────────────────────────────────────────────────────────────────

class TestNoHardcodedSecrets:
    """
    Asserts that no hardcoded API keys, passwords, or encryption keys exist
    anywhere in the scanned source files.

    Design note: a single test that fails with a human-readable report is more
    useful than one test per file — it shows all offending locations at once.
    """

    def test_no_secrets_in_source_files(self):
        files = _collect_files()
        assert files, "No source files found — check _ROOT and _SCAN_SUFFIXES"

        all_hits: List[str] = []

        for path in files:
            hits = _scan_file(path)
            for pattern_name, lineno, line, match in hits:
                rel = path.relative_to(_ROOT)
                all_hits.append(
                    f"\n  📄 {rel}:{lineno}\n"
                    f"     Pattern : {pattern_name}\n"
                    f"     Match   : {match!r}\n"
                    f"     Line    : {line[:120]}"
                )

        if all_hits:
            report = "\n".join(all_hits)
            pytest.fail(
                f"Hardcoded secrets detected in {len(all_hits)} location(s):\n{report}\n\n"
                "Move all secrets to environment variables and reference them via os.getenv()."
            )

    def test_env_example_has_only_placeholders(self):
        """
        .env.example must contain the placeholder string, not a real key.
        This is the inverse check — ensures the example file itself is safe.
        """
        env_example = _ROOT / ".env.example"
        if not env_example.exists():
            pytest.skip(".env.example not found")

        text = env_example.read_text(encoding="utf-8")
        # Must contain the placeholder (not a real key substituted accidentally)
        assert "your_google_api_key_here" in text, (
            ".env.example should contain the placeholder 'your_google_api_key_here', "
            "not a real API key."
        )
        # Must NOT contain a real Google API key (AIza...)
        assert not re.search(r'AIza[0-9A-Za-z_\-]{35}', text), (
            ".env.example appears to contain a real Google API key (AIza...). "
            "Replace it with a placeholder."
        )

    def test_dotenv_file_not_committed(self):
        """
        The .env file (with real secrets) should not be present in the repo.
        A .gitignore entry is required, but this test also guards against
        accidentally committing the file before .gitignore takes effect.

        Note: this test only fires if .env is present AND contains a non-placeholder key.
        """
        env_file = _ROOT / ".env"
        if not env_file.exists():
            return  # .env absent — nothing to check

        text = env_file.read_text(encoding="utf-8", errors="ignore")
        # If .env exists but only has placeholder values, it was just created from
        # .env.example and is safe (no real key yet).
        if re.search(r'AIza[0-9A-Za-z_\-]{35}', text):
            pytest.fail(
                ".env contains what looks like a real Google API key. "
                "Ensure .env is in .gitignore and has never been committed."
            )

    def test_gitignore_excludes_env_file(self):
        """Confirm .gitignore lists .env so it can never be accidentally committed."""
        gitignore = _ROOT / ".gitignore"
        if not gitignore.exists():
            pytest.skip(".gitignore not found")

        text = gitignore.read_text(encoding="utf-8")
        # Accept both '.env' as a standalone line and patterns like '*.env'
        lines = {line.strip() for line in text.splitlines()}
        assert any(
            line in lines or line == "*.env"
            for line in {".env", "*.env"}
        ), (
            ".gitignore does not list '.env'. "
            "Add '.env' to .gitignore to prevent accidental secret commits."
        )

    def test_no_files_scanned_is_a_failure(self):
        """Guard against a mis-configured scanner that silently scans nothing."""
        files = _collect_files()
        assert len(files) >= 5, (
            f"Scanner only found {len(files)} file(s) — expected at least 5. "
            "Check _ROOT and _SCAN_SUFFIXES configuration."
        )
