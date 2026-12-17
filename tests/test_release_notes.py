"""Release notes come from CHANGELOG.md (scripts/release_notes.py, run by the release workflow)."""

from pathlib import Path

import pytest

from scripts.release_notes import notes, package_version

ROOT = Path(__file__).resolve().parent.parent

CHANGELOG = """# Changelog

## Unreleased

- Not yet.

## 1.9.0 (2026-12-11)

- **A:** first.
- **B:** second.

## 1.8.0 (2026-12-05)

- Older.
"""


def test_notes_are_the_versions_section_only():
    assert notes(CHANGELOG, "1.9.0") == "- **A:** first.\n- **B:** second.\n"
    assert notes(CHANGELOG, "1.8.0") == "- Older.\n"
    with pytest.raises(ValueError):
        notes(CHANGELOG, "1.9")  # not a prefix match
    with pytest.raises(ValueError):
        notes(CHANGELOG, "2.0.0")


def test_the_current_version_has_a_changelog_section():
    version = package_version((ROOT / "rag" / "__init__.py").read_text(encoding="utf-8"))
    assert notes((ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), version)
