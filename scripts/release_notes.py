"""Release notes for a version, taken from its section of CHANGELOG.md; checks the version matches rag/__init__.py.

    python scripts/release_notes.py v1.9.0 > notes.md

Used by .github/workflows/release.yml when a version tag is pushed. Exits with an error if the tag and
the package version differ, or if CHANGELOG.md has no section for the version."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def notes(changelog: str, version: str) -> str:
    """The text of the "## <version> (<date>)" section, without its heading."""
    match = re.search(rf"^## {re.escape(version)}(?: \([^)]*\))?\s*\n(.*?)(?=^## |\Z)", changelog, re.M | re.S)
    if not match or not match.group(1).strip():
        raise ValueError(f"CHANGELOG.md has no notes for {version}")
    return match.group(1).strip() + "\n"


def package_version(init: str) -> str:
    match = re.search(r'^__version__ = "([^"]+)"', init, re.M)
    if not match:
        raise ValueError("no __version__ in rag/__init__.py")
    return match.group(1)


def main(tag: str) -> None:
    version = tag.removeprefix("v")
    found = package_version((ROOT / "rag" / "__init__.py").read_text(encoding="utf-8"))
    if found != version:
        sys.exit(f"Tag {tag} doesn't match rag/__init__.py ({found})")
    try:
        text = notes((ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), version)
    except ValueError as exc:
        sys.exit(str(exc))
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdout.write(text)


if __name__ == "__main__":
    main(sys.argv[1])
