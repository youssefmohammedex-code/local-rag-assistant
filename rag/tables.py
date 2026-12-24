"""Markdown tables that are split over passages.

A long table is cut every 1,000 characters, and only its first passage holds the line that names the columns. The later
ones are rows of bare values, and the first of those rows is often cut too ("7849 | 5608 |"), which shifts its values to
the wrong columns. When such a passage is read from the index, it gets the table's head back, and the cut row is made whole
from the passage before it. Search and the index are unchanged."""

from __future__ import annotations

import re

MAX_HEAD = 500  # characters; a longer head would crowd out the rows

_SEPARATOR = re.compile(r"\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*")


def is_separator(line: str) -> bool:
    """The line under a Markdown table's column names: "|---|:-:|"."""
    return "-" in line and "|" in line and bool(_SEPARATOR.fullmatch(line))


def cells(line: str) -> int:
    return len(re.findall(r"(?<!\\)\|", line.strip().strip("|")))


def last_head(text: str) -> tuple[str, str] | None:
    """(column names, separator) of the table a passage ends in; None when its last line is not a table row."""
    lines = text.rstrip().split("\n")
    for i in range(len(lines) - 1, -1, -1):
        if is_separator(lines[i]) and i and "|" in lines[i - 1]:
            return lines[i - 1].strip(), lines[i].strip()
        if not lines[i].strip().startswith("|"):
            return None
    return None


def _start(text: str, section: str) -> int:
    """Index of the first line after the passage's section line."""
    lines = text.split("\n")
    start = 1 if section and lines[0].strip() == section.strip() else 0
    while start < len(lines) and not lines[start].strip():
        start += 1
    return start


def starts_inside_table(text: str, section: str) -> bool:
    """Does the passage begin with table rows, whole or cut, without the column names?"""
    lines = text.split("\n")
    start = _start(text, section)
    if start >= len(lines) or "|" not in lines[start]:
        return False
    after = lines[start + 1] if start + 1 < len(lines) else ""
    if is_separator(lines[start]) or is_separator(after):
        return False
    return lines[start].strip().startswith("|") or after.strip().startswith("|")


def with_head(text: str, section: str, head: tuple[str, str], before: str) -> str:
    """The passage with the table's head above its rows. A first row that was cut is made whole when `before`, the passage
    before it, has it; otherwise it stays as it is."""
    names, separator = head
    separator = re.sub(r"-+", "---", separator).replace(" ", "")  # some are over 100 dashes long
    if len(names) + len(separator) > MAX_HEAD:
        return text
    lines = text.split("\n")
    start = _start(text, section)
    first = lines[start].strip()
    if not (first.startswith("|") and cells(first) == cells(names)):
        rows = [line.strip() for line in before.split("\n") if line.strip().startswith("|")]
        lines[start] = next((row for row in rows if row.endswith(first) and row != first), lines[start])
    return "\n".join([*lines[:start], names, separator, *lines[start:]])
