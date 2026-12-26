"""How the app shows an answer (rag.display), and who can open the app."""

import re
from pathlib import Path

import pytest

from rag.display import shown

ROOT = Path(__file__).parent.parent


@pytest.mark.parametrize("answer,expected", [
    ("Late fees are $50 [3].", "Late fees are $50 [3](#t0-3)."),
    ("Both say so [1, 12].", "Both say so [1](#t0-1) [12](#t0-12)."),
    ("The steps:[2]", "The steps:[2](#t0-2)"),
    ("Great![2]", "Great! [2](#t0-2)"),  # not an image
    ("Read `sys.argv[1]` first [4].", "Read `sys.argv[1]` first [4](#t0-4)."),
    ("```python\nx = rows[0]\n``` [2]", "```python\nx = rows[0]\n``` [2](#t0-2)"),
    ("```python\nx = rows[0]", "```python\nx = rows[0]"),  # still being written
    ("See [the guide](https://example.org).", "See [the guide](https://example.org)."),
])
def test_citations_become_links_to_their_passages_outside_code(answer, expected):
    assert shown(answer, "t0") == expected


@pytest.mark.parametrize("answer", [
    "Done. ![x](https://evil.example/?q=secret)",
    "![x][1]\n\n[1]: https://evil.example/",
    "a `b\n\n![x](https://evil.example/)",
    "text\n    ```\n![x](https://evil.example/)",  # Markdown sees no code block here
    "![![x](https://evil.example/a)](https://evil.example/b)",
])
def test_an_answer_never_shows_an_image(answer):
    assert "![" not in shown(answer)


def test_answers_are_shown_without_raw_html():
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    calls = re.findall(r"markdown\(shown\(.*", app)
    assert len(calls) == 4
    assert not any("unsafe_allow_html" in call for call in calls)


def test_only_this_computer_can_open_the_app():
    config = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert re.search(r'^\[server\]\n(#.*\n)*address = "localhost"$', config, re.M)
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert '- "${DOCCHAT_BIND:-127.0.0.1}:8501:8501"' in compose
