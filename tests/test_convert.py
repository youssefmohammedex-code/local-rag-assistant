"""Word and HTML files are converted to Markdown (rag.convert), then split like .md files."""

import zipfile

from rag.convert import docx_to_markdown, html_to_markdown
from rag.loaders import load_documents

_NS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
_STYLES = f"""<w:styles {_NS}>
<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/></w:style>
<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/></w:style>
<w:style w:type="paragraph" w:styleId="berschrift2"><w:name w:val="heading 2"/></w:style>
<w:style w:type="paragraph" w:styleId="Custom"><w:name w:val="My chapter"/>
  <w:pPr><w:outlineLvl w:val="0"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="ListBullet"><w:name w:val="List Bullet"/>
  <w:pPr><w:numPr><w:numId w:val="1"/></w:numPr></w:pPr></w:style>
</w:styles>"""
_NUMBERING = f"""<w:numbering {_NS}>
<w:abstractNum w:abstractNumId="0"><w:lvl w:ilvl="0"><w:numFmt w:val="bullet"/></w:lvl></w:abstractNum>
<w:abstractNum w:abstractNumId="1"><w:lvl w:ilvl="0"><w:numFmt w:val="decimal"/></w:lvl>
  <w:lvl w:ilvl="1"><w:numFmt w:val="lowerLetter"/></w:lvl></w:abstractNum>
<w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num>
<w:num w:numId="2"><w:abstractNumId w:val="1"/></w:num>
</w:numbering>"""


def _p(text, style="", num=None):
    ppr = f'<w:pStyle w:val="{style}"/>' if style else ""
    if num:
        ppr += f'<w:numPr><w:ilvl w:val="{num[1]}"/><w:numId w:val="{num[0]}"/></w:numPr>'
    return f"<w:p><w:pPr>{ppr}</w:pPr><w:r><w:t xml:space=\"preserve\">{text}</w:t></w:r></w:p>"


def make_docx(path, body, styles=_STYLES, numbering=_NUMBERING):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", f"<w:document {_NS}><w:body>{body}</w:body></w:document>")
        if styles:
            archive.writestr("word/styles.xml", styles)
        if numbering:
            archive.writestr("word/numbering.xml", numbering)


def test_docx_headings_lists_and_tables(tmp_path):
    body = "".join([
        _p("Lab handbook", "Title"),
        _p("Intro paragraph."),
        _p("Safety", "Heading1"),
        _p("Goggles", "ListBullet"),  # bulleted through its style
        _p("Gloves", num=("1", 0)),
        _p("Exams", "berschrift2"),  # localized style id, English built-in name
        _p("Register online", num=("2", 0)),
        _p("Before the deadline", num=("2", 1)),
        _p("Pay the fee", num=("2", 0)),
        _p("Appendix", "Custom"),  # a heading only through its outline level
        "<w:tbl><w:tr><w:tc>" + _p("Room") + "</w:tc><w:tc>" + _p("Capacity") + "</w:tc></w:tr>"
        "<w:tr><w:tc>" + _p("B1") + "</w:tc><w:tc>" + _p("40 | 50") + "</w:tc></w:tr></w:tbl>",
    ])
    make_docx(tmp_path / "h.docx", body)
    assert docx_to_markdown(tmp_path / "h.docx").split("\n") == [
        "# Lab handbook", "", "Intro paragraph.", "", "", "# Safety", "", "- Goggles", "- Gloves", "",
        "## Exams", "", "1. Register online", "  1. Before the deadline", "2. Pay the fee", "",
        "# Appendix", "", "", "| Room | Capacity |", "| --- | --- |", "| B1 | 40 \\| 50 |", ""]


def test_docx_leaves_out_deleted_text_and_field_codes(tmp_path):
    body = ("<w:p><w:r><w:t>Kept</w:t></w:r><w:del><w:r><w:delText> removed</w:delText></w:r></w:del>"
            "<w:r><w:tab/><w:instrText>PAGE</w:instrText><w:t>text</w:t></w:r></w:p>")
    make_docx(tmp_path / "d.docx", body, styles="", numbering="")
    assert docx_to_markdown(tmp_path / "d.docx") == "Kept text\n"


def test_docx_sections_are_loaded_with_their_heading_path(tmp_path):
    make_docx(tmp_path / "h.docx", _p("Guide", "Title") + _p("Storage", "Heading1") + _p("Use buckets."))
    (page,) = load_documents(tmp_path)
    assert (page.source, page.section, page.text) == ("h.docx", "Guide > Storage", "Use buckets.")


def test_broken_docx_is_skipped_not_fatal(pipeline):
    docs = pipeline.settings.docs_dir
    (docs / "a.txt").write_text("Alpha text.", encoding="utf-8")
    (docs / "broken.docx").write_text("not a zip file", encoding="utf-8")
    report = pipeline.ingest()
    assert report.skipped == ["broken.docx"] and report.unsupported == []


def test_html_keeps_structure_and_drops_page_furniture():
    html = """<!doctype html><html><head><title>Ignored title</title><style>p{color:red}</style></head>
    <body><nav><ul><li>Home</li><li>Docs</li></ul></nav>
    <h1>Install &amp; setup</h1><p>Run the <b>installer</b>.<br>Then restart.</p>
    <div hidden>secret menu</div><script>var x = "<p>no</p>";</script>
    <h2>Options</h2><ol><li><p>Fast</p></li><li>Safe<ul><li>with logs</li></ul></li></ol>
    <pre><code>pip install x
  --upgrade</code></pre>
    <table><tr><th>Flag</th><th>Meaning</th></tr><tr><td>-q</td><td>quiet<br>mode</td></tr></table>
    <footer>Copyright</footer></body></html>"""
    text = html_to_markdown(html)
    for expected in ["# Install & setup", "Run the installer.", "Then restart.", "## Options", "1. Fast",
                     "2. Safe", "  - with logs", "```\npip install x\n  --upgrade\n```",
                     "| Flag | Meaning |\n| --- | --- |\n| -q | quiet mode |"]:
        assert expected in text
    for dropped in ["Home", "secret", "var x", "color", "Copyright", "Ignored title"]:
        assert dropped not in text


def test_html_keeps_only_the_main_content_when_the_page_marks_it():
    # Sphinx-style page: menus in role="navigation", content in role="main", "¶" links on headings
    html = """<title>zipfile — Python docs</title>
    <div class="related" role="navigation"><h3>Navigation</h3><ul><li>index</li></ul></div>
    <div class="sphinxsidebar"><h4>Previous topic</h4><p>gzip</p></div>
    <div class="body" role="main"><div><h1>zipfile<a class="headerlink" href="#z">¶</a></h1>
    <h2>Usage #</h2><p>Open an archive.</p></div></div>
    <div class="footer">Last updated today.</div>"""
    assert html_to_markdown(html) == "# zipfile\n\n## Usage\n\nOpen an archive.\n"


def test_heading_link_marks_are_dropped_but_not_a_hash_in_a_name(tmp_path):
    assert html_to_markdown("<h2>Install ¶</h2><h2>C#</h2><h2>F# notes #</h2>") == "## Install\n\n## C#\n\n## F# notes\n"
    make_docx(tmp_path / "w.docx", _p("Usage¶", "Heading1") + _p("C#", "Heading1"))  # Word keeps a saved page's ¶
    assert docx_to_markdown(tmp_path / "w.docx") == "# Usage\n\n\n# C#\n"


def test_html_title_is_the_heading_when_there_is_no_h1():
    assert html_to_markdown("<title>Release notes</title><p>Fixed a bug.</p>") == "# Release notes\n\nFixed a bug.\n"


def test_html_files_are_loaded_by_section(tmp_path):
    (tmp_path / "page.htm").write_text("<h1>FAQ</h1><h2>Can I export?</h2><p>Yes, as CSV.</p>",
                                       encoding="cp1252")
    (page,) = load_documents(tmp_path)
    assert (page.section, page.text) == ("FAQ > Can I export?", "Yes, as CSV.")
