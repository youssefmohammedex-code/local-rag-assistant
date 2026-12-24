"""HTML pages to print as PDFs: tables of several kinds, and pages that only look like tables."""
import random
import sys
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
CSS = "<style>body{font-family:Arial;font-size:11pt}table{border-collapse:collapse;width:100%}td,th{border:1px solid #888;padding:3px 8px;text-align:left}.plain td,.plain th{border:none}.num td+td{text-align:right}pre{font-family:Consolas;font-size:9pt}</style>"


def table(cols, rows, cls=""):
    return (f"<table class='{cls}'><thead><tr>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table>")


def n():
    return str(rng.randint(1000, 9999))


pages = {
    "pumps": "<h1>Pump tests</h1><p>All pumps were tested in spring by the maintenance team, and the results are below.</p><h2>All pumps</h2>"
             + table(["Pump", "Inlet", "Outlet", "Speed", "Power"], [[f"P-{i}", n(), n(), n(), n()] for i in range(300, 420)]) + "<p>Broken pumps were not tested.</p>",
    "gaps": "<h1>Stock list</h1><h2>Parts</h2><p>An empty cell means that nothing is known.</p>"
            + table(["Part name", "Code", "In stock", "On order", "Shelf"],
                    [[f"{rng.choice(['Relief valve', 'Shaft seal', 'Bearing ring', 'Pump housing'])}, {rng.choice(['small', 'large', 'steel'])}", f"KX-{i}",
                      rng.choice([n(), ""]), rng.choice([n(), ""]), rng.choice(["A1", "B7", ""])] for i in range(100, 160)], "plain num"),
    "wrapped": "<h1>Settings</h1><h2>Options</h2>" + table(["Option", "Default", "What it does"],
               [[f"max_{w}", n(), f"Sets the largest number of {w} that the server keeps. When there are more {w}, the oldest ones are removed first and a warning is written to the log file."]
                for w in "users files jobs threads retries sessions locks queues".split()]) + "<p>Restart the server after a change.</p>",
    "prose": "<h1>Report</h1><h2>Two columns</h2><div style='column-count:2'>" + "".join(f"<p>In {y} the station had {rng.randint(100, 900)} visitors and the team wrote a longer report about the weather, the roads and the {w} nearby.</p>" for y, w in zip(range(1995, 2020), "hills rivers farms towns woods".split() * 5))
             + "</div><h2>Justified</h2><p style='text-align:justify'>" + "The quick brown fox jumps over the lazy dog while the rain falls on the old stone bridge. " * 14 + "</p>",
    "code": "<h1>Manual</h1><h2>Example</h2><p>Run this:</p><pre>x    = 10      # first value\nname = 'a'     # second value\nlong = x * 2   # third value\nif long:\n    print(name, long)\n</pre><h2>Contents</h2><div style='width:80%'>"
            + "".join(f"<div style='display:flex;justify-content:space-between'><span>{i}. {w} of the system</span><span>{i * 3}</span></div>" for i, w in enumerate("Overview Setup Usage Limits Errors Testing".split(), 1)) + "</div><ul><li>First item in a list</li><li>Second item in a list</li><li>Third item in a list</li></ul>",
}
for name, body in pages.items():
    (out / f"{name}.html").write_text(f"<html><head><meta charset='utf-8'>{CSS}</head><body>{body}</body></html>", encoding="utf-8")
