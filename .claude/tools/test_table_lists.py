#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["scrapling[fetchers]", "ddgs", "trafilatura", "rank-bm25"]
# ///
"""Check that list items stay in their table cells. No network.

    uv run --offline test_table_lists.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import web_research as wr  # noqa: E402


# Enough prose for the article extractor to keep the table even if a column vanishes.
HTML = """<html><body><article>
<p>The garden beds get different amounts of sunlight throughout the day.
Use the planting notes below to plan the work for each side of the garden.</p>
<p>Keep a record of the weather and the date of each planting.
This will help with planning next season and comparing the results at harvest time.</p>
<ul><li>Bring gloves</li><li>Clean tools</li></ul>
<table class="infobox"><tr><td><ol><li>Sidebar only</li></ol></td></tr></table>
<table>
<tr><th>Bed</th><th><ul><li>Tasks</li><li>Timing</li></ul></th><th>Light</th></tr>
<tr><td>North</td><td><ol><li>Sow <strong>peas</strong></li><li>Read the
<a href="/guide">seed guide</a> first</li></ol></td><td>Sunny</td></tr>
<tr><td>East</td><td><div><OL title="a > b"><LI>Water &amp; wait<LI>Check roots</OL></div></td>
<td>Shady</td></tr>
<tr><td>South</td><td>Before<ul><li>Pick <em>ripe</em> fruit</li><li>Rinse</li></ul>After</td>
<td>Partial</td></tr>
<tr><td>Center</td><td><div><ul><li><a href="/mix">Mix</a></li><li><a href="/dig">Dig</a></li></ul></div></td>
<td>Open</td></tr>
<tr><td>West</td><td></td><td>Covered</td></tr>
</table></article></body></html>"""


def main() -> int:
    ok = True

    def check(name: str, passed: bool) -> None:
        nonlocal ok
        ok &= passed
        print(f"{'PASS' if passed else 'FAIL'}  {name}")

    text = wr.extract_text(HTML)
    rows = [" ".join(line.split()) for line in text.splitlines() if line.startswith("|")]
    check("header list", "| Bed | Tasks Timing | Light |" in rows)
    check("ordered items with formatting and link",
          "| North | Sow **peas** Read the [seed guide](/guide) first | Sunny |" in rows)
    check("wrapped list with implicit item endings", "| East | Water & wait Check roots | Shady |" in rows)
    check("unordered items and surrounding text", "| South | Before Pick *ripe* fruit Rinse After | Partial |" in rows)
    check("wrapped list of links", "| Center | [Mix](/mix) [Dig](/dig) | Open |" in rows)
    check("empty cell stays empty", "| West | | Covered |" in rows)
    check("ordinary prose and list", "The garden beds" in text and "- Bring gloves\n- Clean tools" in text)
    check("wiki infobox stripped", "Sidebar only" not in text)
    if not ok:
        print(text)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
