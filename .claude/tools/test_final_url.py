#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["scrapling[fetchers]", "ddgs", "trafilatura", "rank-bm25"]
# ///
"""Tests that a fetch result carries the address the page ended at. No network.

    uv run test_final_url.py

Why: a caller that hands page text to an agent wants to refuse text from a private address.
A public page can redirect there, and only the fetching tool knows where it ended.
Exit 0 pass, 1 fail.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import web_research as wr  # noqa: E402


def main() -> int:
    ok = True

    def check(name: str, passed: bool, detail: str = "") -> None:
        nonlocal ok
        ok &= passed
        print(f"{'PASS' if passed else 'FAIL'}  {name}{': ' + detail if detail else ''}")

    check("a page address is read", wr._page_url(SimpleNamespace(url="https://a.test/x")) == "https://a.test/x")
    check("a missing address is None", wr._page_url(SimpleNamespace()) is None)
    check("a non-web address is None", wr._page_url(SimpleNamespace(url="file:///etc/passwd")) is None)

    result = wr.FetchResult(url="https://a.test", success=True, content="text",
                            final_url="http://127.0.0.1:8090/")
    line = json.loads(wr.format_result_json(result))
    check("the JSON line carries it", line.get("final_url") == "http://127.0.0.1:8090/", str(line.keys()))
    unknown = json.loads(wr.format_result_json(wr.FetchResult(url="https://a.test", success=True)))
    check("unknown is null, never the requested address", unknown.get("final_url") is None)

    if not ok:
        print("fix: FetchResult.final_url, _page_url and format_result_json in web_research.py")
        return 1
    print("final address reporting OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
