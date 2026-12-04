#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["scrapling[fetchers]", "ddgs", "trafilatura", "rank-bm25"]
# ///
"""Tests for which first-rung errors make the ladder climb. No network, no browser.

    uv run test_ladder_climb.py

Why this exists: on 2026-12-04 the same 38 pages were fetched from a home line and from a data
center. The data center got HTTP 406 from zebra.com and HTTP 400 from mechanicalkeyboards.com,
and the ladder never climbed, because only 403, 429 and captcha pages were escalated. A bot wall
answers a data center address with 400 and 406 as well.

The rungs are replaced by fakes, so this checks the climb rule only. Exit 0 pass, 1 fail.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import web_research as wr  # noqa: E402

CLIMB = ["HTTP 400", "HTTP 403", "HTTP 406", "HTTP 429", "CAPTCHA/blocked"]
STAY = ["HTTP 404", "HTTP 410", "HTTP 500", "Too short", "PDF extraction failed"]


async def climbs(error: str) -> tuple[bool, wr.FetchResult]:
    """Run the ladder on a failed first rung. Report whether the headless rung was called."""
    called = {"stealth": False}

    async def fake_stealth(url, *args, **kwargs):
        called["stealth"] = True
        return wr.FetchResult(url=url, success=True, content="x" * 900, source="stealth")

    saved = (wr.fetch_stealth_async, wr.OBSCURA_BIN)
    wr.fetch_stealth_async, wr.OBSCURA_BIN = fake_stealth, None
    try:
        first = wr.FetchResult(url="https://example.com/page", success=False, error=error)
        out = await wr.escalate_if_blocked(
            first, 100, 8000, 5, no_brightdata=True, no_rung_memory=True,
        )
    finally:
        wr.fetch_stealth_async, wr.OBSCURA_BIN = saved
    return called["stealth"], out


async def main() -> int:
    ok = True

    def check(name: str, passed: bool, detail: str = "") -> None:
        nonlocal ok
        ok &= passed
        print(f"{'PASS' if passed else 'FAIL'}  {name}{': ' + detail if detail else ''}")

    for error in CLIMB:
        called, out = await climbs(error)
        check(f"climbs after {error}", called and out.success and out.source == "stealth",
              f"headless called={called} source={out.source}")

    for error in STAY:
        called, out = await climbs(error)
        check(f"stays put after {error}", (not called) and (not out.success),
              f"headless called={called}")

    # The rung-memory shortcut skips the headless rung and asks the paid rung about the
    # ORIGINAL error. So every error that climbs must also be one the paid rung accepts,
    # or a page on a remembered domain is stranded.
    missing = sorted(wr.STEALTH_RETRY_ERRORS - wr.BRIGHTDATA_RETRY_ERRORS)
    check("every climbing error is accepted by the paid rung", not missing, f"missing={missing}")

    check("the climb set is exactly the expected one",
          wr.STEALTH_RETRY_ERRORS == set(CLIMB), f"got={sorted(wr.STEALTH_RETRY_ERRORS)}")

    if not ok:
        print("fix: STEALTH_RETRY_ERRORS and BRIGHTDATA_RETRY_ERRORS in web_research.py")
        return 1
    print("ladder climb rule OK")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
