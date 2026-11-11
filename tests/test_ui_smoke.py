"""Browser checks for the workflow page.

These need Playwright with its Chromium (see tools/uiserver.py).  They are
skipped when that is not installed, so the normal test run still works in a
fresh checkout.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))


def _playwright_ready() -> bool:
    if not (ROOT / ".cache" / "pw").exists():
        return False
    try:
        import playwright  # noqa: F401
    except ImportError:
        return False
    return True


@pytest.mark.skipif(not _playwright_ready(), reason="Playwright browser not installed")
def test_workflow_page_is_consistent():
    """No JavaScript errors, one button width, one left edge, equal gaps."""
    from ui_check import check

    result = check()
    assert result["ok"], "\n".join(result["problems"])
