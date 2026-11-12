"""The documentation must not drift from the code.

The README announced 1.0.50 for five releases, and the install instructions
named a package that no longer existed.  Both are generated facts: they follow
from __version__, so they are checked rather than remembered.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def version() -> str:
    text = (ROOT / "panostitch2" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'__version__\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)"', text)
    assert match, "no __version__ in panostitch2/__init__.py"
    return match.group(1)


def test_readme_states_the_current_version():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"Current version: **{version()}**" in readme, (
        f"README does not state version {version()}")


def test_install_guide_names_an_existing_package():
    guide = (ROOT / "docs" / "INSTALL.md").read_text(encoding="utf-8")
    package = f"panostitch_{version()}_all.deb"
    assert package in guide, f"INSTALL.md does not name {package}"
    assert (ROOT / "dist" / package).exists(), f"dist/{package} is missing"


def test_no_install_reference_to_a_missing_package():
    for name in ("README.md", "docs/INSTALL.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        for referenced in set(re.findall(r"panostitch_([0-9.]+)_all\.deb", text)):
            target = ROOT / "dist" / f"panostitch_{referenced}_all.deb"
            assert target.exists(), f"{name} refers to missing dist/{target.name}"
