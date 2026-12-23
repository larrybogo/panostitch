"""Check local package selection and confirmation without installing software."""
from __future__ import annotations

import shlex

import pytest

from panostitch import gui
from panostitch.services import platform


def test_update_check_selects_numeric_versions_and_remembers_the_folder(monkeypatch, tmp_path):
    monkeypatch.setenv("PANOSTITCH_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(platform, "_installed_package_version", lambda: "1.0.100.9")
    folder = tmp_path / "Finn's builds $trial"
    folder.mkdir()
    assert platform._check_for_updates()["needs_folder"]
    for version in ("1.0.99", "1.0.100", "1.0.100.20", "1.0.100.9", "1.0.81_build2", "nonsense"):
        (folder / f"panostitch_{version}_all.deb").write_bytes(b"only a filename fixture")
    (folder / "panostitch_2.0.0_all.deb").mkdir()
    result = platform._check_for_updates(str(folder))
    assert result["package_count"] == 5 and result["newer"]
    assert result["latest"]["version"] == "1.0.100.20"
    assert shlex.split(result["command"])[-1] == str(folder.resolve() / "panostitch_1.0.100.20_all.deb")
    assert platform._check_for_updates() == result
    monkeypatch.setattr(platform, "_installed_package_version", lambda: "1.0.100.20~preview1")
    assert platform._check_for_updates()["newer"]
    monkeypatch.setattr(platform, "_installed_package_version", lambda: "1.0.100.21")
    assert not platform._check_for_updates()["newer"]


def test_install_targets_only_the_confirmed_package(monkeypatch, tmp_path):
    monkeypatch.setenv("PANOSTITCH_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(platform, "_installed_package_version", lambda: "1.0.100.20")
    attempts = []

    def fake_installer(path):
        attempts.append(path)
        return False, "No graphical password prompt."

    monkeypatch.setattr(platform, "_install_update_package", fake_installer)
    (tmp_path / "panostitch_1.0.100.21_all.deb").touch()
    checked = platform._check_for_updates(str(tmp_path))
    result, status = gui._install_update(checked["latest"])
    assert status == 400 and "password" in result["error"]
    assert result["command"] == checked["command"]
    (tmp_path / "panostitch_1.0.100.22_all.deb").touch()
    with pytest.raises(gui.Conflict, match="package has changed"):
        gui._install_update(checked["latest"])
    assert attempts == [checked["latest"]["path"]]
