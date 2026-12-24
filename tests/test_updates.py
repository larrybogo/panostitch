"""Check GitHub release selection and confirmation without installing software."""
from __future__ import annotations

import shlex

import pytest

from panostitch import gui
from panostitch.services import platform


def release(version: str) -> dict:
    return {
        "tag_name": f"v{version}",
        "assets": [{
            "name": f"panostitch_{version}_all.deb",
            "browser_download_url": f"https://github.com/larrybogo/panostitch/releases/download/v{version}/panostitch_{version}_all.deb",
            "size": 1234,
        }],
    }


def test_update_check_reads_the_latest_github_release(monkeypatch):
    monkeypatch.setattr(platform, "_installed_package_version", lambda: "1.0.100.24")
    monkeypatch.setattr(platform, "_github_release", lambda: (release("1.0.100.25"), ""))
    result = platform._check_for_updates()
    assert result["source"] == "github" and result["newer"]
    assert result["latest"]["version"] == "1.0.100.25"
    assert result["latest"]["release"] == "v1.0.100.25"
    assert result["latest"]["file"] == "panostitch_1.0.100.25_all.deb"
    assert "gh release download" in result["command"]
    monkeypatch.setattr(platform, "_installed_package_version", lambda: "1.0.100.25")
    assert not platform._check_for_updates()["newer"]
    monkeypatch.setattr(platform, "_github_release", lambda: (None, "gh auth login is required"))
    failed = platform._check_for_updates()
    assert failed["error"] == "gh auth login is required" and not failed["newer"]


def test_install_downloads_only_the_confirmed_release(monkeypatch, tmp_path):
    monkeypatch.setattr(platform, "_installed_package_version", lambda: "1.0.100.24")
    monkeypatch.setattr(platform, "_github_release", lambda: (release("1.0.100.25"), ""))
    attempts = []
    downloaded = []

    def fake_download(latest):
        downloaded.append(latest["version"])
        target = tmp_path / latest["file"]
        target.write_bytes(b"package fixture")
        return target, ""

    def fake_installer(path):
        attempts.append(path)
        return False, "No graphical password prompt."

    monkeypatch.setattr(platform, "_download_update_package", fake_download)
    monkeypatch.setattr(platform, "_install_update_package", fake_installer)
    checked = platform._check_for_updates()
    result, status = gui._install_update(checked["latest"])
    assert status == 400 and "password" in result["error"]
    assert result["command"] == checked["command"]
    assert downloaded == ["1.0.100.25"]
    assert attempts == [str(tmp_path / "panostitch_1.0.100.25_all.deb")]
    monkeypatch.setattr(platform, "_github_release", lambda: (release("1.0.100.26"), ""))
    with pytest.raises(gui.Conflict, match="release has changed"):
        gui._install_update(checked["latest"])
