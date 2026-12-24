"""Desktop file pickers, viewers, editors and local updates."""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .. import __version__
from .sessions import (
    _recovery_path,
)

_SPHEREVIEW_FLATPAK_IDS = ("io.github.dynobo.sphereview",
                           "com.github.dynobo.sphereview")

# Viewers known to understand an equirectangular image.
_KNOWN_VIEWERS = (
    ("sphereview", "SphereView"),
    ("fspviewer", "FSPViewer"),
    ("panoviewer", "Panoviewer"),
)


def _flatpak_has(app_id: str) -> bool:
    try:
        result = subprocess.run(["flatpak", "info", app_id],
                                capture_output=True, timeout=10, text=True)
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def _detect_viewers() -> List[Dict[str, str]]:
    """360 viewers this machine can actually launch.

    Like the patch editor, the list comes from what is installed rather than
    from the desktop's default handler: the default image viewer opens an
    equirectangular image as a flat photograph.
    """
    found: List[Dict[str, str]] = []
    for command, name in _KNOWN_VIEWERS:
        path = shutil.which(command)
        if path:
            found.append({"id": f"native:{command}", "name": name,
                          "command": path})
    flatpak = shutil.which("flatpak")
    if flatpak:
        for app_id in _SPHEREVIEW_FLATPAK_IDS:
            if _flatpak_has(app_id):
                found.append({"id": f"flatpak:{app_id}",
                              "name": "SphereView (Flatpak)",
                              "command": flatpak})
    if shutil.which("xdg-open"):
        found.append({"id": "xdg-open",
                      "name": "System image viewer (not 360-aware)",
                      "command": "xdg-open"})
    return found


def _viewer_command(viewer_id: str, path: Path) -> tuple[str, list[str]] | None:
    if viewer_id.startswith("flatpak:"):
        app_id = viewer_id.split(":", 1)[1]
        flatpak = shutil.which("flatpak")
        if app_id not in _SPHEREVIEW_FLATPAK_IDS or not flatpak or not _flatpak_has(app_id):
            return None
        try:
            inside_home = path.is_relative_to(Path.home().resolve())
        except AttributeError:  # pragma: no cover - Python < 3.9
            inside_home = str(path).startswith(str(Path.home().resolve()))
        access = (["--filesystem=home:ro"] if inside_home
                  else ["--filesystem=/tmp:ro"])
        return app_id, [flatpak, "run", *access, app_id, str(path)]
    if viewer_id.startswith("native:"):
        command = viewer_id.split(":", 1)[1]
        if command not in dict(_KNOWN_VIEWERS):
            return None
        found = shutil.which(command)
        if not found:
            return None
        return command, [found, str(path)]
    if viewer_id == "xdg-open":
        found = shutil.which("xdg-open")
        if not found:
            return None
        return "system viewer", [found, str(path)]
    return None


def _open_in_viewer(path: Path, viewer_id: str = "") -> str:
    """Open the panorama in the chosen 360 viewer.

    Whatever happens, the reason comes back to the interface: the earlier
    version discarded the launcher's error output, so a machine with
    SphereView installed differently simply appeared to do nothing.
    """
    path = path.resolve()
    chosen = _viewer_command(viewer_id, path) if viewer_id else None
    if viewer_id and chosen is None:
        raise ValueError("The selected viewer is unavailable. Choose another viewer in Camera.")
    if chosen is None:
        for candidate in _detect_viewers():
            chosen = _viewer_command(candidate["id"], path)
            if chosen:
                break
    if chosen is None:
        raise ValueError("No external 360° viewer is available. Use the built-in 360° view.")
    name, command = chosen
    try:
        process = subprocess.Popen(
            command, start_new_session=True,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True)
    except OSError as exc:
        raise ValueError(f"Could not open {name}: {exc}") from exc
    try:
        _, error_text = process.communicate(timeout=4)
    except subprocess.TimeoutExpired:
        return f" Opened in {name}."
    if process.returncode == 0:
        return f" Opened in {name}."
    detail = (error_text or "").strip().splitlines()
    raise ValueError(f"{name} could not open the panorama: {detail[-1] if detail else 'it exited immediately'}")


def _native_dialog(mode: str, initial: Path) -> tuple[str | None, str | None]:
    """Run a native picker on its own main thread, including inside a Qt host."""
    try:
        process = subprocess.run(
            [sys.executable, "-m", "panostitch.services.picker", mode, str(initial)],
            capture_output=True, encoding="utf-8", timeout=300, check=False,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"Native chooser unavailable: {exc}"
    if process.returncode:
        return None, "Native chooser unavailable. Enter the local path."
    selected = process.stdout.strip()
    return (selected, None) if selected else (None, "No location was selected.")


def _choose_folder(initial_path: str = "") -> Tuple[str | None, str | None]:
    """Open a native folder chooser when one is available on the desktop."""
    initial = Path(os.path.expanduser(initial_path))
    initial_arg = f"--filename={initial}{os.sep}" if initial.is_dir() else None
    choices = (
        ("zenity", ["--file-selection", "--directory",
                    "--title=Choose image folder", "--modal"]),
        ("kdialog", ["--getexistingdirectory", str(initial if initial.is_dir() else Path.home()),
                      "Choose image folder"]),
        ("yad", ["--file-selection", "--directory",
                  "--title=Choose image folder", "--center"]),
    )
    for executable_name, arguments in choices:
        executable = shutil.which(executable_name)
        if not executable:
            continue
        try:
            command = [executable, *arguments]
            if initial_arg and executable_name in ("zenity", "yad"):
                command.append(initial_arg)
            result = subprocess.run(
                command, check=False, capture_output=True,
                text=True, timeout=120,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return None, f"Folder chooser failed: {exc}"
        if result.returncode == 0:
            selected = result.stdout.strip()
            if selected:
                return selected, None
            return None, "No folder was selected."
        return None, "No folder was selected."
    return _native_dialog("folder", initial)


_UPDATE_PACKAGE = re.compile(
    r"^panostitch_(\d+)\.(\d+)\.(\d+)(?:\.(\d+))?(?:_[A-Za-z0-9.]+)?_all\.deb$",
    re.IGNORECASE)


def _version_key(text: str) -> Tuple[int, ...]:
    match = re.match(r"\s*(\d+)\.(\d+)\.(\d+)(?:\.(\d+))?", str(text or ""))
    if not match:
        return (0, 0, 0)
    return tuple(int(part) for part in match.groups() if part is not None)


def _install_update_package(package: str) -> Tuple[bool, str]:
    """Install a package with a desktop password prompt, or report why not.

    pkexec is tried first.  When there is no polkit agent (common on a remote
    session, or if polkit is not running) it falls back to sudo with a zenity
    askpass dialog, which is the same mechanism the desktop uses for any
    graphical privileged action.  On failure the caller still has the exact
    copy-paste command.
    """
    attempts = []
    if shutil.which("pkexec"):
        try:
            done = subprocess.run(
                ["pkexec", "apt", "install", "-y", "--reinstall",
                 "--allow-downgrades", package],
                capture_output=True, text=True, timeout=600)
            if done.returncode == 0:
                return True, ""
            attempts.append((done.stderr or done.stdout or "").strip()[-300:])
        except (OSError, subprocess.TimeoutExpired) as exc:
            attempts.append(str(exc))
    if shutil.which("sudo") and shutil.which("zenity"):
        askpass = None
        try:
            handle = tempfile.NamedTemporaryFile(
                "w", prefix="panostitch-askpass-", suffix=".sh",
                delete=False)
            askpass = handle.name
            handle.write('#!/bin/sh\nexec zenity --password '
                         '--title="Panostitch update"\n')
            handle.close()
            os.chmod(askpass, 0o700)
            env = dict(os.environ, SUDO_ASKPASS=askpass)
            done = subprocess.run(
                ["sudo", "-A", "apt", "install", "-y", "--reinstall",
                 "--allow-downgrades", package],
                capture_output=True, text=True, timeout=600, env=env)
            if done.returncode == 0:
                return True, ""
            attempts.append((done.stderr or done.stdout or "").strip()[-300:])
        except (OSError, subprocess.TimeoutExpired) as exc:
            attempts.append(str(exc))
        finally:
            if askpass:
                try:
                    os.unlink(askpass)
                except OSError:
                    pass
    detail = " ".join(part for part in attempts if part).strip()
    return False, detail[-400:]


def _installed_package_version() -> str:
    """The version dpkg has on disk; fall back to the code for a source run."""
    try:
        result = subprocess.run(
            ["dpkg-query", "-W", "-f=${Version}", "panostitch"],
            capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return __version__
    value = (result.stdout or "").strip()
    return value if result.returncode == 0 and value else __version__


GITHUB_REPO = "larrybogo/panostitch"


def _gh_executable() -> str | None:
    found = shutil.which("gh")
    if found:
        return found
    for candidate in (Path.home() / ".local" / "bin" / "gh",
                      Path("/usr/local/bin/gh"), Path("/usr/bin/gh")):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _github_release() -> Tuple[dict | None, str]:
    """The latest published GitHub release, authenticated with the GitHub CLI."""
    gh = _gh_executable()
    if not gh:
        return None, ("GitHub CLI is not installed. Install it and run "
                      "`gh auth login`, then check for updates again.")
    try:
        done = subprocess.run(
            [gh, "api", f"repos/{GITHUB_REPO}/releases/latest"],
            capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"Could not reach GitHub: {exc}"
    if done.returncode != 0:
        detail = (done.stderr or done.stdout or "").strip()[-400:]
        return None, ("Could not read the latest GitHub release. Run "
                      "`gh auth login` and check again." + (" " + detail if detail else ""))
    try:
        release = json.loads(done.stdout)
    except (TypeError, ValueError) as exc:
        return None, f"GitHub returned an unreadable release: {exc}"
    if not isinstance(release, dict) or release.get("draft"):
        return None, "No published GitHub release is available."
    return release, ""


def _check_for_updates(folder: str = "") -> Dict[str, Any]:
    """Check the latest published GitHub release for a newer .deb package.

    The GitHub CLI supplies authentication for this private repository. The
    local build-folder argument is kept for older callers and ignored.
    """
    current = _installed_package_version()
    current_key = _version_key(current)
    result: Dict[str, Any] = {"current": current, "source": "github",
                              "repo": GITHUB_REPO, "newer": False,
                              "latest": None}
    release, error = _github_release()
    if error:
        result["error"] = error
        return result
    tag = str(release.get("tag_name") or "")
    candidates = []
    for asset in release.get("assets") or []:
        name = str(asset.get("name") or "")
        match = _UPDATE_PACKAGE.match(name)
        if not match or not asset.get("browser_download_url"):
            continue
        version = tuple(int(part) for part in match.groups() if part is not None)
        candidates.append((version, name, asset))
    if not candidates:
        result["error"] = "The latest GitHub release has no installable .deb package."
        return result
    version, name, asset = max(candidates, key=lambda item: item[0])
    latest = {
        "version": ".".join(str(part) for part in version),
        "file": name,
        "release": tag,
        "url": str(asset.get("browser_download_url") or ""),
        "size": int(asset.get("size") or 0),
    }
    result["latest"] = latest
    result["newer"] = (version > current_key
                       or (version == current_key and "~" in current))
    result["command"] = (
        f"gh release download {shlex.quote(tag)} -R {GITHUB_REPO} "
        f"-p {shlex.quote(name)} -D ~/Downloads && "
        f"sudo apt install --reinstall --allow-downgrades ~/Downloads/{shlex.quote(name)}")
    return result


def _download_update_package(latest: Dict[str, Any]) -> Tuple[Path | None, str]:
    """Download the release asset named by the update check into the cache."""
    gh = _gh_executable()
    if not gh:
        return None, ("GitHub CLI is not installed. Install it and run "
                      "`gh auth login`, then try again.")
    tag = str(latest.get("release") or "")
    name = str(latest.get("file") or "")
    if not tag or not name:
        return None, "The update has no release asset to download."
    cache = _recovery_path().parent / "updates"
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / name
    try:
        done = subprocess.run(
            [gh, "release", "download", tag, "-R", GITHUB_REPO,
             "-p", name, "-D", str(cache), "--clobber"],
            capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"Could not download the update: {exc}"
    if done.returncode != 0 or not target.is_file():
        detail = (done.stderr or done.stdout or "").strip()[-400:]
        return None, ("Could not download the GitHub release. " + detail).strip()
    return target, ""


def _choose_image_file(initial_path: str = "") -> Tuple[str | None, str | None]:
    """Open a native file chooser for an edited picture."""
    initial = Path(os.path.expanduser(initial_path))
    start = initial if initial.is_dir() else initial.parent
    choices = (
        ("zenity", ["--file-selection", "--title=Choose the edited patch",
                    f"--filename={start}{os.sep}", "--modal"]),
        ("kdialog", ["--getopenfilename", str(start), "image/*"]),
        ("yad", ["--file-selection", "--title=Choose the edited patch",
                 f"--filename={start}{os.sep}"]),
    )
    for name, arguments in choices:
        executable = shutil.which(name)
        if not executable:
            continue
        try:
            result = subprocess.run([executable, *arguments], check=False,
                                    capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return None, f"File chooser failed: {exc}"
        if result.returncode == 0:
            selected = result.stdout.strip()
            return (selected, None) if selected else (None, "No file was selected.")
        return None, "No file was selected."
    return _native_dialog("image", initial)


def _choose_save_path(initial_path: str = "") -> Tuple[str | None, str | None]:
    """Open a visible native save dialog and return the chosen file path."""
    initial = Path(os.path.expanduser(initial_path))
    if not initial.is_absolute():
        initial = Path.cwd() / initial
    if not initial.suffix:
        initial = initial.with_suffix(".jpg")
    initial_arg = f"--filename={initial}" if initial.parent.is_dir() else None
    choices = (
        ("zenity", ["--file-selection", "--save", "--confirm-overwrite",
                    "--title=Save panorama", "--modal",
                    "--width=900", "--height=600"]),
        ("kdialog", ["--getsavefilename", str(initial), "Save panorama"]),
        ("yad", ["--file-selection", "--save", "--confirm-overwrite",
                  "--title=Save panorama", "--center"]),
    )
    for executable_name, arguments in choices:
        executable = shutil.which(executable_name)
        if not executable:
            continue
        try:
            command = [executable, *arguments]
            if initial_arg and executable_name in ("zenity", "yad"):
                command.append(initial_arg)
            result = subprocess.run(
                command, check=False, capture_output=True,
                text=True, timeout=120,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return None, f"Save dialog failed: {exc}"
        if result.returncode == 0:
            selected = result.stdout.strip()
            if selected:
                return selected, None
            return None, "No save location was selected."
        return None, "No save location was selected."
    return _native_dialog("export", initial)


def _choose_project_path(initial_path: str = "", save: bool = False) -> Tuple[str | None, str | None]:
    """Open a native chooser for a Panostitch project file."""
    initial = Path(os.path.expanduser(initial_path))
    if not initial.is_absolute():
        initial = Path.cwd() / initial
    if save:
        if initial.is_dir() or not initial.suffix:
            initial = initial / "panostitch-project.panostitch" if initial.is_dir() else initial.with_suffix(".panostitch")
        initial_arg = f"--filename={initial}" if initial.parent.is_dir() else None
    else:
        initial_arg = f"--filename={initial}" if initial.is_file() else None
    title = "Save Panostitch project" if save else "Open Panostitch project"
    choices = (
        ("zenity", ["--file-selection", "--title=" + title, "--modal",
                    "--width=900", "--height=600",
                    "--file-filter=Panostitch project | *.panostitch"]
         + (["--save", "--confirm-overwrite"] if save else [])),
        ("kdialog", (["--getsavefilename", str(initial), title]
                      if save else ["--getopenfilename", str(initial.parent), title])),
        ("yad", ["--file-selection", "--title=" + title, "--center",
                 "--file-filter=Panostitch project | *.panostitch"]
         + (["--save", "--confirm-overwrite"] if save else [])),
    )
    for executable_name, arguments in choices:
        executable = shutil.which(executable_name)
        if not executable:
            continue
        try:
            command = [executable, *arguments]
            if initial_arg and executable_name in ("zenity", "yad"):
                command.append(initial_arg)
            result = subprocess.run(
                command, check=False, capture_output=True,
                text=True, timeout=120,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return None, f"Project chooser failed: {exc}"
        if result.returncode == 0:
            selected = result.stdout.strip()
            if selected:
                return selected, None
            return None, "No project file was selected."
        return None, "No project file was selected."
    return _native_dialog("save-project" if save else "open-project", initial)


_KNOWN_EDITORS = (
    ("photocraft", "PhotoCraft"),
    ("gimp", "GIMP"),
    ("krita", "Krita"),
    ("photoshop", "Photoshop (Wine)"),
    ("pinta", "Pinta"),
    ("inkscape", "Inkscape"),
)


def _detect_editors() -> List[Dict[str, str]]:
    """Image editors this machine can actually launch.

    The patch round-trip needs an external editor, and the desktop's default
    image handler is usually a viewer, not an editor, so the list is built
    from what is installed rather than from the MIME association.
    """
    found: List[Dict[str, str]] = []
    if sys.platform == "win32":
        paint = shutil.which("mspaint")
        if paint:
            found.append({"id": "paint", "name": "Paint", "command": paint})
    for command, name in _KNOWN_EDITORS:
        path = shutil.which(command)
        if path:
            found.append({"id": command, "name": name, "command": path})
    try:
        default = subprocess.run(
            ["xdg-mime", "query", "default", "image/png"],
            capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        default = ""
    if default:
        found.append({"id": "default", "name": f"System default ({default})",
                      "command": "xdg-open"})
    return found
