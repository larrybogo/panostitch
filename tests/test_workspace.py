"""Round trips across the real HTTP handler, background jobs and local storage."""
from __future__ import annotations

import base64
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np
import pytest

from panostitch import gui
from panostitch.services import application
from panostitch.services.project_files import _read_project_file, _write_project_file
from panostitch.workspace import load_workspace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from uiserver import running_app  # noqa: E402

# Full CPU emulation can take considerably longer than a native run.
JOB_TIMEOUT = float(os.environ.get("PANOSTITCH_TEST_TIMEOUT", "60"))


def png(image):
    ok, data = cv2.imencode(".png", image)
    assert ok
    return base64.b64encode(data).decode()


def api(url, name, payload=None, *, status=200):
    request = Request(url + "/api/" + name, headers={"Content-Type": "application/json"},
                      data=json.dumps(payload).encode() if payload is not None else None)
    try:
        response = urlopen(request, timeout=30)
    except HTTPError as error:
        response = error
    with response:
        body = response.read()
        assert response.status == status, (name, response.status, body[:300])
        return json.loads(body)


def finish(url, expected):
    deadline = time.monotonic() + JOB_TIMEOUT
    while time.monotonic() < deadline:
        state = api(url, "state")
        if state["status"] != "running":
            assert state["status"] == expected, state["message"]
            return state
        time.sleep(0.05)
    pytest.fail(f"Worker did not finish: {state['message']}")


SETTINGS = {"lens_model": "rectilinear", "capture_layout": "custom", "cpu_threads": 1,
            "min_inliers": 6, "white_balance": False, "tone_brightness": 0.1}


def test_parallel_workspace_assets_arrive_intact():
    _, assets = load_workspace()
    gate = threading.Barrier(len(assets))

    def fetch(path):
        gate.wait(timeout=JOB_TIMEOUT)
        with urlopen(url + path, timeout=JOB_TIMEOUT) as response:
            return response.read()

    with running_app() as url, ThreadPoolExecutor(max_workers=len(assets)) as pool:
        assert list(pool.map(fetch, assets)) == [data for data, _ in assets.values()]


def test_server_reuse_confirms_identity_and_scratch_checks_ignore_state_override(tmp_path, monkeypatch):
    from panostitch.services import sessions

    state = tmp_path / "independent state"
    monkeypatch.setenv("PANOSTITCH_STATE_DIR", str(state))
    with running_app() as url:
        assert not state.exists()
        assert sessions._session_root() == state / "sessions"
        record = dict(api(url, "version"), port=int(url.rsplit(":", 1)[-1]), host="127.0.0.1")
        sessions._instance_file().write_text(json.dumps(record), encoding="utf8")
        assert sessions._running_instance() == record
        record["pid"] += 1
        sessions._instance_file().write_text(json.dumps(record), encoding="utf8")
        assert sessions._running_instance() is None
        sessions._instance_file().write_text("[]", encoding="utf8")
        assert sessions._running_instance() is None


def test_reopen_preserves_unrendered_edits_repeated_renders_and_exports(capture, tmp_path):
    home = tmp_path / "München"
    mask = np.zeros((60, 80), np.uint8)
    mask[:4, :4] = 255
    patch = np.full((64, 64, 3), (0, 255, 0), np.uint8)
    doc = {
        "image_folder": capture, "settings": SETTINGS, "masks": {"0": png(mask)},
        "image_order": ["frame0.png", "frame1.png", "frame2.png"],
        "patches": [{"lat": -np.pi / 2, "lon": 0, "half": 0.32, "png": png(patch)}],
    }
    path = _write_project_file(str(tmp_path / "scene"), doc)
    with running_app(home=home) as url:
        project = api(url, "open-project", {"path": str(path)})["project"]
        api(url, "load", {"path": capture, "project": project})
        loaded = finish(url, "loaded")
        assert loaded["masked_images"] == [0]
        assert "pending_patches" not in loaded
        backup = tmp_path / "before-render.panostitch"
        api(url, "save-project", {"project": project, "path": str(backup)})
        assert _read_project_file(str(backup))["patches"] == doc["patches"]
        api(url, "run", {"path": capture, "project": project, "settings": SETTINGS})
        aligned = finish(url, "aligned")
        assert aligned["verified"] > 0
        assert aligned["can_preview"] and not aligned.get("panorama")
        assert aligned["kept_images"] == [0, 1, 2]
        assert not aligned["rejected_images"]
        for live in (False, True):
            api(url, "preview", {"settings": SETTINGS, "live": live, "live_mode": "appearance"})
            state = finish(url, "done")
            assert state["unsaved"] and len(state["patch_list"]) == 1
            assert "render_cache" not in state
            with urlopen(url + "/artifact/panorama.jpg", timeout=5) as response:
                original = response.read()
            result = cv2.imdecode(np.frombuffer(original, np.uint8), cv2.IMREAD_COLOR)
            assert result[-2, result.shape[1] // 2, 1] > 180
            target = tmp_path / ("edit.png" if live else "panorama.jpg")
            api(url, "save", {"path": str(target)})
            exported = finish(url, "done")
            assert exported["operation"] == "Save complete" and not exported["unsaved"]
            if live:
                assert np.array_equal(result, cv2.imread(str(target)))
            else:
                assert target.read_bytes() == original
        api(url, "save", {"path": str(Path(capture) / "frame0.png")}, status=400)
        api(url, "mask", {"index": 0, "png": "not a picture"}, status=400)
        assert api(url, "masks")["masked"] == [0]
        api(url, "mask", {"index": 0})
        assert api(url, "state")["panorama_stage"] == "stale"
        api(url, "save", {"path": str(tmp_path / "stale.jpg")}, status=400)
    with running_app(home=home) as url:
        assert api(url, "state")["recovery_available"]
        api(url, "resume-recovery")
        restored = finish(url, "recovered")
        assert len(restored["patch_list"]) == 1
        assert restored["panorama_stage"] == "stale"
        api(url, "new-project", {})
        assert not api(url, "state")["recovery_available"]


def test_recovery_restores_an_interrupted_brush_edit(capture, tmp_path, monkeypatch):
    monkeypatch.setenv("PANOSTITCH_STATE_DIR", str(tmp_path / "state"))
    app = application.Workspace()
    app.execute("run", {"path": capture, "settings": SETTINGS})
    app._worker.join(JOB_TIMEOUT)
    app.execute("preview", {})
    app._worker.join(JOB_TIMEOUT)
    photo = Path(app.state["artifact_dir"]) / app.state["panorama"]
    original = photo.read_bytes()
    draft = app.execute("patch/extract", {"lat": 0, "lon": 0, "size": 128})
    mask = np.zeros((128, 128), np.uint8)
    mask[54:64, 55:66] = 255
    app.execute("patch/paint", {"id": draft["id"], "mask": png(mask)})
    restored = application.Workspace()
    restored.execute("resume-recovery", {})
    state = restored.snapshot()
    assert state["patch_draft"]["id"] == draft["id"]
    assert state["patch_draft"]["edited"] and not state["patch_count"]
    assert Path(draft["file"]).is_file() and photo.read_bytes() == original
    with pytest.raises(application.Conflict, match="patch"):
        restored.execute("preview", {})
    restored.execute("patch/discard", {"id": draft["id"], "draft_only": True})
    assert not restored.snapshot()["patch_draft"]
    assert photo.read_bytes() == original
    assert not Path(draft["file"]).exists()


def test_unsuccessful_load_keeps_previous_frames_and_allows_retry(capture, tmp_path):
    with running_app(capture) as url:
        before = api(url, "state")["source_images"]
        empty = tmp_path / "empty"
        empty.mkdir()
        api(url, "load", {"path": str(empty)})
        failed = finish(url, "error")
        assert failed["source_images"] == before
        api(url, "load", {"path": capture})
        assert finish(url, "loaded")["source_images"] == before


def test_recovery_after_reordering_keeps_mask_and_disables_old_solution(capture, tmp_path):
    home = tmp_path / "home"
    mask = np.zeros((60, 80), np.uint8)
    mask[:5, :5] = 255
    with running_app(capture, home=home) as url:
        api(url, "run", {"path": capture, "settings": SETTINGS})
        old = finish(url, "aligned")
        api(url, "mask", {"index": 0, "png": png(mask)})
        project = old["project"]
        project["image_order"] = ["frame1.png", "frame2.png", "frame0.png"]
        project["settings"]["image_exposure_ev"] = {"2": 0.5}
        api(url, "checkpoint", {"project": project, "order_changed": True})
        api(url, "preview", {}, status=400)
        api(url, "checkpoint", {"session_id": old["session_id"],
                                 "manual_points": {"0-1": [[1, 2, 3, 4]]}}, status=409)
    with running_app(home=home) as url:
        api(url, "resume-recovery", {})
        state = finish(url, "recovered")
        assert state["alignment_changed"] and not state["can_preview"]
        assert state["project"] == project
        copy = tmp_path / "reordered.panostitch"
        api(url, "save-project", {"project": project, "path": str(copy)})
        saved = _read_project_file(str(copy))
        assert saved["masks"] == {"2": png(mask)}
        assert saved["alignment"] == {}
        api(url, "run", {"path": capture, "project": project})
        aligned = finish(url, "aligned")
        assert not aligned.get("alignment_changed")
        assert aligned["can_preview"] and aligned["masked_images"] == [2]
        assert [image["name"] for image in aligned["source_images"]] == project["image_order"]
        api(url, "mask", {"session_id": old["session_id"], "index": 2, "png": None}, status=409)


def test_cancel_during_render_preserves_last_photo(capture, tmp_path, monkeypatch):
    from panostitch.services import sessions
    from panostitch.stitcher import PanoStitcher

    monkeypatch.setattr(sessions, "_state_root", lambda: tmp_path / "state")
    app = application.Workspace()
    app.execute("run", {"path": capture, "settings": SETTINGS})
    app._worker.join(JOB_TIMEOUT)
    assert app.snapshot()["status"] == "aligned"
    app.execute("preview", {})
    app._worker.join(JOB_TIMEOUT)
    before = app.snapshot()
    assert before["status"] == "done"
    folder = Path(app.state["artifact_dir"])
    original = {name: (folder / name).read_bytes() for name in
                ("panorama.jpg", "panorama_base.jpg", "panorama_editor.jpg")}
    started = threading.Event()

    def interrupted(*args, **kwargs):
        started.set()
        assert app.cancel.wait(10)
        kwargs["cancel_check"]()

    monkeypatch.setattr(PanoStitcher, "stitch", interrupted)
    app.execute("preview", {})
    assert started.wait(10)
    with pytest.raises(application.Conflict):
        app.execute("new-project", {})
    assert "pairs" not in app.snapshot(compact=True)
    app.execute("cancel", {})
    app._worker.join(10)
    assert app.snapshot()["status"] == "cancelled"
    assert app.snapshot()["preview_generation"] == before["preview_generation"]
    for name, content in original.items():
        assert (folder / name).read_bytes() == content

    started.clear()
    monkeypatch.setattr(PanoStitcher, "render_from_cache", interrupted)
    app.execute("preview", {"settings": {"post_saturation": 0.35}, "live": True,
                            "live_mode": "appearance"})
    assert started.wait(10)
    app.execute("cancel", {})
    app._worker.join(10)
    assert app.snapshot()["status"] == "cancelled"
    assert app.snapshot()["panorama_stage"] == "stale"
    for name, content in original.items():
        assert (folder / name).read_bytes() == content
    with pytest.raises(ValueError, match="Stitch"):
        app.execute("save", {"path": str(tmp_path / "wrong.jpg")})
    restored = application.Workspace()
    restored.execute("resume-recovery", {})
    assert restored.snapshot()["project"]["settings"]["post_saturation"] == 0.35
    with pytest.raises(ValueError, match="Stitch"):
        restored.execute("save", {"path": str(tmp_path / "wrong.jpg")})


def test_unverified_pairs_can_be_refined_but_not_rendered(tmp_path, monkeypatch):
    monkeypatch.setenv("PANOSTITCH_STATE_DIR", str(tmp_path))
    app = application.Workspace()
    started = []
    monkeypatch.setattr(app, "_start", lambda title, target, *args: started.append(target))
    app.state.update(pairs=[{"i": 0, "j": 1, "verified": False}],
                     can_preview=False, run_spec={"image_dir": str(tmp_path)})
    with pytest.raises(ValueError, match="Align"):
        app.execute("preview", {})
    app.execute("merge", {"manual_points": {"0-1": [[1, 2, 3, 4]]}})
    assert started == [application.jobs._merge_job]
    app.state["alignment_changed"] = True
    with pytest.raises(ValueError, match="Align"):
        app.execute("merge", {})


def test_manual_points_rescue_a_pair_without_automatic_matches(tmp_path, monkeypatch):
    monkeypatch.setenv("PANOSTITCH_STATE_DIR", str(tmp_path / "state"))
    folder = tmp_path / "featureless"
    folder.mkdir()
    for i in (0, 1):
        assert cv2.imwrite(str(folder / f"{i}.png"),
                           np.full((300, 400, 3), 100 + i * 20, dtype=np.uint8))
    app = application.Workspace()
    app.execute("run", {"path": str(folder), "settings": SETTINGS})
    app._worker.join(JOB_TIMEOUT)
    state = app.snapshot()
    assert state["status"] == "aligned" and len(state["pairs"]) == 1
    assert state["verified"] == 0 and not state["can_preview"]
    with pytest.raises(ValueError, match="Align"):
        app.execute("preview", {})
    points = {"0-1": [[x, y, x - 35, y] for x in (80, 160, 220, 310) for y in (60, 140, 210)]}
    app.execute("merge", {"manual_points": points})
    app._worker.join(JOB_TIMEOUT)
    state = app.snapshot()
    assert state["status"] == "merged", state["message"]
    assert state["kept_images"] == [0, 1] and state["can_preview"]
    assert state["verified"] == 1 and state["manual_points"] == points


def test_optional_alignment_render_never_offers_partial_files(capture, tmp_path, monkeypatch):
    def no_space(*args):
        raise OSError("No space to write the map")

    monkeypatch.setenv("PANOSTITCH_STATE_DIR", str(tmp_path / "scratch"))
    monkeypatch.setattr(application.jobs, "_save_panorama_editor_overlay", no_space)
    app = application.Workspace()
    app.execute("run", {"path": capture, "settings": {**SETTINGS, "build_panorama_on_align": True}})
    app._worker.join(JOB_TIMEOUT)
    state = app.snapshot()
    assert state["status"] == "aligned" and state["can_preview"]
    assert "No space" in state["message"]
    assert state["panorama"] is None and state["panorama_overlay"] is None
    assert not list(Path(app.state["artifact_dir"]).glob("initial_panorama*.jpg"))
    with pytest.raises(ValueError, match="Stitch"):
        app.execute("save", {"path": str(tmp_path / "partial.jpg")})


@pytest.mark.parametrize("version", [1, 2])
def test_project_files_are_backward_compatible(tmp_path, version):
    path = tmp_path / "legacy.panostitch"
    project = {"format": "panostitch-project", "version": version, "settings": SETTINGS,
               "manual_points": {"0-1": [[1, 2, 3, 4]]}}
    path.write_text(json.dumps(project), encoding="utf8")
    opened = _read_project_file(str(path))
    rewritten = _write_project_file(str(tmp_path / "copy"), opened)
    assert _read_project_file(str(rewritten)) == opened
    assert opened["settings"] == SETTINGS
    assert opened["version"] == 2


@pytest.mark.parametrize(("edits", "problem"), [
    ({"manual_points": {"0-1": None}}, "control point pair"),
    ({"manual_points": {"0-1": [[1, 2, 3]]}}, "coordinates"),
    ({"manual_points": {"0-1": [[1, 2, 3, float("nan")]]}}, "coordinates"),
    ({"patches": [{"lat": 0, "lon": 0, "half": 0.3, "png": "abcd"}]}, "saved patch"),
    ({"patches": [{"lat": 0, "lon": 0, "half": 0, "png": png(np.zeros((2, 2), np.uint8))}]},
     "saved patch"),
])
def test_invalid_edits_are_rejected_before_replacing_the_workspace(capture, tmp_path, monkeypatch,
                                                                  edits, problem):
    monkeypatch.setenv("PANOSTITCH_STATE_DIR", str(tmp_path / "state"))
    app = application.Workspace()
    app.state.update(status="loaded", project={"image_folder": "keep"})
    project = {"format": "panostitch-project", "version": 2, "image_folder": capture, **edits}
    path = tmp_path / "broken.panostitch"
    path.write_text(json.dumps(project), encoding="utf8")
    with pytest.raises(ValueError, match=problem):
        app.execute("open-project", {"path": str(path)})
    assert app.state["project"]["image_folder"] == "keep" and app._opening is None


def test_workspace_packaged_assets_and_escaped_initial_folder():
    page, assets = load_workspace('Photos & "my folder" <test>')
    assert "Photos &amp; &quot;my folder&quot; &lt;test&gt;" in page
    assert "__INITIAL_PATH__" not in page and "__DEFAULT_SAVE__" not in page
    for name, (content, mime) in assets.items():
        if name.endswith((".js", ".css")):
            assert name in page and content and "charset=utf-8" in mime


def test_gui_defaults(tmp_path):
    cfg = gui._build_config({}, tmp_path)
    assert (cfg.lens_model, cfg.capture_layout) == ("circular_fisheye", "ring6_zenith_nadir")
    assert (cfg.work_megapix, cfg.ba_max_iters, cfg.seam_megapix) == (1.5, 12, 0.6)
    assert cfg.exposure_compensation and not cfg.white_balance


def test_broken_mask_does_not_destroy_existing_paint(tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "_mask_dir", lambda: tmp_path)
    data = png(np.ones((4, 4), np.uint8) * 255)
    gui._restore_project_masks({"0": data})
    with pytest.raises(ValueError):
        gui._restore_project_masks({"2": "broken"})
    assert gui._project_masks_payload() == {"0": data}
