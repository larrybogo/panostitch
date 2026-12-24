"""Browser regressions for settings, patch coordinates and asynchronous editing."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from uiserver import chrome_executable, open_page, running_app  # noqa: E402


@pytest.fixture(scope="module")
def browser():
    pw = pytest.importorskip("playwright.sync_api")
    if not chrome_executable():
        from uiserver import BROWSER_PATH
        with pw.sync_playwright() as runtime:
            if not BROWSER_PATH.exists() and not Path(runtime.chromium.executable_path).is_file():
                pytest.skip("Playwright Chromium is not installed")
    with running_app() as url:
        runtime, browser, page, errors = open_page(url)
        try:
            assert not errors
            page.close()
            yield browser, url
        finally:
            browser.close()
            runtime.stop()


@pytest.fixture
def page(browser):
    browser, url = browser
    page = browser.new_page(viewport={"width": 1366, "height": 768})
    assert page.request.post(url + "/api/new-project", data={}).ok
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    with page.expect_response(lambda r: "/api/state" in r.url):
        page.goto(url)
    page.wait_for_function("typeof projectSnapshot === 'function' && receivedState")
    yield page
    page.close()
    assert not errors


def test_layout_uses_selected_frames_and_preserves_auto(page):
    result = page.evaluate("""() => {
        sourceEntries = Array.from({length: 10}, (_, i) => ({name: String(i)}));
        const results = [];
        for (let i = 10; i >= 5; i--) {
            results.push(resolvedCaptureLayout());
            removedSources.add(String(i-1));
        }
        setProjectSettings(projectSnapshot().settings);
        return [results, $("captureLayout").value, projectSnapshot().version];
    }""")
    ring = "ring6_zenith_nadir"
    assert result == [[ring, ring, ring, "custom", ring, "custom"], "auto", 2]


def test_collapsing_an_inspector_cannot_change_exposure_or_white_balance(page):
    result = page.evaluate("""() => {
        setProjectSettings({white_balance: false, exposure_compensation: true});
        const control = $("panoExposureCompensation");
        for (const checked of [false, true]) {
            control.checked = checked;
            control.dispatchEvent(new Event('input'));
        }
        document.querySelectorAll("details").forEach(el => el.open = false);
        const {white_balance, exposure_compensation} = projectSnapshot().settings;
        return [white_balance, exposure_compensation];
    }""")
    assert result == [False, True]


def test_patch_ray_round_trip_at_any_pitch_and_pixel_ratio(page):
    error = page.evaluate("""() => {
        const canvas = $("sphereCanvas");
        canvas.width = 1600; canvas.height = 840;
        canvas.getBoundingClientRect = () => ({left: 15, top: 35, width: 800, height: 420});
        let error = 0;
        for (const pitch of [-Math.PI/2, -0.3, 0, 0.9, Math.PI/2]) {
            sphere.pitch = pitch;
            for (const yaw of [-3.13, 0, 1.7]) {
                sphere.yaw = yaw;
                for (const [x, y] of [[10,10], [400,70], [650,235], [60,399]]) {
                    const ray = sphereRayAt(15+x, 35+y);
                    const [px, py] = patchProject(patchBasis(ray.lat, ray.lon).c);
                    error = Math.max(error, Math.hypot(px-2*x, py-2*y));
                }
            }
        }
        return error;
    }""")
    assert error < 1e-6


def test_live_render_has_priority_over_fast_colour(page):
    value = page.evaluate("""async () => {
        panoramaBase = "panorama.jpg";
        previewInFlight = livePreviewInFlight = true;
        scheduleLivePreview(0, "render");
        await new Promise(resolve => setTimeout(resolve, 20));
        scheduleLivePreview(0, "appearance_fast");
        await new Promise(resolve => setTimeout(resolve, 20));
        return [livePreviewQueued, livePreviewMode];
    }""")
    assert value == [True, "render"]


def test_viewer_initial_direction_respects_content_and_wrap(page):
    views = page.evaluate("""() => {
        const w = 360, h = 180, data = new Uint8ClampedArray(w * h * 4);
        const home = () => sphereHome({data, w, h});
        const row = (start, end, y = 90) => {
            for (let x = start; x < end; x++) data[(y*w + (x%w)) * 4 + 1] = 170;
        };
        const results = [home()];
        row(320, 400);
        results.push(home());
        row(30, 330);
        results.push(home());
        data.fill(0);
        row(50, 130);
        results.push(home());
        data.fill(0);
        row(150, 210, 72);
        results.push(home());
        return results;
    }""")
    assert views[0] == views[2] == {"yaw": 0, "pitch": 0}
    assert abs(views[1]["yaw"]) == pytest.approx(3.14159265)
    assert views[3]["yaw"] == pytest.approx(-1.57079633)
    assert views[4]["pitch"] == pytest.approx(-0.31415927)


def test_corner_resize_recovers_original_width_across_poles_and_wrap(page):
    error = page.evaluate("""() => {
        const canvas = $("sphereCanvas");
        canvas.width = 800; canvas.height = 400;
        canvas.getBoundingClientRect = () => ({left: 0, top: 0, width: 800, height: 400});
        let error = 0;
        for (const lat of [-Math.PI/2, -0.3, 0, 0.9, Math.PI/2]) {
            for (const lon of [-3.13, 0, 1.7]) {
                sphere.pitch = -lat; sphere.yaw = lon;
                patchState.entry = {lat, lon, half: 0.47};
                for (const [x, y] of patchCorners()) {
                    const size = patchHalfAngle(patchBasis(lat, lon), sphereRayAt(x, y));
                    error = Math.max(error, Math.abs(size - patchState.entry.half));
                }
            }
        }
        patchState.entry = null;
        return error;
    }""")
    assert error < 1e-6


@pytest.mark.parametrize("stage,pending", [("stale", False), ("optimized", True)])
def test_incomplete_edits_cannot_be_exported(page, stage, pending):
    assert page.evaluate("""([stage, pending]) => {
        needsOptimization = pending;
        applyStepGating({can_preview: true, panorama: "panorama.jpg", panorama_stage: stage,
                         recovery_pending: pending, status: "done"});
        return ["save", "panoSave"].every(id => $(id).disabled)
            && !$("openViewer").disabled && !$("sphereToggle").disabled;
    }""", [stage, pending])


@pytest.mark.parametrize("paint", [True, False])
def test_mask_error_keeps_canvas_dirty_and_editor_open(page, paint):
    page.route("**/api/mask", lambda r: r.fulfill(status=400, json={"error": "Disk full"}))
    result = page.evaluate("""async paint => {
        maskState.index = 0; maskState.dirty = maskState.ready = true;
        maskLayer.width = maskLayer.height = 12;
        if (paint) {
            const ctx = maskLayer.getContext("2d");
            ctx.fillStyle = "white";
            ctx.fillRect(0, 0, 5, 5);
        }
        $("maskEditor").hidden = false;
        await $("maskClose").onclick();
        return [maskState.dirty, $("maskEditor").hidden, $("status").textContent];
    }""", paint)
    assert result[:2] == [True, False]
    assert "Disk full" in result[2]


def test_failed_external_viewer_does_not_complete_the_step(page):
    page.route("**/api/open-viewer", lambda r: r.fulfill(status=400, json={"error": "Unavailable"}))
    assert page.evaluate("""async () => {
        $("viewerSelect").replaceChildren(new Option("Test", "native:test", true, true));
        applyStepGating({can_preview: true, panorama: "panorama.jpg", panorama_stage: "optimized",
                         status: "done"});
        await $("openViewer").onclick();
        return !stepDone[5] && !$("openViewer").disabled;
    }""")


def test_export_is_not_marked_complete_when_worker_starts(page):
    page.route("**/api/choose-save-path", lambda r: r.fulfill(json={"path": "finished.jpg"}))
    page.route("**/api/save", lambda r: r.fulfill(json={"ok": True}))
    page.route("**/api/state*", lambda r: r.fulfill(json={"status": "running", "progress": 5}))
    assert page.evaluate("""async () => {
        applyStepGating({can_preview: true, panorama: "panorama.jpg", panorama_stage: "optimized",
                         status: "done"});
        await saveFinished();
        return !stepDone[8] && $("save").disabled;
    }""")


def test_reordering_keeps_point_orientation_and_frame_exposure(page):
    result = page.evaluate("""() => {
        sourceEntries = ["a","b","c"].map((name,i) => ({name, index:i+1}));
        manualPoints = {"0-1":[[23,45,67,89]], "0-2":[[11,22,33,44]]};
        imageExposureEv = {0:0.75,1:-1.5};
        moveSource("a","c");
        const after = projectSnapshot();
        removeSource("b");
        const removed = projectSnapshot();
        $("undoRemove").click();
        return [after.manual_points,after.settings.image_exposure_ev,removed.manual_points,
                projectSnapshot().manual_points,selectedSourceNames()];
    }""")
    points = {"0-2": [[67, 89, 23, 45]], "1-2": [[33, 44, 11, 22]]}
    assert result == [points, {"0": -1.5, "2": 0.75}, {"0-1": [[33, 44, 11, 22]]}, points, ["b", "c", "a"]]


def wait_for_job(page, status):
    page.wait_for_function(
        "expected => !busy() && (lastState.status === expected || lastState.status === 'error')",
        arg=status, timeout=60000)
    actual, message = page.evaluate("[lastState.status, $('status').textContent]")
    assert actual == status, message


def test_folder_chooser_cancellation_and_manual_path_fallback(page, capture):
    page.route("**/api/choose-folder", lambda r: r.fulfill(status=400, json={"error": "No location was selected."}))
    page.click("#chooseFolder")
    page.wait_for_function("!busy() && $('status').textContent.includes('No location')")
    assert page.is_enabled("#chooseFolder") and page.is_hidden("#appDialog")
    page.unroute("**/api/choose-folder")
    page.route("**/api/choose-folder", lambda r: r.fulfill(status=400, json={"error": "Native chooser unavailable."}))
    page.click("#loadFolder")
    page.wait_for_selector("#appDialog[open]")
    assert page.is_disabled("#chooseFolder") and page.is_disabled("#openFromCanvas")
    page.fill("#enteredPath", capture)
    page.click("#appDialogOk")
    wait_for_job(page, "loaded")
    assert page.is_enabled("#run") and page.locator("#sourceImages .source-card").count() == 3


def test_github_update_and_save_dialog_fallback(page, tmp_path):
    page.route("**/api/update-check**", lambda r: r.fulfill(json={
        "current": "1.0.100.24", "source": "github", "newer": True,
        "latest": {"version": "1.0.100.25", "file": "panostitch_1.0.100.25_all.deb",
                   "release": "v1.0.100.25", "url": "https://github.com/example/update.deb",
                   "size": 1234},
        "command": "gh release download v1.0.100.25 -R larrybogo/panostitch -p panostitch_1.0.100.25_all.deb -D ~/Downloads",
    }))
    page.click('[aria-controls="helpMenu"]')
    page.click("#checkUpdates")
    page.wait_for_function("$('updateSummary').textContent.includes('1.0.100.25')")
    assert page.is_visible("#updateInstall")
    assert "gh release download" in page.inner_text("#updateCommand")
    page.click("#updateClose")
    page.route("**/api/choose-save-path", lambda r: r.fulfill(status=400, json={"error": "Save dialog failed."}))
    page.evaluate("window.exportPicker = choosePath('choose-save-path', 'test.jpg'); void 0")
    page.wait_for_selector("#appDialog[open]")
    assert page.inner_text("#appDialogOk") == "Save"
    page.click("#appDialogCancel")
    assert not page.evaluate("window.exportPicker")
    assert not page.evaluate("busy()")


def test_edit_and_export_workflow(page, capture, tmp_path):
    """Only the native path dialogs are substituted; all processing is real."""
    export = tmp_path / "final.jpg"
    project = tmp_path / "studio.panostitch"
    page.route("**/api/choose-save-path", lambda r: r.fulfill(json={"path": str(export)}))
    page.route("**/api/choose-project-path", lambda r: r.fulfill(json={"path": str(project)}))
    page.click("#enterPath")
    page.fill("#enteredPath", capture)
    page.click("#appDialogOk")
    wait_for_job(page, "loaded")
    assert page.locator("#sourceImages .source-card").count() == 3
    page.click("#setupCamera")
    page.select_option("#lensModel", "rectilinear")
    page.click("#run")
    wait_for_job(page, "aligned")
    assert page.is_visible("#alignmentResults")
    page.locator("#pairList button").last.click()
    selected = page.evaluate("selectedIndex")
    page.click("#preview")
    wait_for_job(page, "done")
    assert page.is_visible("#panoPanel")
    assert page.evaluate("selectedIndex") == selected
    page.click("#panoMapToggle")
    assert page.is_visible("#mapHint")
    page.click("#openViewer")
    page.wait_for_function("sphere.data && !$('sphereWrap').hidden")
    assert page.is_hidden("#mapHint")
    assert page.evaluate("""() => {
        const {width, height, data} = sphere.frame;
        const center = 4 * (Math.floor(height / 2) * width + Math.floor(width / 2));
        return data[center] > 10;
    }""")
    page.click("#panoFullscreen")
    assert page.is_hidden("#inspector")
    page.click("#fullscreenInspector")
    assert page.is_visible("#inspector")
    page.keyboard.press("Escape")
    assert page.is_hidden("#fullscreenInspector")
    page.click("#activityButton")
    page.click("#timingHistory summary")
    assert "Align" in page.inner_text("#timingList") and "Preview" in page.inner_text("#timingList")
    page.keyboard.press("Escape")
    assert page.is_hidden("#activity")
    page.click("#sphereToggle")
    with page.expect_popup() as window:
        page.click("#controlEditorButton")
    editor = window.value
    errors = []
    editor.on("pageerror", lambda exc: errors.append(str(exc)))
    editor.wait_for_load_state()
    editor.wait_for_function("editorControlPoints.length > 0 && $('editorRightImg').naturalWidth > 0")
    editor.locator("#editorLeftOverlay .editor-point.auto").first.hover()
    assert editor.locator(".editor-point.highlight").count() == 2
    before_zoom = editor.locator(".editor-point.auto").count()
    editor.click("#zoomIn")
    assert editor.locator(".editor-point.auto").count() >= before_zoom
    editor.click("#zoomFit")
    editor.click("#showAutoPoints")
    # A true correspondence is needed for the subsequent global refinement.
    for side in ["Left", "Right"]:
        x, y = editor.evaluate("""side => {
            const point = reports[pairForEditor()].control_points[0];
            return point[side.toLowerCase()].map(v => v * editorZoom);
        }""", side)
        editor.locator(f"#editor{side}Img").click(position={"x": x, "y": y})
    page.wait_for_function("editorDirty && $('save').disabled")
    assert editor.locator(".editor-point.manual").count() == 2
    manual = page.evaluate("manualPoints")
    marker = editor.locator("#editorLeftOverlay .editor-point.manual").bounding_box()
    x, y = marker["x"] + marker["width"] / 2, marker["y"] + marker["height"] / 2
    editor.mouse.move(x, y)
    editor.mouse.down()
    editor.mouse.move(x + (12 if x < 300 else -12), y, steps=3)
    editor.mouse.up()
    page.wait_for_function("old => JSON.stringify(manualPoints) !== JSON.stringify(old)", arg=manual)
    assert editor.locator(".editor-point.manual").count() == 2
    editor.keyboard.press("Control+z")
    page.wait_for_function("old => JSON.stringify(manualPoints) === JSON.stringify(old)", arg=manual)
    editor.click("#editorMerge")
    wait_for_job(editor, "merged")
    page.wait_for_function("lastState.panorama_stage === 'stale' && !busy()")
    editor.click("#editorBack")
    assert not errors
    page.click("#maskButton")
    page.wait_for_function("maskState.ready")
    page.locator("#maskCanvas").click(position={"x": 12, "y": 12}, modifiers=["Shift"])
    assert not page.evaluate("maskHasContent()")
    page.locator("#maskCanvas").click(position={"x": 8, "y": 8})
    page.wait_for_function("!maskState.dirty && lastState.masked_images.includes(0)")
    page.click("#maskInvert")
    page.wait_for_function("!maskState.dirty && $('maskReadout').textContent.startsWith('Hidden: 9')")
    page.click("#maskUndo")
    page.wait_for_function("!maskState.dirty && !$('maskReadout').textContent.startsWith('Hidden: 9')")
    page.locator("#maskStrip button").nth(1).click()
    page.wait_for_function("maskState.ready && maskState.index === 1")
    assert not page.evaluate("maskHasContent()")
    page.locator("#maskStrip button").first.click()
    page.wait_for_function("maskState.ready && maskState.index === 0")
    assert page.evaluate("maskHasContent()")
    page.click("#maskOptimize")
    wait_for_job(page, "done")
    page.focus("#panoPostSaturation")
    old = page.evaluate("lastState.preview_generation")
    page.keyboard.press("ArrowLeft")
    page.wait_for_function("old => !busy() && lastState.preview_generation > old", arg=old)
    assert page.is_enabled("#save")
    page.click("#saveProject")
    page.wait_for_function("!busy() && !projectDirty")
    data = json.loads(project.read_text(encoding="utf-8"))
    assert data["masks"] and data["manual_points"] and data["version"] == 2
    assert data["settings"]["post_saturation"] < 1
    page.click("#panoMapToggle")
    page.click("#save")
    page.wait_for_function("stepDone[8] && !busy()")
    assert export.read_bytes() == page.request.get(page.url + "artifact/panorama.jpg").body()
    page.click('[aria-controls="fileMenu"]')
    page.click("#openProject")
    wait_for_job(page, "loaded")
    assert page.evaluate("manualPoints") == data["manual_points"]
    assert page.evaluate("lastState.masked_images") == [0]
    assert page.is_disabled("#save")


def test_saved_patch_survives_refresh_and_full_stitch(page, capture, tmp_path):
    project = tmp_path / "patched.panostitch"
    page.route("**/api/choose-project-path", lambda r: r.fulfill(json={"path": str(project)}))
    page.select_option("#lensModel", "rectilinear")
    page.evaluate("path => loadFolder(path)", capture)
    wait_for_job(page, "loaded")
    page.click("#run")
    wait_for_job(page, "aligned")
    page.click("#preview")
    wait_for_job(page, "done")
    page.click("#panoMapToggle")
    page.click("#nadirPatch")
    assert page.is_hidden("#mapHint") and page.is_disabled("#save")
    # A rectilinear three-frame strip covers only the horizon. The black
    # nadir is constant, so a fill there quite correctly has no effect.
    for _ in range(14):
        page.press("#sphereCanvas", "ArrowUp")
    page.wait_for_function("sphere.data && sphere.source === $('panoImg').src")
    for _ in range(60):
        if page.evaluate("""() => {
            const {w, h, data, yaw} = sphere;
            const x = Math.round((yaw/(2*Math.PI) + 0.5)*w);
            return [-0.04, 0, 0.04].every(k =>
                data[4 * (Math.floor(h/2)*w + (x + Math.round(k*w) + w)%w)] > 10);
        }"""):
            break
        page.press("#sphereCanvas", "ArrowRight")
    else:
        pytest.fail("No covered region to brush on the stitched horizon")
    page.click("#sphereCanvas")
    page.wait_for_function("patchState.entry && !patchState.working")
    assert page.is_hidden("#patchBox")
    original = page.request.get(page.url + "artifact/panorama.jpg").body()
    assert page.is_disabled("#patchSave") and page.is_disabled("#patchUndo")
    result = page.evaluate('api("patch/save", {id: patchState.entry.id})')
    assert not result["edited"]
    assert page.is_visible("#patchPanel")
    assert page.request.get(page.url + "artifact/panorama.jpg").body() == original
    page.click("#patchCanvas")
    page.wait_for_function("patchState.edited && !patchState.working")
    assert page.is_enabled("#patchSave") and page.is_enabled("#patchUndo")
    draft = page.evaluate("patchState.entry.id")
    pixels = page.evaluate("$('patchCanvas').toDataURL()")
    page.once("dialog", lambda dialog: dialog.accept())
    page.reload()
    page.wait_for_function("receivedState && !patchState.working")
    assert page.is_visible("#patchCanvas") and page.is_enabled("#patchSave")
    assert page.is_disabled("#save") and page.is_disabled("#preview")
    assert page.evaluate("patchState.entry.id") == draft
    assert page.evaluate("$('patchCanvas').toDataURL()") == pixels
    assert page.request.get(page.url + "artifact/panorama.jpg").body() == original
    page.click("#patchSave")
    page.wait_for_function("!patchState.working")
    assert page.evaluate("lastState.patch_count") == 1, page.inner_text("#status")
    assert page.request.get(page.url + "artifact/panorama.jpg").body() != original
    assert page.is_hidden("#patchPanel")
    assert page.is_enabled("#save") and page.is_visible("#sphereCanvas")
    # A late close from a second view of the draft must not undo an applied edit.
    page.evaluate('id => api("patch/discard", {id, draft_only: true})', draft)
    page.reload()
    page.wait_for_function("receivedState && lastState.patch_count === 1")
    page.select_option("#outputRes", "full")
    assert page.is_disabled("#save")
    page.click("#preview")
    wait_for_job(page, "done")
    assert page.evaluate("lastState.full_resolution && lastState.patch_count === 1")
    assert page.is_enabled("#save")
    page.click("#saveProject")
    page.wait_for_function("!busy() && !projectDirty")
    assert len(json.loads(project.read_text(encoding="utf-8"))["patches"]) == 1


def test_camera_change_detaches_editor_and_survives_reload(page, capture):
    page.select_option("#lensModel", "rectilinear")
    page.evaluate("path => loadFolder(path)", capture)
    wait_for_job(page, "loaded")
    page.click("#run")
    wait_for_job(page, "aligned")
    with page.expect_popup() as window:
        page.click("#controlEditorButton")
    child = window.value
    child.wait_for_load_state()
    child.wait_for_function("receivedState && reports.length")
    page.click("#setupCamera")
    page.select_option("#lensModel", "full_frame_fisheye")
    child.wait_for_function("editorDetached")
    assert child.is_disabled("#editorMerge")
    child.close()
    assert page.evaluate("persistRecoveryCheckpoint()")
    page.reload()
    page.wait_for_function("receivedState")
    assert page.evaluate("alignmentChanged")
    assert page.is_disabled("#preview") and page.is_disabled("#controlEditorButton")
    assert page.input_value("#lensModel") == "full_frame_fisheye"


def test_queued_colour_edits_finish_before_repeat_export(page, capture, tmp_path):
    page.select_option("#lensModel", "rectilinear")
    page.evaluate("path => loadFolder(path)", capture)
    wait_for_job(page, "loaded")
    page.click("#run")
    wait_for_job(page, "aligned")
    page.click("#preview")
    wait_for_job(page, "done")
    initial = page.evaluate("lastState.preview_generation")
    first = page.request.get(page.url + "artifact/panorama.jpg").body()
    # Queue the release while the fast request is active. This exercises a
    # real render and its successor, independent of the machine's speed.
    assert page.evaluate("""async () => {
        const slider = $("panoPostSaturation");
        slider.value = "0.83";
        pendingRender = true;
        await buildPreview(true, "appearance_fast");
        slider.value = "0.43";
        slider.dispatchEvent(new Event("change"));
        return livePreviewQueued && $("save").disabled;
    }""")
    page.wait_for_function("n => !busy() && lastState.preview_generation >= n + 2", arg=initial, timeout=60000)
    assert page.evaluate("!lastState.provisional && lastState.project.settings.post_saturation === 0.43")
    assert page.is_enabled("#save")
    expected = page.request.get(page.url + "artifact/panorama.jpg").body()
    assert expected != first
    targets = [tmp_path / "first.jpg", tmp_path / "second.jpg"]
    paths = iter(targets)
    page.route("**/api/choose-save-path", lambda r: r.fulfill(json={"path": str(next(paths))}))
    for path in targets:
        page.click("#save")
        page.wait_for_function("p => !busy() && lastState.saved_path === p", arg=str(path))
        assert path.read_bytes() == expected
    assert page.is_enabled("#save")
