// A single set of inputs drives the inspector, project file and render requests.
// Hiding or moving the inspector never changes the current settings.
const cameraFields = {
  lens_model: "lensModel", surface: "surface", capture_layout_mode: "captureLayout",
  work_megapix: "detectRes", cpu_threads: "cpuThreads", ratio: "ratio",
  ransac_thresh_px: "ransac", min_inliers: "minInliers",
};
const photoFields = {
  exposure_compensation: "panoExposureCompensation", white_balance: "panoWhiteBalance",
  find_optimum_seams: "panoFindOptimumSeams", blend_bands: "panoBlendBands",
  tone_mapping: "panoToneMapping", tone_brightness: "panoToneBrightness",
  tone_shadow_boost: "panoToneShadows", tone_highlight_reduce: "panoToneHighlights",
  tone_compression: "panoToneCompression", post_process: "panoPostProcess",
  post_exposure_ev: "panoPostExposure", post_saturation: "panoPostSaturation",
};
const fields = {...cameraFields, ...photoFields};
const numericFields = new Set(["detectRes", "cpuThreads", "ratio", "ransac", "minInliers", "panoBlendBands"]);
const defaults = Object.fromEntries(Object.entries(fields).map(([key, id]) => [key, fieldValue(id)]));
let projectPath = "";
let projectDirty = false;
let originalProject = {};
let checkpointTimer = null;
let checkpointInFlight = null;
let changesToSave = false;

function fieldValue(id) {
  const el = $(id);
  if (el.type === "checkbox") return el.checked;
  if (el.type === "range" || numericFields.has(id)) {
    let value = parseFloat(el.value);
    if (!Number.isFinite(value)) value = Number(el.defaultValue);
    if (el.min) value = Math.max(Number(el.min), value);
    if (el.max) value = Math.min(Number(el.max), value);
    return el.step === "1" ? Math.round(value) : value;
  }
  return el.value;
}
function resolvedCaptureLayout() {
  if ($("captureLayout").value !== "auto") return $("captureLayout").value;
  const count = selectedSourceNames().length;
  if (!count) return "auto";
  return [6, 8, 9, 10].includes(count) ? "ring6_zenith_nadir" : "custom";
}
function currentSettings() {
  const settings = {...originalProject.settings};
  for (const [name, id] of Object.entries(fields)) settings[name] = fieldValue(id);
  return {...settings, capture_layout: resolvedCaptureLayout(), output_full: $("outputRes").value === "full",
    patch_editor: $("patchEditor").value, viewer: $("viewerSelect").value, image_exposure_ev: {...imageExposureEv}};
}
function projectSnapshot() {
  return {
    ...originalProject, format: "panostitch-project", version: 2,
    image_folder: $("path").value.trim(), image_order: selectedSourceNames(),
    excluded_images: [...removedSources], settings: currentSettings(),
    manual_points: manualPoints, save_path: $("savePath").value.trim(),
  };
}
function setFields(group, values) {
  for (const [key, id] of Object.entries(group)) {
    const input = $(id);
    const value = values[key] ?? defaults[key];
    if (input.type === "checkbox") input.checked = Boolean(value);
    else {
      if (input.tagName === "SELECT" && numericFields.has(id) && Number(value) > 0 &&
          !Array.from(input.options).some(o => o.value === String(value))) {
        input.add(new Option(String(value) + (id === "detectRes" ? " MP" : ""), String(value)));
      }
      input.value = String(value);
      if (input.value === "") input.value = String(defaults[key]);
    }
    updateReadout(input);
  }
}
function setProjectSettings(values = {}) {
  setFields(fields, {...values, capture_layout_mode: values.capture_layout_mode || values.capture_layout || "auto"});
  $("outputRes").value = values.output_full ? "full" : "preview";
  for (const [key, id] of [["patch_editor", "patchEditor"], ["viewer", "viewerSelect"]]) {
    const select = $(id);
    select.value = values[key] || "";
    if (select.selectedIndex < 0) select.selectedIndex = 0;
  }
  imageExposureEv = {...values.image_exposure_ev};
  renderImageExposure();
  updateCameraInfo();
}
function updateReadout(input) {
  if (input.type !== "range") return;
  const output = input.parentElement.querySelector("output");
  if (output) output.value = Number(input.value).toFixed(2);
}
function updateCameraInfo() {
  const lens = $("lensModel").value;
  const count = selectedSourceNames().length;
  const layout = resolvedCaptureLayout();
  $("sensorNote").textContent = {
    circular_fisheye: "Equisolid · 131.36° field of view",
    full_frame_fisheye: "Fisheye image covering the full sensor",
    rectilinear: "Standard or wide-angle perspective lens",
  }[lens];
  $("layoutHint").hidden = layout === "auto";
  $("layoutHint").textContent = layout === "custom" ? "No fixed ring or pole positions." :
    layout === "ring6_zenith_patch" ? "6 around, then zenith and a floor patch." :
    ({6: "6 around · frame 6 closes the ring with 1.",
      8: "6 around, then zenith and nadir.",
      9: "6 around, then zenith and two nadirs.",
      10: "6 around, then zenith, two nadirs and a floor patch."})[count] || "Use 6, 8, 9 or 10 frames for this layout.";
  $("sizeHint").textContent = $("outputRes").value === "full"
    ? "Stitch at native resolution before export. This takes longer."
    : "Export uses the last stitched resolution.";
  const threads = Number($("cpuThreads").value);
  withIcon($("threadInfo"), "cpu", threads ? `${threads} thread${threads === 1 ? "" : "s"}` : "Auto threads");
}
function renderImageExposure() {
  const container = $("imageExposureList");
  container.replaceChildren();
  selectedSourceNames().forEach((name, index) => {
    const label = document.createElement("label");
    const input = document.createElement("input");
    const output = document.createElement("output");
    label.className = "image-exposure";
    label.title = name;
    Object.assign(input, {type: "range", min: "-5", max: "5", step: "0.05", value: imageExposureEv[index] ?? 0});
    input.setAttribute("aria-label", `Frame ${index + 1} exposure in EV`);
    label.append(String(index + 1), input, output);
    const readout = () => { output.value = `${Number(input.value) > 0 ? "+" : ""}${Number(input.value).toFixed(2)} EV`; };
    readout();
    for (const event of ["input", "change"]) input.addEventListener(event, () => {
      imageExposureEv[index] = Number(input.value);
      readout();
      photoChanged(event === "input" ? "appearance_fast" : "appearance");
    });
    container.append(label);
  });
}

function setProjectDirty(value = true) {
  projectDirty = value;
  $("projectDirty").hidden = !value;
  const path = projectPath || $("path").value;
  const name = path.split(/[\\/]/).filter(Boolean).pop() || "Untitled project";
  $("projectName").textContent = name;
  $("projectName").title = path;
  document.title = `${editorPage ? "Control points · " : ""}${value ? "* " : ""}${name} · Panostitch`;
}

// Coalesce edits, serialize checkpoints and flush any outstanding write before
// starting a worker. Child windows only update points, never camera settings.
function scheduleRecoveryCheckpoint() {
  if (!lastState.session_id || editorDetached) return;
  changesToSave = true;
  clearTimeout(checkpointTimer);
  checkpointTimer = setTimeout(() => persistRecoveryCheckpoint(), 250);
}
async function persistRecoveryCheckpoint() {
  clearTimeout(checkpointTimer);
  if (checkpointInFlight) await checkpointInFlight;
  if (!changesToSave || !lastState.session_id || editorDetached) return true;
  changesToSave = false;
  const payload = {manual_points: manualPoints, recovery_pending: needsOptimization || editorDirty};
  if (!editorPage) Object.assign(payload, {
    project: projectSnapshot(), order_changed: alignmentChanged, stale: pendingRender,
  });
  const request = api("checkpoint", payload).then(() => true).catch(error => {
    changesToSave = true;
    setStatus(`Recovery checkpoint failed: ${error.message}`, true);
    return false;
  });
  checkpointInFlight = request;
  const result = await request;
  if (checkpointInFlight === request) checkpointInFlight = null;
  return result;
}
function invalidateAlignment() {
  alignmentChanged = true;
  needsOptimization = editorDirty = pendingRender = false;
  markStep(3, false);
  markStep(4, false);
  markStep(5, false);
  markStep(8, false);
  broadcastSession({type: "invalidated"});
  showView("sources");
  setStatus("Align images again to use the updated capture.");
}
function cameraChanged(id) {
  updateCameraInfo();
  if (!sourceEntries.length) return;
  markStep(2);
  if (id === "outputRes" || id === "surface") {
    if (panoramaBase) {
      pendingRender = true;
      markStep(4, false);
      markStep(8, false);
      setStatus("Stitch again to use the new output settings.");
    }
  } else if (!["cpuThreads", "viewerSelect", "patchEditor"].includes(id)) {
    if (reports.length || lastState.can_preview) invalidateAlignment();
    drawSources();
  }
  setProjectDirty();
  scheduleRecoveryCheckpoint();
  applyStepGating();
}
function photoChanged(mode) {
  setProjectDirty();
  if (!panoramaBase || !hasAlignment(lastState) || needsOptimization || lastState.panorama_stage === "stale") {
    scheduleRecoveryCheckpoint();
    return;
  }
  pendingRender = true;
  markStep(8, false);
  scheduleLivePreview(mode === "appearance_fast" ? 150 : 70, mode);
}
for (const id of [...Object.values(cameraFields), "outputRes", "viewerSelect", "patchEditor"]) {
  $(id).addEventListener("change", () => {
    if ($(id).type === "number") $(id).value = fieldValue(id);
    cameraChanged(id);
  });
}
for (const id of Object.values(photoFields)) {
  const el = $(id);
  if (el.type === "range") el.addEventListener("input", () => {
    updateReadout(el);
    photoChanged("appearance_fast");
  });
  el.addEventListener("change", () => {
    if (el.type === "number") el.value = fieldValue(id);
    updateReadout(el);
    photoChanged(["panoFindOptimumSeams", "panoBlendBands"].includes(id) ? "render" : "appearance");
  });
}
$("imageExposureReset").onclick = () => {
  imageExposureEv = {};
  renderImageExposure();
  photoChanged("appearance");
};
$("resetSettings").onclick = async () => {
  const photo = document.body.dataset.view === "panorama";
  if (!(await dialog("Reset settings?", photo ? "Reset colour, exposure, tone and blending for every frame." :
    "Restore the default capture and output settings. Existing frames and edits will be kept.",
    {confirm: true, action: "Reset"}))) return;
  if (photo) {
    setFields(photoFields, {});
    imageExposureEv = {};
    renderImageExposure();
    photoChanged("render");
  } else {
    setFields(cameraFields, {});
    $("outputRes").value = "preview";
    cameraChanged("lensModel");
  }
};

async function loadApplications(key, id) {
  const select = $(id);
  const viewer = key === "viewers";
  try {
    const choices = (await api(key))[key] || [];
    const chosen = select.value || originalProject.settings?.[viewer ? "viewer" : "patch_editor"];
    select.replaceChildren(...choices.map(item => new Option(item.name, item.id)));
    if (viewer) select.prepend(new Option("Built-in viewer", ""));
    if (!select.options.length) select.add(new Option("No external editor found", ""));
    select.value = chosen || "";
    if (select.selectedIndex < 0) select.selectedIndex = 0;
  } catch {
    select.replaceChildren(new Option(viewer ? "Built-in viewer" : "External editor unavailable", ""));
  }
  if (!viewer && !$("patchPanel").hidden) patchButtons();
}
async function choosePath(action, path, mode = "") {
  // A native picker can open behind the browser. Acknowledge the click and
  // prevent a second dialog from targeting a different capture.
  if (busy()) return "";
  choosingPath = true;
  const saving = action === "choose-save-path" || mode === "save";
  const label = action === "choose-folder" ? "folder" : saving ? "save" : "file";
  setStatus(`Waiting for the ${label} dialog. Check behind this window if you can't see it.`);
  applyStepGating();
  try {
    const result = await api(action, {path, mode});
    setStatus("Location selected.");
    return result.path;
  } catch (error) {
    if (/unavailable|(?:chooser|dialog) failed/i.test(error.message)) {
      const value = await dialog("Enter a local path", error.message, {path, action: saving ? "Save" : "Open"});
      setStatus(value ? "Location selected." : "No location was selected.");
      return value;
    }
    setStatus(error.message, !/no .* selected/i.test(error.message));
    return "";
  } finally {
    choosingPath = false;
    applyStepGating();
  }
}
async function confirmReplacement() {
  if (!projectDirty && !lastState.unsaved && !lastState.recovery_available) return true;
  return dialog("Replace this session?", "Save a project to keep your edits or export your panorama first. Replacing the session replaces its recovery copy.",
    {confirm: true, action: "Replace session"});
}
async function saveProject() {
  if ($("saveProject").disabled) return;
  const path = await choosePath("choose-project-path", projectPath || $("path").value, "save");
  if (!path) return;
  submitting = true;
  applyStepGating();
  try {
    await persistRecoveryCheckpoint();
    const data = await api("save-project", {path, project: projectSnapshot()});
    projectPath = data.path;
    setProjectDirty(false);
    setStatus(`Project saved to ${data.path}.`);
  } catch (error) { setStatus(error.message, true); }
  finally { submitting = false; applyStepGating(); }
}
async function openProject() {
  if (busy()) return;
  const path = await choosePath("choose-project-path", projectPath || $("path").value, "open");
  if (!path || !(await confirmReplacement())) return;
  try {
    const {project} = await api("open-project", {path});
    await startJob("load", {path: project.image_folder, project}, {projectPath: path});
  } catch (error) { setStatus(error.message, true); }
}
async function loadFolder(path) {
  if (!path || busy() || !(await confirmReplacement())) return;
  const settings = {...currentSettings(), image_exposure_ev: {}};
  await startJob("load", {path, project: {settings, image_folder: path}});
}
async function resetEverything() {
  if (!(await confirmReplacement())) return;
  try {
    await persistRecoveryCheckpoint();
    await api("new-project", {});
    broadcastSession({type: "invalidated"});
    await poll();
  } catch (error) { setStatus(error.message, true); }
}
$("saveProject").onclick = $("saveProjectMenu").onclick = saveProject;
$("openProject").onclick = $("openFromCanvas").onclick = openProject;
$("newProject").onclick = resetEverything;
$("browseMenu").onclick = $("loadFolder").onclick = $("chooseFolder").onclick = async () => {
  const folder = await choosePath("choose-folder", $("path").value);
  if (folder) await loadFolder(folder);
};
$("enterPathMenu").onclick = $("enterPath").onclick = async () => {
  const folder = await dialog("Load images", "Enter the folder containing your source photographs.",
    {path: $("path").value, action: "Load images"});
  if (folder) await loadFolder(String(folder).replace(/^"(.*)"$/, "$1"));
};
