// Shared session state. All editor windows refer to one local server session.
const $ = id => document.getElementById(id);
const DEFAULT_SAVE = $("savePath").value;
const editorParams = new URLSearchParams(location.search);
const editorPage = editorParams.get("control-editor") === "1";
const actions = Array.from(document.querySelectorAll("#steps button"));
const stepDone = {};
let lastState = {status: "idle"};
let submitting = false;
let choosingPath = false;
let pendingRender = false;
let alignmentChanged = false;
let previewInFlight = false;
let livePreviewInFlight = false;
let livePreviewQueued = false;
let livePreviewMode = null;
let livePreviewTimer = null;
let sourceEntries = [];
const removedSources = new Set();
let imageExposureEv = {};
let reports = [];
let selectedIndex = -1;
let viewMode = "points";
let panoramaBase = "";
let panoramaOverlay = "";
let showPanoramaOverlay = false;
let manualPoints = {};
let pendingPoint = null;
let editorLeftIndex = Number(editorParams.get("left") ?? -1);
let editorRightIndex = Number(editorParams.get("right") ?? -1);
const EDITOR_DEFAULT_ZOOM = 0.18;
let editorZoom = EDITOR_DEFAULT_ZOOM;
let editorFit = false;
let lastEditorPair = "";
let editorControlPoints = [];
let draggingManual = null;
let needsOptimization = false;
let editorDirty = false;
let editorDetached = false;

function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  use.setAttribute("href", "/web/icons.svg#" + name);
  svg.append(use);
  return svg;
}
function withIcon(el, name, label) {
  el.replaceChildren(icon(name), document.createTextNode(label));
}
document.querySelectorAll("[data-icon]").forEach(el => el.prepend(icon(el.dataset.icon)));
actions.forEach((button, index) => {
  $("done" + (index + 1)).append(icon("check"));
  button.setAttribute("aria-label", button.textContent.trim());
  stepDone[index + 1] = false;
});

async function api(action, payload, options = {}) {
  const request = payload === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({session_id: lastState.session_id, ...payload}),
  };
  const response = await fetch("/api/" + action, {...request, ...options});
  const result = await response.json();
  if (!response.ok || result.error) throw new Error(result.error || `Request failed (${response.status}).`);
  return result;
}

function uiLog(level, message) {
  api("ui-log", {level, message: String(message)}, {keepalive: true}).catch(() => {});
}
window.addEventListener("error", event => uiLog("error", `${event.message} at ${event.filename}:${event.lineno}`));
window.addEventListener("unhandledrejection", event => {
  uiLog("error", event.reason?.stack || event.reason);
  setStatus(event.reason?.message || "The operation failed. Please try again.", true);
});

function setStatus(message, error = false, summary = "") {
  const text = String(message || "Ready");
  $("status").textContent = summary || text;
  $("activityButton").title = text + "\nView activity and timings";
  $("activityButton").classList.toggle("error", error);
  if (!$("maskEditor").hidden) {
    $("maskMessage").textContent = text;
    $("maskMessage").classList.toggle("error", error);
  }
  const log = $("activityLog");
  if (log.firstChild?.dataset.message === text) return;
  const line = document.createElement("p");
  const time = document.createElement("time");
  time.textContent = new Date().toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit"});
  line.dataset.message = text;
  line.append(time, text);
  log.prepend(line);
  while (log.childElementCount > 60) log.lastChild.remove();
}

function updateActivity(data) {
  // Leave full paths, per-frame coverage and detailed diagnostics in Activity.
  const summaries = {
    loaded: data.images === 1 ? "Loaded one frame. Choose at least two overlapping images to align." :
      `Loaded ${data.images} frames. Check the capture order and camera setup.`,
    aligned: data.layout ? `Cameras solved. ${data.verified} verified pairs. Inspect overlaps or stitch the image.` : "",
    merged: "Alignment refined. Stitch again to apply your control points.",
  };
  let summary = summaries[data.status];
  if (data.status === "done" && data.operation === "Preview complete") {
    if (data.provisional) summary = livePreviewQueued ? "Updating colour…" : "Temporary preview. Stitch before exporting.";
    else if (data.alignment_warning) summary = data.alignment_warning;
    else if ($("outputRes").value === "full" && !data.full_resolution) {
      summary = "Colour preview ready. Stitch at full resolution before export.";
    } else {
      const label = data.full_resolution ? "Full-resolution panorama" : "Preview";
      summary = `${label} ready. Check the seams in the stitch map or explore the 360° view.`;
    }
  }
  if (data.message) setStatus(data.message, data.status === "error", summary);
  if (!data.timings?.length) return;
  $("timingHistory").hidden = false;
  $("timingList").replaceChildren(...data.timings.slice().reverse().map(entry => {
    const row = document.createElement("div");
    const duration = document.createElement("strong");
    duration.textContent = `${entry.seconds} s`;
    row.append(`${entry.when} · ${entry.operation || "Run"} · ${entry.images} frames`, duration);
    return row;
  }));
}

function dialog(title, message, {confirm = false, path, action = "OK"} = {}) {
  const panel = $("appDialog");
  if (panel.open) return Promise.resolve(false);
  $("appDialogTitle").textContent = title;
  $("appDialogMessage").textContent = message;
  $("appDialogCancel").hidden = !confirm && path === undefined;
  $("appDialogOk").textContent = action;
  $("pathField").hidden = path === undefined;
  $("enteredPath").value = path || "";
  panel.returnValue = "cancel";
  panel.showModal();
  if (path !== undefined) {
    $("enteredPath").focus();
    $("enteredPath").select();
  } else {
    $(confirm ? "appDialogCancel" : "appDialogOk").focus();
  }
  return new Promise(resolve => panel.addEventListener("close", () => {
    resolve(panel.returnValue === "ok" && (path === undefined || $("enteredPath").value.trim()));
  }, {once: true}));
}
$("appDialogCancel").onclick = () => $("appDialog").close("cancel");

function markStep(n, done = true, detail = "") {
  stepDone[n] = done;
  const badge = $("done" + n);
  badge.hidden = !done;
  badge.title = detail || "Complete";
  badge.setAttribute("aria-label", badge.title);
  actions[n - 1].classList.toggle("complete", done);
  actions[n - 1].setAttribute("aria-description", done ? badge.title : "");
}
function currentStep(n) {
  actions.forEach((button, i) => {
    button.classList.toggle("current", i === n - 1);
    if (i === n - 1) button.setAttribute("aria-current", "step");
    else button.removeAttribute("aria-current");
  });
}
function busy() {
  return submitting || choosingPath || lastState.status === "running" || previewInFlight || livePreviewQueued;
}
function hasAlignment(data) {
  return !alignmentChanged && Boolean(data.can_preview || data.panorama);
}
function currentPanorama(data) {
  return hasAlignment(data) && data.panorama && ["initial", "optimized"].includes(data.panorama_stage)
    && !needsOptimization && !editorDirty && !data.recovery_pending && !pendingRender
    && !data.provisional && !($("outputRes").value === "full" && !data.full_resolution);
}
function applyStepGating(data = lastState) {
  lastState = data;
  const working = busy();
  const painting = !$("patchPanel").hidden;
  const locked = working || painting;
  const count = selectedSourceNames().length;
  const aligned = hasAlignment(data);
  const current = currentPanorama(data);
  const pairs = reports.length && !alignmentChanged;
  const available = Boolean(data.completed_panorama || data.panorama);
  const disable = (ids, value) => ids.split(" ").forEach(id => { $(id).disabled = Boolean(value); });
  disable("loadFolder chooseFolder openFromCanvas enterPath newProject openProject browseMenu enterPathMenu", locked);
  disable("saveProject saveProjectMenu", locked || !count);
  disable("setupCamera", locked || !count);
  disable("run", locked || count < 2);
  disable("preview", locked || !aligned);
  disable("controlEditorButton controlMode", locked || !pairs);
  disable("maskButton", locked || !aligned);
  disable("save panoSave exportMenu nadirPatch", locked || !current);
  disable("openViewer", locked || !available);
  disable("patchSavePano", working || !current || Boolean(patchState.entry) || patchState.working);
  disable("editorMerge", working || !needsOptimization || editorDetached);
  disable("panoramaTab", !available);
  disable("alignmentTab pointsMenu matchesMenu warpMenu", !pairs || painting);
  disable("sourcesTab", painting);
  disable("panoMapToggle", !available || !data.panorama_overlay || data.panorama_stage === "stale" || painting);
  disable("sphereToggle", !available || painting);
  disable("panoFullscreen", !document.body.classList.contains("fullscreen") && !available);
  disable("resetSettings", locked);
  $("sourceImages").inert = locked;
  $("sourceTools").inert = locked;
  $("undoRemove").disabled = locked;
  $("setupBody").inert = locked;
  $("outputGroup").inert = locked;
  $("photoSettings").inert = painting || cancelling || (working && !livePreviewInFlight && !livePreviewQueued);
  $("controlEditor").querySelector(".control-workbench").inert = working || editorDetached;
  $("recoveryBar").hidden = !data.recovery_available || working;
  $("saveState").classList.toggle("dirty", Boolean(available && (!current || data.unsaved)));
  $("saveState").textContent = !available ? "" : working ? "Updating…" : !current ?
    "Stitch to apply changes" : data.unsaved ? "Not exported" : "Exported";
  if (!count) currentStep(1);
  else if (!aligned) currentStep(stepDone[2] ? 3 : 2);
  else if (!current) currentStep(4);
  else currentStep(stepDone[8] ? 0 : 8);
}

function clockTime(seconds) {
  const whole = Math.floor(seconds);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}
let progressTimer;
let progressStartedAt;
let cancelling = false;
function showProgress(title, detail, percent = 0, cancellable = false) {
  const value = Math.max(0, Math.min(100, Math.round(percent || 0)));
  $("progressTitle").textContent = cancelling ? "Cancelling…" : title;
  $("progressDetail").textContent = detail === title ? "" : detail;
  $("progressDetail").title = detail || "";
  $("progressFill").style.width = `${value}%`;
  $("progressPercent").textContent = `${value}%`;
  $("cancelProgress").hidden = !cancellable;
  $("cancelProgress").disabled = cancelling;
  $("progressModal").classList.add("visible");
  $("activityButton").hidden = !$("progressModal").classList.contains("floating");
  if (!progressTimer) {
    progressStartedAt = performance.now();
    const tick = () => { $("progressStatus").textContent = clockTime((performance.now() - progressStartedAt) / 1000); };
    tick();
    progressTimer = setInterval(tick, 500);
  }
}
function hideProgress() {
  clearInterval(progressTimer);
  progressTimer = null;
  cancelling = false;
  $("progressModal").classList.remove("visible");
  $("activityButton").hidden = false;
}
$("cancelProgress").onclick = async () => {
  cancelling = true;
  if (livePreviewInFlight) {
    clearTimeout(livePreviewTimer);
    livePreviewQueued = false;
    livePreviewMode = null;
    $("photoSettings").inert = true;
  }
  $("cancelProgress").disabled = true;
  try { await api("cancel", {}); }
  catch (error) { cancelling = false; setStatus(error.message, true); }
};
const progress = $("progressModal");
let progressDrag = null;
$("detachProgress").onclick = () => {
  const floating = progress.classList.toggle("floating");
  progress.removeAttribute("style");
  $("activityButton").hidden = !floating;
  $("detachProgress").setAttribute("aria-pressed", String(floating));
};
progress.addEventListener("pointerdown", event => {
  if (!progress.classList.contains("floating") || event.target.closest("button")) return;
  const rect = progress.getBoundingClientRect();
  progressDrag = [event.clientX - rect.x, event.clientY - rect.y];
  progress.setPointerCapture(event.pointerId);
});
progress.addEventListener("pointermove", event => {
  if (!progressDrag) return;
  const x = Math.max(0, Math.min(innerWidth - progress.offsetWidth, event.clientX - progressDrag[0]));
  const y = Math.max(0, Math.min(innerHeight - progress.offsetHeight, event.clientY - progressDrag[1]));
  Object.assign(progress.style, {transform: "none", left: `${x}px`, top: `${y}px`, bottom: "auto"});
});
progress.addEventListener("lostpointercapture", () => { progressDrag = null; });
