// One outstanding operation per local server. During long jobs request only
// compact progress; retrieve the complete result once when the worker exits.
let activeJob = null;
let pollTimer;
let pollSequence = 0;
let receivedState = false;
const initialFolder = $("path").value;
const jobTitles = {load: "Loading images", run: "Aligning images", merge: "Refining alignment",
  preview: "Stitching", save: "Exporting panorama"};

function render(data, job = null) {
  const first = !receivedState;
  const different = first || data.session_id !== lastState.session_id;
  const failed = ["cancelled", "error"].includes(data.status);
  const before = lastState;
  const project = data.project || {};
  if (editorPage && ((editorParams.get("session") && editorParams.get("session") !== data.session_id) ||
      (!first && different) || data.alignment_changed)) {
    detachEditor();
    return;
  }
  receivedState = true;
  lastState = data;
  if (different) {
    alignmentChanged = Boolean(data.alignment_changed);
    pendingRender = false;
    changesToSave = false;
    clearTimeout(checkpointTimer);
    originalProject = project;
    $("path").value = project.image_folder || data.run_spec?.image_dir || "";
    $("savePath").value = data.saved_path || project.save_path || DEFAULT_SAVE;
    if (job?.action !== "run") projectPath = job?.projectPath || "";
    loadSources(data);
    setProjectSettings(project.settings || data.run_spec?.settings);
    setProjectDirty(Boolean(project.image_folder && !projectPath) || job?.action === "run");
    $("runSummary").hidden = true;
    $("alignTime").textContent = $("stitchTime").textContent = "—";
    $("showRejected").checked = Boolean(data.pairs?.length && !data.verified);
    for (let i = 1; i <= actions.length; i++) markStep(i, false);
    selectedIndex = -1;
    viewMode = "points";
    showPanoramaOverlay = false;
    sphereSetVisible(false);
    sphere.source = sphere.data = sphere.frame = null;
    sphere.homePending = true;
    sphere.fov = 75 * Math.PI / 180;
    fitImage($("panoImg"));
    editorDirty = false;
    manualPoints = data.manual_points || project.manual_points || {};
    if (!first && before.session_id) broadcastSession({type: "invalidated"}, before.session_id);
  }
  const refined = !failed && ["merged", "optimized"].includes(data.status);
  if (!failed && (job?.action === "preview" || refined)) {
    editorDirty = false;
    if (job?.action === "preview") pendingRender = livePreviewQueued;
    undoPoints.length = 0;
  }
  if (!editorDirty && !alignmentChanged && !changesToSave) manualPoints = data.manual_points || project.manual_points || manualPoints;
  needsOptimization = editorDirty || Boolean(data.recovery_pending);
  if (editorPage) {
    reports = data.pairs || [];
    showEditor();
    if (refined) $("editorStatus").textContent = "Alignment refined. Return to the workspace and stitch the updated panorama.";
  } else {
    if (!alignmentChanged) renderPairs(data);
    renderPanorama(data);
    renderWarnings(data);
    updateControlPointBadge();
    updateMaskBadge(data.masked_images || []);
    markStep(1, sourceEntries.length > 0);
    markStep(2, Boolean(stepDone[2] || data.run_spec || projectPath));
    markStep(3, hasAlignment(data));
    markStep(4, Boolean(currentPanorama(data)));
    markStep(8, Boolean(currentPanorama(data) && data.saved_path && !data.unsaved));
    if (data.elapsed_seconds != null) {
      $("runSummary").hidden = false;
      $("alignTime").textContent = `${data.elapsed_seconds.toFixed(1)} s`;
    }
    if (data.stitch_seconds != null) $("stitchTime").textContent = `${data.stitch_seconds.toFixed(1)} s`;
    if (different) {
      showView(data.panorama && !alignmentChanged ? "panorama" : reports.length && !alignmentChanged ? "alignment" : "sources");
    } else if (job?.action === "preview" && !job.live && !failed) {
      showView("panorama");
    }
  }
  applyStepGating(data);
  updateActivity(data);
  if (different && !editorPage && data.patch_draft && currentPanorama(data)) {
    resumePatch(data.patch_draft);
    applyStepGating(data);
  }
}

async function poll() {
  clearTimeout(pollTimer);
  const sequence = ++pollSequence;
  try {
    const data = await api(activeJob || lastState.status === "running" ? "state?progress=1" : "state");
    if (sequence !== pollSequence) return;
    if (data.status === "running") {
      lastState = {...lastState, status: "running"};
      applyStepGating();
      showProgress(activeJob?.live ? "Updating colour" : data.operation || "Working", data.message, data.progress, true);
      pollTimer = setTimeout(poll, 240);
      return;
    }
    const job = activeJob;
    activeJob = null;
    previewInFlight = livePreviewInFlight = false;
    if (job?.live && data.status !== "done") {
      clearTimeout(livePreviewTimer);
      livePreviewQueued = false;
      livePreviewMode = null;
      pendingRender = true;
    }
    hideProgress();
    const initial = !receivedState;
    render(data, job);
    if (job && data.session_id) {
      broadcastSession({type: "completed", refined: data.status === "merged" || (job.action === "preview" && data.status === "done")});
    }
    if (job?.thenStitch && data.status === "merged") {
      await buildPreview();
    } else if (livePreviewQueued) {
      scheduleLivePreview(0, livePreviewMode);
    } else if (initial && initialFolder && !editorPage && data.status === "idle" && !data.recovery_available) {
      await loadFolder(initialFolder);
    } else if (job?.live && data.status !== "done") scheduleRecoveryCheckpoint();
  } catch (error) {
    if (sequence !== pollSequence) return;
    setStatus(`Workspace unavailable: ${error.message}. Retrying…`, true);
    pollTimer = setTimeout(poll, 1500);
  }
}

async function startJob(action, payload, options = {}) {
  if (submitting || activeJob || lastState.status === "running" || editorDetached) return false;
  submitting = true;
  ++pollSequence;
  clearTimeout(pollTimer);
  applyStepGating();
  try {
    await persistRecoveryCheckpoint();
    showProgress(jobTitles[action], "Starting…");
    const result = await api(action, payload);
    if (!result.ok) throw new Error("The operation could not be started.");
    activeJob = {action, ...options};
    previewInFlight = action === "preview";
    livePreviewInFlight = Boolean(options.live);
    lastState = {...lastState, status: "running"};
    broadcastSession({type: "started"});
    poll();
    return true;
  } catch (error) {
    hideProgress();
    setStatus(error.message, true);
    return false;
  } finally {
    submitting = false;
    applyStepGating();
  }
}
$("run").onclick = () => {
  const project = projectSnapshot();
  return startJob("run", {path: project.image_folder, project});
};
async function mergeImages(thenStitch = false) {
  return startJob("merge", {manual_points: manualPoints}, {thenStitch});
}
async function buildPreview(live = false, liveMode = "render") {
  if (!live && needsOptimization) return mergeImages(true);
  const settings = currentSettings();
  const started = await startJob("preview", {settings, manual_points: manualPoints, live, live_mode: liveMode}, {live});
  if (!started && live) {
    pendingRender = true;
    scheduleRecoveryCheckpoint();
    applyStepGating();
  }
  return started;
}
function scheduleLivePreview(delay = 350, mode = "appearance") {
  if (!panoramaBase || editorPage) return;
  const priority = {appearance_fast: 1, appearance: 2, render: 3};
  if (!livePreviewMode || priority[mode] > priority[livePreviewMode]) livePreviewMode = mode;
  livePreviewQueued = true;
  clearTimeout(livePreviewTimer);
  applyStepGating();
  livePreviewTimer = setTimeout(() => {
    livePreviewTimer = null;
    if (previewInFlight || activeJob || submitting || lastState.status === "running") return;
    const requestedMode = livePreviewMode;
    livePreviewQueued = false;
    livePreviewMode = null;
    buildPreview(true, requestedMode);
  }, delay);
}
$("preview").onclick = () => buildPreview();
$("editorMerge").onclick = () => mergeImages();
$("resumeRecovery").onclick = $("dismissRecovery").onclick = async event => {
  const action = event.currentTarget.id === "resumeRecovery" ? "resume-recovery" : "dismiss-recovery";
  try {
    await api(action, {});
    await poll();
  } catch (error) { setStatus(error.message, true); }
};
