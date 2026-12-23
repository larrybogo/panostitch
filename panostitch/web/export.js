// The viewer and export always use the current photo, never the diagnostic map.
$("openViewer").onclick = async () => {
  if ($("openViewer").disabled) return;
  const viewer = $("viewerSelect").value;
  if (!viewer) {
    showView("panorama");
    setPanoMapVisible(false);
    sphere.homePending = true;
    sphereSetVisible(true);
    $("sphereCanvas").focus();
    markStep(5);
    setStatus("360° view · Drag to look around or scroll to zoom.");
    return;
  }
  $("openViewer").disabled = true;
  showProgress("Opening viewer", "Starting the external viewer…", 10);
  try {
    const data = await api("open-viewer", {viewer});
    if (data.ok) markStep(5);
    setStatus(data.message || "Viewer opened.");
  } catch (error) {
    setStatus("Viewer unavailable: " + error.message, true);
  } finally {
    hideProgress();
    applyStepGating();
  }
};
async function saveFinished() {
  if ($("save").disabled) return;
  $("save").disabled = $("panoSave").disabled = $("exportMenu").disabled = true;
  setStatus("Choose where to export the panorama.");
  const path = await choosePath("choose-save-path", $("savePath").value, "save");
  if (!path || !currentPanorama(lastState) || busy()) {
    applyStepGating();
    return;
  }
  markStep(8, false);
  if (await startJob("save", {path})) $("savePath").value = path;
}
$("save").onclick = $("panoSave").onclick = $("exportMenu").onclick = saveFinished;
