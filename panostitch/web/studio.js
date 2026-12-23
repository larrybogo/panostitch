// Panels and navigation are independent of processing and image coordinates.
const compactRail = matchMedia("(max-width: 1050px)");
const floatingInspector = matchMedia("(max-width: 850px)");
function setInspector(open) {
  document.body.classList.toggle("inspector-hidden", !open);
  $("toggleInspector").setAttribute("aria-expanded", String(open));
  $("fullscreenInspector").setAttribute("aria-expanded", String(open));
}
function setRail(compact) {
  document.body.classList.toggle("rail-compact", compact);
  $("railToggle").setAttribute("aria-expanded", String(!compact));
}
function resetLayout() {
  setRail(compactRail.matches);
  setInspector(!floatingInspector.matches);
  progress.classList.remove("floating");
  progress.removeAttribute("style");
  $("detachProgress").setAttribute("aria-pressed", "false");
  $("activityButton").hidden = progress.classList.contains("visible");
}
compactRail.addEventListener("change", () => setRail(compactRail.matches));
floatingInspector.addEventListener("change", () => setInspector(!floatingInspector.matches));
$("railToggle").onclick = $("toggleWorkflow").onclick = () => setRail(!document.body.classList.contains("rail-compact"));
$("fullscreenInspector").onclick = $("toggleInspector").onclick = $("toggleInspectorMenu").onclick =
  () => setInspector(document.body.classList.contains("inspector-hidden"));
$("inspectorClose").onclick = () => setInspector(false);
$("resetLayout").onclick = resetLayout;

function showView(view) {
  if (editorPage || (view !== "panorama" && !$("patchPanel").hidden)) return;
  if (view !== "panorama" && document.body.classList.contains("fullscreen")) setPanoramaFullscreen(false);
  const changed = document.body.dataset.view !== view;
  document.body.dataset.view = view;
  for (const tab of $("views").children) {
    if (tab.dataset.view === view) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  }
  const sources = view === "sources";
  const pairs = view === "alignment";
  const pano = view === "panorama";
  $("sourcesPanel").hidden = $("setupBody").hidden = !sources;
  $("alignmentResults").hidden = $("pairInspector").hidden = !pairs;
  $("panoPanel").hidden = $("panoramaInspector").hidden = !pano;
  $("resetSettings").hidden = pairs;
  const output = pano ? $("panoramaOutput") : $("cameraOutput");
  if ($("outputGroup").parentElement !== output) output.append($("outputGroup"));
  withIcon($("inspectorTitle"), pairs ? "pair" : "sliders", sources ? "Camera setup" : pairs ? "Alignment" : "Adjustments");
  $("filmstrip").hidden = !sourceEntries.length || (sources && $("singleSource").hidden);
  $("canvasTools").hidden = !sourceEntries.length;
  $("focusView").hidden = !sources;
  $("fitView").hidden = sources && $("singleSource").hidden;
  if (changed) $("inspectorContent").scrollTop = 0;
  selectSource(activeSource);
  if (pano && !$("sphereWrap").hidden) sphereDraw();
}
for (const tab of $("views").children) tab.onclick = () => showView(tab.dataset.view);
$("setupCamera").onclick = () => {
  showView("sources");
  setInspector(true);
  $("lensModel").closest("details").open = true;
  $("inspectorContent").scrollTop = 0;
  $("lensModel").focus({preventScroll: true});
  markStep(2);
  applyStepGating();
};
function setActivity(open) {
  $("activity").hidden = !open;
  $("activityButton").setAttribute("aria-expanded", String(open));
  if (open) $("closeActivity").focus();
}
$("activityButton").onclick = () => setActivity($("activity").hidden);
$("closeActivity").onclick = () => { setActivity(false); $("activityButton").focus(); };
$("showAbout").onclick = () => $("aboutDialog").showModal();
$("shortcutsMenu").onclick = $("shortcuts").onclick = () => dialog("Keyboard shortcuts",
  "Ctrl + O    Open project\nCtrl + S    Save project\nCtrl + E    Export panorama\n\n1 / 2 / 3    Sources, Alignment, Panorama\nI    Toggle inspector\nF    Fit image to view\n← / →    Previous or next frame or pair\n\nCtrl + Z    Undo a mask stroke or point edit\nCtrl + + / -    Zoom the control-point editor (Ctrl + 0 fits)\nEsc    Close menu, cancel a pending point or exit fullscreen");
$("lensHelp").onclick = () => dialog("Camera and capture guide",
  "Use Circular fisheye for the calibrated 131.36° lens. Choose Rectilinear for conventional perspective photos.\n\nAutomatic uses a level six-frame ring for 6, 8, 9 or 10 frames. Place the zenith seventh, then nadir frames and a floor patch when available. For eight frames ending in a patch, select Ring + zenith + floor patch.\n\nChoose Unconstrained for other sequences. Check the frame order, align, then inspect overlaps before stitching.");

function closeMenus(returnFocus = false) {
  for (const button of document.querySelectorAll(".menu > button[aria-expanded=true]")) {
    button.setAttribute("aria-expanded", "false");
    $(button.getAttribute("aria-controls")).hidden = true;
    if (returnFocus) button.focus();
  }
}
for (const button of document.querySelectorAll(".menu > button")) {
  const panel = $(button.getAttribute("aria-controls"));
  button.onclick = () => {
    const opening = panel.hidden;
    closeMenus();
    if (opening) {
      panel.hidden = false;
      button.setAttribute("aria-expanded", "true");
    }
  };
  button.parentElement.addEventListener("keydown", event => {
    if (!["ArrowDown", "ArrowUp"].includes(event.key)) return;
    event.preventDefault();
    if (panel.hidden) button.click();
    const choices = Array.from(panel.querySelectorAll("button:enabled"));
    const i = choices.indexOf(document.activeElement);
    const next = i < 0 ? (event.key === "ArrowDown" ? 0 : choices.length - 1) :
      (i + choices.length + (event.key === "ArrowDown" ? 1 : -1)) % choices.length;
    choices[next]?.focus();
  });
  panel.addEventListener("click", e => { if (e.target.closest("button")) closeMenus(); });
}
document.addEventListener("pointerdown", event => {
  if (!event.target.closest(".menu")) closeMenus();
  if (!event.target.closest("#activity, #activityButton")) setActivity(false);
  if (!event.target.closest("#updatePanel")) $("updatePanel").hidden = true;
  if (matchMedia("(max-width: 620px)").matches && !event.target.closest(".rail")) setRail(true);
  if (floatingInspector.matches && !event.target.closest("#toggleInspector, #fullscreenInspector, #inspector, dialog, .menu") &&
      $("patchPanel").hidden) setInspector(false);
});
document.addEventListener("focusin", event => { if (!event.target.closest(".menu")) closeMenus(); });

// CSS transforms only affect display. The source pixels and export never
// inherit the current zoom, pan, diagnostic overlay or spherical camera.
const zoomState = new WeakMap();
function applyZoom(image) {
  const z = zoomState.get(image);
  const rect = image.parentElement.getBoundingClientRect();
  const maxX = (z.scale - 1) * rect.width / 2;
  const maxY = (z.scale - 1) * rect.height / 2;
  z.x = Math.max(-maxX, Math.min(maxX, z.x));
  z.y = Math.max(-maxY, Math.min(maxY, z.y));
  image.style.transform = `translate(${z.x}px, ${z.y}px) scale(${z.scale})`;
  image.classList.toggle("zoomed", z.scale > 1);
  if (image.id === "viewerImg") $("pairZoom").textContent = z.scale > 1 ? `${z.scale.toFixed(1)}×` : "Fit";
}
function fitImage(image) {
  zoomState.set(image, {x: 0, y: 0, scale: 1});
  applyZoom(image);
}
function zoomImage(image, event, scale) {
  const z = zoomState.get(image);
  const rect = image.parentElement.getBoundingClientRect();
  const x = event.clientX - rect.x - rect.width / 2;
  const y = event.clientY - rect.y - rect.height / 2;
  const ratio = Math.min(12, Math.max(1, scale)) / z.scale;
  z.x = x + (z.x - x) * ratio;
  z.y = y + (z.y - y) * ratio;
  z.scale *= ratio;
  applyZoom(image);
}
for (const image of document.querySelectorAll(".zoomable > img")) {
  fitImage(image);
  image.addEventListener("wheel", e => {
    e.preventDefault();
    zoomImage(image, e, zoomState.get(image).scale * (e.deltaY > 0 ? 0.82 : 1 / 0.82));
  }, {passive: false});
  image.ondblclick = e => zoomState.get(image).scale === 1 ? zoomImage(image, e, 2) : fitImage(image);
  image.onpointerdown = e => {
    if (zoomState.get(image).scale <= 1) return;
    image.setPointerCapture(e.pointerId);
    image.classList.add("panning");
  };
  image.onpointermove = e => {
    if (!image.hasPointerCapture(e.pointerId)) return;
    const z = zoomState.get(image);
    z.x += e.movementX;
    z.y += e.movementY;
    applyZoom(image);
  };
  image.onlostpointercapture = () => image.classList.remove("panning");
}
$("fitView").onclick = () => {
  const view = document.body.dataset.view;
  if (view === "panorama" && !$("sphereWrap").hidden) $("sphereCanvas").dispatchEvent(new Event("dblclick"));
  else fitImage($({sources: "singleImage", alignment: "viewerImg", panorama: "panoImg"}[view]));
};
document.addEventListener("keydown", event => {
  if (event.defaultPrevented || document.querySelector("dialog[open]") || event.altKey) return;
  const key = event.key.toLowerCase();
  const command = event.ctrlKey || event.metaKey;
  if (key === "escape") {
    closeMenus(true);
    if (!$("activity").hidden) $("closeActivity").click();
    $("updatePanel").hidden = true;
    if (editorPage && pendingPoint) $("undoPoint").click();
    else if (!$("maskEditor").hidden) $("maskClose").click();
    else if (floatingInspector.matches && $("patchPanel").hidden) setInspector(false);
  }
  if (event.target.matches("input[type=text],textarea") ||
      (!command && event.target.matches("input:not([type=checkbox]),select"))) return;
  if (editorPage || !$("maskEditor").hidden) {
    if (key === "z" && command) { event.preventDefault(); $(editorPage ? "undoPoint" : "maskUndo").click(); }
    return;
  }
  const hotkeys = command ? {o: "openProject", s: "saveProject", e: "save"} :
    {"1": "sourcesTab", "2": "alignmentTab", "3": "panoramaTab", i: "toggleInspector", f: "fitView", "?": "shortcuts"};
  if (Object.hasOwn(hotkeys, key)) {
    event.preventDefault();
    if (!event.repeat) $(hotkeys[key]).click();
  }
  if (command || !["arrowleft", "arrowright"].includes(key)) return;
  const step = key === "arrowright" ? 1 : -1;
  if (document.body.dataset.view === "sources" && !$("singleSource").hidden) stepSource(step);
  if (document.body.dataset.view === "alignment") {
    const buttons = Array.from($("pairList").children);
    const i = buttons.findIndex(b => b.classList.contains("selected"));
    buttons[(i + step + buttons.length) % buttons.length]?.click();
  }
});
window.addEventListener("beforeunload", event => {
  if (maskState.dirty || patchState.entry || activeJob || (editorPage && !editorDetached && changesToSave)) {
    event.preventDefault();
    event.returnValue = "";
  }
});
new ResizeObserver(() => {
  if (!$("sphereWrap").hidden) sphereDraw();
}).observe($("sphereWrap"));
resetLayout();
showView("sources");
applyStepGating();
loadApplications("editors", "patchEditor");
loadApplications("viewers", "viewerSelect");
poll();
