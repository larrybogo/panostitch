let activeSource = "";
let draggedSourceName = "";
let removedHistory = [];
let sourceEdits = null;

function selectedSources() {
  return sourceEntries.filter(source => !removedSources.has(source.name));
}
function selectedSourceNames() {
  return selectedSources().map(source => source.name);
}
function artifact(name, generation = 0) {
  return `/artifact/${encodeURIComponent(name)}?session=${encodeURIComponent(lastState.session_id || "")}&v=${generation}`;
}
function setImage(el, name, generation) {
  if (!name) {
    el.removeAttribute("src");
    return;
  }
  const url = artifact(name, generation);
  if (el.getAttribute("src") !== url) el.src = url;
}
function loadSources(data) {
  const project = data.project || {};
  const order = new Map((project.image_order || []).map((name, i) => [name, i]));
  sourceEntries = [...(data.source_images || [])].sort((a, b) =>
    (order.get(a.name) ?? Infinity) - (order.get(b.name) ?? Infinity));
  removedSources.clear();
  (project.excluded_images || []).forEach(name => removedSources.add(name));
  removedHistory = [];
  sourceEdits = null;
  activeSource = selectedSourceNames()[0] || "";
  $("singleSource").hidden = true;
  $("singleImage").removeAttribute("src");
  $("emptyState").hidden = !!sourceEntries.length;
  drawSources();
}

// Store the original frame names before renumbering. Moving a right-hand
// frame to the left also swaps its point coordinates. An undo restores the
// original exposure and manual points, even across several removals.
function reorderSources(mutate) {
  if (busy()) return;
  if (!sourceEdits) sourceEdits = {
    names: selectedSourceNames(), points: manualPoints, ev: imageExposureEv,
  };
  mutate();
  const names = selectedSourceNames();
  const positions = new Map(names.map((name, i) => [name, i]));
  const toIndex = previous => positions.get(sourceEdits.names[previous]);
  manualPoints = {};
  imageExposureEv = {};
  for (const [key, values] of Object.entries(sourceEdits.points)) {
    const [i, j] = key.split("-").map(toIndex);
    if (i === undefined || j === undefined) continue;
    if (i < j) manualPoints[`${i}-${j}`] = values;
    else manualPoints[`${j}-${i}`] = values.map(([x, y, u, v]) => [u, v, x, y]);
  }
  for (const [key, ev] of Object.entries(sourceEdits.ev)) {
    const i = toIndex(key);
    if (i !== undefined) imageExposureEv[i] = ev;
  }
  if (!names.includes(activeSource)) activeSource = names[0] || "";
  if (lastState.can_preview || reports.length) invalidateAlignment();
  updateControlPointBadge();
  updateCameraInfo();
  renderImageExposure();
  drawSources();
  setProjectDirty();
  scheduleRecoveryCheckpoint();
  applyStepGating();
}
function moveSource(name, target) {
  const names = selectedSourceNames();
  if (!names.includes(name) || !names.includes(target) || name === target) return;
  reorderSources(() => {
    const from = sourceEntries.findIndex(source => source.name === name);
    const to = sourceEntries.findIndex(source => source.name === target);
    sourceEntries.splice(to, 0, sourceEntries.splice(from, 1)[0]);
    activeSource = name;
  });
}
function removeSource(name) {
  if (selectedSources().length <= 1 || removedSources.has(name)) return;
  reorderSources(() => {
    removedSources.add(name);
    removedHistory.push(name);
  });
  setStatus(`${name} excluded from the stitch. You can restore it before alignment.`);
}
$("undoRemove").onclick = () => {
  if (!removedHistory.length) return;
  reorderSources(() => {
    activeSource = removedHistory.pop();
    removedSources.delete(activeSource);
  });
};

function roleFor(index, count) {
  const layout = resolvedCaptureLayout();
  if (layout === "ring6_zenith_patch" && count !== 8) return "";
  if (!layout.startsWith("ring6_") || ![6, 8, 9, 10].includes(count)) return "";
  if (index < 6) return "Ring";
  if (index === 6) return "Zenith";
  if (index === 9 || layout === "ring6_zenith_patch") return "Patch";
  return "Nadir";
}
function sourceCard(source, i, count, compact) {
  const card = document.createElement("div");
  card.className = "source-card";
  card.dataset.index = i;
  card.dataset.sourceIndex = source.index - 1;
  card.classList.toggle("has-mask", (lastState.masked_images || []).includes(source.index - 1));
  const button = document.createElement("button");
  button.className = "source-select";
  button.title = `${i + 1} · ${source.name} · ${source.width} × ${source.height}`;
  button.setAttribute("aria-label", `Frame ${i + 1}, ${source.name}`);
  const image = document.createElement("img");
  image.alt = "";
  image.draggable = false;
  image.decoding = "async";
  setImage(image, source.thumbnail);
  const number = document.createElement("span");
  number.className = "source-number";
  number.textContent = i + 1;
  button.append(image, number);
  card.append(button);
  if (compact) {
    button.onclick = () => {
      if (document.body.dataset.view === "alignment") {
        const pair = reports.findIndex((report, index) =>
          index !== selectedIndex && report.verified && (report.i === i || report.j === i));
        if (pair !== -1) { selectPair(pair); return; }
      }
      inspectSource(source.name);
    };
    return card;
  }
  const caption = document.createElement("span");
  caption.className = "source-caption";
  const name = document.createElement("span");
  name.textContent = source.name;
  const role = document.createElement("small");
  role.textContent = roleFor(i, count);
  caption.append(name, role);
  button.append(caption);
  button.onclick = () => selectSource(source.name);
  button.ondblclick = () => inspectSource(source.name);
  button.onkeydown = event => {
    if (event.key === "Delete") removeSource(source.name);
    if (event.key === "Enter") { event.preventDefault(); inspectSource(source.name); }
  };
  const remove = document.createElement("button");
  remove.className = "source-remove";
  remove.title = `Exclude ${source.name} from this stitch`;
  remove.setAttribute("aria-label", remove.title);
  remove.append(icon("close"));
  remove.disabled = count < 2;
  remove.onclick = () => removeSource(source.name);
  card.append(remove);
  card.draggable = true;
  card.ondragstart = event => {
    draggedSourceName = source.name;
    event.dataTransfer.effectAllowed = "move";
    event.dataTransfer.setData("text/plain", source.name);
    card.classList.add("dragging");
  };
  card.ondragend = () => {
    draggedSourceName = "";
    card.classList.remove("dragging");
  };
  card.ondragover = event => {
    if (!draggedSourceName) return;
    event.preventDefault();
    card.classList.add("drop-before");
  };
  card.ondragleave = () => card.classList.remove("drop-before");
  card.ondrop = event => {
    if (!draggedSourceName) return;
    event.preventDefault();
    event.stopPropagation();
    card.classList.remove("drop-before");
    moveSource(draggedSourceName, source.name);
    draggedSourceName = "";
  };
  return card;
}
function sizeGrid() {
  const grid = $("sourceImages");
  if (!grid.clientWidth || !grid.childElementCount) return;
  const count = grid.childElementCount;
  const max = Math.min(count, Math.max(1, Math.floor(grid.clientWidth / 147)));
  let columns = max;
  let largest = 0;
  for (let n = 1; n <= max; n++) {
    const width = (grid.clientWidth - 20) / n - 14;
    const height = grid.clientHeight / Math.ceil(count / n) - 47;
    const score = Math.min(width, height);
    if (score > largest) { largest = score; columns = n; }
  }
  grid.style.setProperty("--cols", columns);
}
new ResizeObserver(sizeGrid).observe($("sourceImages"));
function drawSources() {
  const sources = selectedSources();
  const count = sources.length;
  $("images").hidden = !count;
  $("images").textContent = count;
  $("contactSheet").hidden = !count || !$("singleSource").hidden;
  $("sourceTools").hidden = !count;
  $("undoRemove").hidden = !removedHistory.length;
  $("sourceHeading").textContent = `Capture order · ${count} frame${count === 1 ? "" : "s"}`;
  $("sourceStatus").textContent = removedSources.size ? `${removedSources.size} excluded` : "Drag frames to reorder";
  $("sourceImages").replaceChildren(...sources.map((s, i) => sourceCard(s, i, count, false)));
  $("filmstrip").replaceChildren(...sources.map((s, i) => sourceCard(s, i, count, true)));
  selectSource(activeSource);
  sizeGrid();
}
function selectSource(name) {
  activeSource = name;
  const sources = selectedSources();
  const index = sources.findIndex(item => item.name === name);
  const source = sources[index];
  const pair = reports[selectedIndex];
  for (const card of document.querySelectorAll(".source-card")) {
    const i = Number(card.dataset.index);
    const paired = card.parentElement === $("filmstrip") && document.body.dataset.view === "alignment" && pair;
    const selected = paired ? (i === pair.i || i === pair.j) : i === index;
    card.classList.toggle("selected", selected);
    card.querySelector(".source-select").setAttribute("aria-pressed", String(selected));
  }
  $("sourceInfo").textContent = source ? `${name} · ${source.width} × ${source.height} px` : "";
  $("sourceInfo").title = $("sourceInfo").textContent;
  $("moveLeft").disabled = index <= 0;
  $("moveRight").disabled = index >= sources.length - 1;
}
function inspectSource(name) {
  if (!name || !$("patchPanel").hidden) return;
  const source = selectedSources().find(item => item.name === name);
  if (!source) return;
  $("contactSheet").hidden = true;
  $("singleSource").hidden = false;
  $("singleTitle").textContent = `${name} · ${source.width} × ${source.height}`;
  setImage($("singleImage"), source.editor || source.thumbnail);
  fitImage($("singleImage"));
  selectSource(name);
  showView("sources");
}
function stepSource(step, reorder = false) {
  const names = selectedSourceNames();
  const index = names.indexOf(activeSource);
  if (reorder) moveSource(activeSource, names[index + step]);
  else if (names.length) inspectSource(names[(index + step + names.length) % names.length]);
}
$("moveLeft").onclick = () => stepSource(-1, true);
$("moveRight").onclick = () => stepSource(1, true);
$("inspectSource").onclick = () => inspectSource(activeSource);
$("nextSource").onclick = () => stepSource(1);
$("previousSource").onclick = () => stepSource(-1);
$("backToGrid").onclick = () => {
  $("contactSheet").hidden = false;
  $("singleSource").hidden = true;
  showView("sources");
};
$("focusView").onclick = () => $("singleSource").hidden ? inspectSource(activeSource) : $("backToGrid").click();

function droppedFolderPath(transfer) {
  const uri = transfer.getData("text/uri-list").split(/\r?\n/).find(value => /^file:\/\//i.test(value));
  if (uri) {
    const url = new URL(uri);
    return (url.host ? "//" + url.host : "") + decodeURIComponent(url.pathname).replace(/^\/([A-Za-z]:\/)/, "$1");
  }
  const path = transfer.files[0]?.path || transfer.getData("text/plain").trim();
  return /^(?:\/|[a-z]:[\\/]|\\\\)/i.test(path) ? path : "";
}
document.addEventListener("dragover", event => {
  if (draggedSourceName) return;
  event.preventDefault();
  if (!$("loadFolder").disabled) $("canvas").classList.add("dragover");
});
document.addEventListener("dragleave", event => {
  if (!event.relatedTarget) $("canvas").classList.remove("dragover");
});
document.addEventListener("drop", event => {
  event.preventDefault();
  $("canvas").classList.remove("dragover");
  if (draggedSourceName || $("loadFolder").disabled || editorPage || !$("maskEditor").hidden) return;
  const path = droppedFolderPath(event.dataTransfer);
  if (path) loadFolder(path);
  else {
    setStatus("This browser hides dropped folder paths. Select the folder in the chooser.");
    $("chooseFolder").click();
  }
});
