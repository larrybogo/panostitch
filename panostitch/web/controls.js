// A control point is always stored in ascending frame order, regardless of
// which photograph is displayed on the left. Coordinates are original pixels.
const sides = ["Left", "Right"];
const editorEl = (side, part) => $("editor" + side + part);
const sessionChannel = "BroadcastChannel" in window ? new BroadcastChannel("panostitch-session") : null;
const undoPoints = [];
let controlWindow;

function broadcastSession(message, session = lastState.session_id) {
  const data = {...message, session};
  if (sessionChannel) sessionChannel.postMessage(data);
  else {
    const recipient = editorPage ? window.opener : controlWindow;
    if (recipient && !recipient.closed) recipient.postMessage(data, location.origin);
  }
}
function detachEditor() {
  editorDetached = true;
  clearTimeout(checkpointTimer);
  $("editorStatus").textContent = "The capture changed. Close this window and reopen Control points from the workspace.";
  $("undoPoint").disabled = true;
  document.querySelector(".pair-picker").inert = true;
  applyStepGating();
}
function receiveSession(message) {
  if (!message || !message.session || message.session !== lastState.session_id) return;
  if (editorPage && message.type === "invalidated") return detachEditor();
  if (editorDetached || alignmentChanged) return;
  if (message.type === "manual-points" && !editorPage) {
    // Replacing the edited pair allows a moved point or undo to supersede
    // the previous value instead of creating an extra correspondence.
    if (message.values.length) manualPoints[message.key] = message.values;
    else delete manualPoints[message.key];
    needsOptimization = editorDirty = message.pending;
    lastState.recovery_pending = message.pending;
    setProjectDirty();
    updateControlPointBadge();
    if (needsOptimization) {
      markStep(4, false);
      markStep(8, false);
      setStatus("Control points updated. Stitch to refine the alignment and apply them.");
    } else {
      const current = currentPanorama(lastState);
      markStep(4, Boolean(current));
      markStep(8, Boolean(current && lastState.saved_path && !lastState.unsaved));
      setStatus("Point edits undone.");
    }
    applyStepGating();
  } else if (message.type === "started") {
    if (!busy()) poll();
  } else if (message.type === "completed") {
    if (message.refined) {
      editorDirty = needsOptimization = false;
      undoPoints.length = 0;
    }
    if (!submitting && !previewInFlight) poll();
  }
}
if (sessionChannel) sessionChannel.onmessage = event => receiveSession(event.data);
else window.addEventListener("message", event => {
  if (event.origin === location.origin) receiveSession(event.data);
});

function updateControlPointBadge() {
  const counts = Object.entries(manualPoints).filter(([, values]) => values.length);
  const total = counts.reduce((sum, [, values]) => sum + values.length, 0);
  const detail = counts.map(([key, values]) => {
    const pair = key.split("-").map(n => Number(n) + 1).join("–");
    return `${pair}: ${values.length}`;
  }).join(", ");
  markStep(6, total > 0, `${total} manual point pair${total === 1 ? "" : "s"} · ${detail}`);
}
function updateMaskBadge(masked) {
  const ids = [...new Set(masked || [])].map(i => Number(i) + 1);
  markStep(7, ids.length > 0, "Masked frames: " + ids.join(", "));
}
function openControlEditor() {
  const pair = reports[selectedIndex] || reports[0];
  if (!pair || busy()) return;
  if (controlWindow && !controlWindow.closed && controlWindow.captureSession === lastState.session_id) {
    controlWindow.focus();
    return;
  }
  const params = new URLSearchParams({"control-editor": 1, left: pair.i, right: pair.j, session: lastState.session_id});
  controlWindow = window.open(`${location.pathname}?${params}`, "_blank");
  if (controlWindow) controlWindow.captureSession = lastState.session_id;
  else setStatus("Allow pop-ups for this local page to open the control-point editor.", true);
}
$("controlEditorButton").onclick = $("controlMode").onclick = openControlEditor;
$("editorBack").onclick = async () => {
  if (!editorDetached && !(await persistRecoveryCheckpoint())) return;
  if (window.opener && !window.opener.closed) window.opener.focus();
  window.close();
  setTimeout(() => location.replace(location.pathname), 200);
};
function editorPairKey() {
  return `${Math.min(editorLeftIndex, editorRightIndex)}-${Math.max(editorLeftIndex, editorRightIndex)}`;
}
function pairForEditor() {
  return reports.findIndex(r => `${r.i}-${r.j}` === editorPairKey());
}
function firstSide(side) {
  return (side === "Left") === (editorLeftIndex < editorRightIndex);
}
function renderPairSelectors() {
  for (const side of sides) {
    const here = side === "Left" ? editorLeftIndex : editorRightIndex;
    const other = side === "Left" ? editorRightIndex : editorLeftIndex;
    const strip = editorEl(side, "Choices");
    if (strip.dataset.session !== lastState.session_id) {
      strip.dataset.session = lastState.session_id;
      strip.replaceChildren(...sourceEntries.map((source, i) => {
        const button = document.createElement("button");
        button.className = "image-choice";
        button.title = source.name;
        const img = document.createElement("img");
        img.alt = source.name;
        setImage(img, source.thumbnail);
        const number = document.createElement("span");
        number.textContent = i + 1;
        button.append(img, number);
        button.onclick = () => {
          if (side === "Left") editorLeftIndex = i;
          else editorRightIndex = i;
          pendingPoint = null;
          showEditor();
        };
        return button;
      }));
    }
    Array.from(strip.children).forEach((button, i) => {
      button.classList.toggle("active", here === i);
      button.setAttribute("aria-pressed", String(here === i));
      button.disabled = i === other;
    });
  }
}

function applyEditorZoom() {
  for (const side of sides) {
    const image = editorEl(side, "Img");
    if (!image.naturalWidth) continue;
    const size = {width: `${image.naturalWidth * editorZoom}px`, height: `${image.naturalHeight * editorZoom}px`};
    Object.assign(image.style, size);
    Object.assign(editorEl(side, "Stage").style, size);
  }
  $("zoomLabel").textContent = `${Math.round(editorZoom * 100)}%`;
  renderEditorPoints();
}
function fitEditor() {
  let scale = 1;
  for (const side of sides) {
    const image = editorEl(side, "Img");
    const viewport = editorEl(side, "Viewport");
    if (!image.naturalWidth || !viewport.clientWidth) return;
    scale = Math.min(scale, viewport.clientWidth / image.naturalWidth, viewport.clientHeight / image.naturalHeight);
  }
  editorZoom = scale;
  editorFit = true;
  applyEditorZoom();
}
function setEditorZoom(value) {
  editorFit = false;
  const ratio = Math.max(0.02, Math.min(4, value)) / editorZoom;
  const centers = sides.map(side => {
    const v = editorEl(side, "Viewport");
    return [(v.scrollLeft + v.clientWidth / 2) / Math.max(v.clientWidth, v.scrollWidth),
            (v.scrollTop + v.clientHeight / 2) / Math.max(v.clientHeight, v.scrollHeight)];
  });
  editorZoom *= ratio;
  applyEditorZoom();
  sides.forEach((side, i) => {
    const v = editorEl(side, "Viewport");
    v.scrollLeft = v.scrollWidth * centers[i][0] - v.clientWidth / 2;
    v.scrollTop = v.scrollHeight * centers[i][1] - v.clientHeight / 2;
  });
}
$("zoomIn").onclick = () => setEditorZoom(editorZoom * 1.25);
$("zoomOut").onclick = () => setEditorZoom(editorZoom * 0.8);
$("zoomFit").onclick = fitEditor;
$("showAutoPoints").onchange = renderEditorPoints;

function showEditor() {
  if (!editorPage || editorDetached) return;
  $("controlEditor").hidden = false;
  if (!reports.length || !sourceEntries.length) return detachEditor();
  if (!sourceEntries[editorLeftIndex] || !sourceEntries[editorRightIndex] || editorLeftIndex === editorRightIndex) {
    const pair = reports.find(r => r.verified) || reports[0];
    editorLeftIndex = pair.i;
    editorRightIndex = pair.j;
  }
  const nextPair = `${editorLeftIndex}-${editorRightIndex}`;
  if (lastEditorPair !== nextPair) {
    lastEditorPair = nextPair;
    pendingPoint = null;
    editorZoom = EDITOR_DEFAULT_ZOOM;
    editorFit = false;
  }
  renderPairSelectors();
  for (const side of sides) {
    const source = sourceEntries[side === "Left" ? editorLeftIndex : editorRightIndex];
    editorEl(side, "Label").textContent = `${source.index} · ${source.name}`;
    setImage(editorEl(side, "Img"), source.editor || source.thumbnail);
  }
  const count = manualPoints[editorPairKey()]?.length || 0;
  const valid = pairForEditor() !== -1;
  $("editorStatus").textContent = valid ? `${count} manual pair${count === 1 ? "" : "s"} on these frames.` :
    "This combination is outside the matching layout. Choose two overlapping frames.";
  if (editorFit) fitEditor();
  renderEditorPoints();
}
function editorPointFromClient(image, clientX, clientY) {
  const rect = image.getBoundingClientRect();
  if (!rect.width || !rect.height || !image.complete || !image.naturalWidth) return null;
  return [
    Math.min(image.naturalWidth - 1, Math.max(0, (clientX - rect.left) * image.naturalWidth / rect.width)),
    Math.min(image.naturalHeight - 1, Math.max(0, (clientY - rect.top) * image.naturalHeight / rect.height)),
  ];
}
function visibleEditorPoints(auto, manual) {
  // Label the same subset on both sides. Keep manual points in view at all
  // zoom levels; zooming in makes space for more automatic matches.
  const fixed = manual.map(([x, y, u, v], i) => ({left: [x, y], right: [u, v], manual: i + 1}));
  const visible = [];
  if ($("showAutoPoints").checked) {
    const limits = sides.map(side => editorEl(side, "Stage").clientWidth - 42);
    if (!firstSide("Left")) limits.reverse();
    const overlaps = (a, b, limit) => {
      const x1 = a[0] * editorZoom, x2 = b[0] * editorZoom;
      // Both tags can face into the gap when the second one flips at an edge.
      const inward = (x1 > limit) !== (x2 > limit);
      return Math.abs(x1 - x2) < (inward ? 64 : 38) && Math.abs(a[1] - b[1]) * editorZoom < 22;
    };
    const near = (p, q) => overlaps(p.left, q.left, limits[0]) || overlaps(p.right, q.right, limits[1]);
    auto.forEach((p, i) => {
      if (fixed.some(q => near(p, q)) || visible.some(q => near(p, q))) return;
      visible.push({...p, number: i + 1});
    });
  }
  return visible.concat(fixed);
}
function renderEditorPoints() {
  const auto = reports[pairForEditor()]?.control_points || [];
  const manual = manualPoints[editorPairKey()] || [];
  editorControlPoints = visibleEditorPoints(auto, manual);
  $("autoPointCount").textContent = $("showAutoPoints").checked ? `(${editorControlPoints.length - manual.length})` : "";
  for (const side of sides) {
    const overlay = editorEl(side, "Overlay");
    overlay.querySelectorAll(".editor-point").forEach(el => el.remove());
    const marker = (point, label, kind, i) => {
      const el = document.createElement("span");
      el.className = `editor-point ${kind}`;
      el.dataset.point = i;
      if (kind === "manual") el.dataset.manual = editorControlPoints[i].manual;
      const tag = document.createElement("span");
      tag.className = "editor-point-label";
      tag.textContent = label;
      el.append(tag);
      if (i >= 0) {
        for (const event of ["pointerenter", "pointerleave"]) {
          el.addEventListener(event, () => {
            document.querySelectorAll(`.editor-point[data-point="${i}"]`).forEach(node =>
              node.classList.toggle("highlight", event === "pointerenter"));
          });
        }
      }
      positionMarker(el, point, side);
      overlay.append(el);
    };
    editorControlPoints.forEach((p, i) => marker(firstSide(side) ? p.left : p.right,
      p.manual ? `M${p.manual}` : p.number, p.manual ? "manual" : "auto", i));
    if (pendingPoint && side === "Left") marker(pendingPoint, "M?", "pending", -1);
  }
  $("undoPoint").disabled = editorDetached || (!pendingPoint && !undoPoints.length);
}
function positionMarker(el, point, side) {
  const x = point[0] * editorZoom;
  el.style.left = `${x}px`;
  el.style.top = `${point[1] * editorZoom}px`;
  el.classList.toggle("label-left", x > editorEl(side, "Stage").clientWidth - 42);
}
function recordEdit() {
  const key = editorPairKey();
  undoPoints.push({key, values: structuredClone(manualPoints[key] || []), pending: needsOptimization,
    left: editorLeftIndex, right: editorRightIndex});
  if (undoPoints.length > 50) undoPoints.shift();
}
function pointsChanged(message, pending = true) {
  const key = editorPairKey();
  needsOptimization = editorDirty = pending;
  lastState.recovery_pending = pending;
  updateControlPointBadge();
  renderEditorPoints();
  applyStepGating();
  $("editorStatus").textContent = message;
  broadcastSession({type: "manual-points", key, values: manualPoints[key] || [], pending});
  scheduleRecoveryCheckpoint();
}
function setPendingEditorPoint(point) {
  pendingPoint = point;
  renderEditorPoints();
  $("editorStatus").textContent = "Click the same feature in the right photograph. Esc clears the pending mark.";
}
function commitPendingEditorPoint(point) {
  if (!pendingPoint || !point || pairForEditor() < 0) return;
  recordEdit();
  const values = firstSide("Left") ? [...pendingPoint, ...point] : [...point, ...pendingPoint];
  const entries = manualPoints[editorPairKey()] ||= [];
  entries.push(values);
  pendingPoint = null;
  pointsChanged(`Added M${entries.length}. Refine the alignment when all correspondences are ready.`);
}
$("undoPoint").onclick = () => {
  if (busy() || editorDetached) return;
  if (pendingPoint) { pendingPoint = null; showEditor(); return; }
  const undo = undoPoints.pop();
  if (!undo) return;
  editorLeftIndex = undo.left;
  editorRightIndex = undo.right;
  if (undo.values.length) manualPoints[undo.key] = undo.values;
  else delete manualPoints[undo.key];
  showEditor();
  pointsChanged("Undid the last point edit.", undo.pending);
};

function showMagnifier(side, point) {
  const image = editorEl(side, "Img");
  const box = editorEl(side, "Magnifier");
  const canvas = box.querySelector("canvas");
  const ctx = canvas.getContext("2d");
  const extent = canvas.width / (editorZoom * 2.4);
  const mid = canvas.width / 2;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(image, point[0] - extent / 2, point[1] - extent / 2, extent, extent, 0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = "#fffe";
  ctx.beginPath();
  ctx.moveTo(mid, 0); ctx.lineTo(mid, canvas.height);
  ctx.moveTo(0, mid); ctx.lineTo(canvas.width, mid);
  ctx.stroke();
  const x = point[0] * editorZoom, y = point[1] * editorZoom;
  const viewport = editorEl(side, "Viewport").getBoundingClientRect();
  const rect = image.getBoundingClientRect();
  const left = rect.x + x + 120 < viewport.right ? x + 18 : x - 116;
  const top = rect.y + y + 120 < viewport.bottom ? y + 18 : y - 116;
  Object.assign(box.style, {display: "block", left: `${Math.max(0, left)}px`, top: `${Math.max(0, top)}px`});
  Object.assign(editorEl(side, "Sight").style, {display: "block", left: `${x}px`, top: `${y}px`});
}
function installEditor(side) {
  const stage = editorEl(side, "Stage");
  const image = editorEl(side, "Img");
  const pointAt = e => editorPointFromClient(image, e.clientX, e.clientY);
  image.onload = () => editorFit ? fitEditor() : applyEditorZoom();
  image.onerror = () => { $("editorStatus").textContent = "The source could not be read. Reopen the editor."; };
  editorEl(side, "Viewport").addEventListener("wheel", event => {
    if (!event.ctrlKey) return;
    event.preventDefault();
    setEditorZoom(editorZoom * (event.deltaY < 0 ? 1.15 : 1 / 1.15));
  }, {passive: false});
  stage.onpointerdown = e => {
    if (e.button !== 0 || busy() || editorDetached || pairForEditor() < 0 || !pointAt(e)) return;
    const marker = e.target.closest(".editor-point");
    draggingManual = {marker, x: e.clientX, y: e.clientY, id: e.pointerId, moved: false};
    stage.setPointerCapture(e.pointerId);
  };
  stage.onpointermove = e => {
    const point = pointAt(e);
    if (!point) return;
    showMagnifier(side, point);
    const drag = draggingManual;
    if (!drag?.marker || e.pointerId !== drag.id) return;
    if (Math.hypot(e.clientX - drag.x, e.clientY - drag.y) >= 5) drag.moved = true;
    if (drag.moved) positionMarker(drag.marker, point, side);
  };
  stage.onpointerup = e => {
    const drag = draggingManual;
    if (!drag || drag.id !== e.pointerId) return;
    draggingManual = null;
    const point = pointAt(e);
    if (!point || busy() || editorDetached) return;
    if (drag.moved && !drag.marker.classList.contains("pending")) {
      const previous = editorControlPoints[Number(drag.marker.dataset.point)];
      recordEdit();
      const value = firstSide(side) ? [...point, ...previous.right] : [...previous.left, ...point];
      const entries = manualPoints[editorPairKey()] ||= [];
      const index = previous.manual ? previous.manual - 1 : entries.length;
      entries[index] = value;
      pointsChanged(`Adjusted M${index + 1}. Refine to update the alignment.`);
    } else if (side === "Left") setPendingEditorPoint(point);
    else if (pendingPoint) commitPendingEditorPoint(point);
    else $("editorStatus").textContent = "Mark a feature on the left first.";
  };
  stage.onlostpointercapture = () => {
    if (draggingManual) { draggingManual = null; renderEditorPoints(); }
  };
  stage.onpointerleave = () => {
    editorEl(side, "Magnifier").style.display = "none";
    editorEl(side, "Sight").style.display = "none";
  };
}
if (editorPage) {
  document.body.classList.add("editor-page");
  sides.forEach(installEditor);
  window.addEventListener("resize", () => { if (editorFit) fitEditor(); });
  window.addEventListener("keydown", event => {
    if (!(event.ctrlKey || event.metaKey) || event.defaultPrevented) return;
    if (event.target instanceof Element && event.target.matches("input, textarea, select, [contenteditable='true']")) return;
    if (event.key === "+" || event.key === "=" || event.code === "NumpadAdd") {
      event.preventDefault();
      setEditorZoom(editorZoom * 1.25);
    } else if (event.key === "-" || event.key === "_" || event.code === "NumpadSubtract") {
      event.preventDefault();
      setEditorZoom(editorZoom * 0.8);
    } else if (event.key === "0") {
      event.preventDefault();
      fitEditor();
    }
  });
  window.addEventListener("pagehide", () => {
    if (changesToSave && !editorDetached) {
      api("checkpoint", {manual_points: manualPoints, recovery_pending: needsOptimization}, {keepalive: true}).catch(() => {});
    }
  });
}
