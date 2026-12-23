// ---- mask editor -------------------------------------------------------
const maskLayer = document.createElement("canvas");
const maskBase = document.createElement("canvas");
const maskTint = document.createElement("canvas");
const maskState = { index: -1, mode: "red", painting: false, last: null,
                    scale: 1, ready: false, dirty: false, revision: 0, saving: null, loadId: 0 };
const maskHistory = [];
let maskFrame = null;

function rememberMask() {
  // Only opacity is meaningful. Cap history even for tall portrait sources.
  const {width, height} = maskLayer;
  const alpha = new Uint8Array(width * height);
  const rgba = maskLayer.getContext("2d").getImageData(0, 0, width, height).data;
  for (let i = 0; i < alpha.length; i++) alpha[i] = rgba[i * 4 + 3];
  maskHistory.push(alpha);
  while (maskHistory.length > 1 && (maskHistory.length > 12 || alpha.length * maskHistory.length > 24e6)) {
    maskHistory.shift();
  }
  $("maskUndo").disabled = false;
}
$("maskUndo").onclick = () => {
  if (!maskState.ready || maskState.painting || !maskHistory.length) return;
  const alpha = maskHistory.pop();
  const context = maskLayer.getContext("2d");
  const saved = context.createImageData(maskLayer.width, maskLayer.height);
  saved.data.fill(255);
  for (let i = 0; i < alpha.length; i++) saved.data[i * 4 + 3] = alpha[i];
  context.putImageData(saved, 0, 0);
  $("maskUndo").disabled = !maskHistory.length;
  maskChanged();
  renderMask();
  updateMaskReadout();
  saveMask();
};

function maskChanged() {
  maskState.revision++;
  maskState.dirty = true;
}

function renderMask() {
  const canvas = $("maskCanvas");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(maskBase, 0, 0);
  if (!$("maskShow").checked) return;
  if (maskTint.width !== canvas.width) maskTint.width = canvas.width;
  if (maskTint.height !== canvas.height) maskTint.height = canvas.height;
  const tctx = maskTint.getContext("2d");
  tctx.clearRect(0, 0, maskTint.width, maskTint.height);
  tctx.drawImage(maskLayer, 0, 0);
  tctx.globalCompositeOperation = "source-in";
  tctx.fillStyle = "rgba(255,64,64,0.55)";
  tctx.fillRect(0, 0, maskTint.width, maskTint.height);
  tctx.globalCompositeOperation = "source-over";
  ctx.drawImage(maskTint, 0, 0);
}
async function selectMaskImage(index) {
  if (maskState.dirty && !(await saveMask(false))) return;
  maskHistory.length = 0;
  $("maskUndo").disabled = true;
  $("maskCursor").style.display = "none";
  const loadId = ++maskState.loadId;
  maskState.index = index;
  maskState.ready = false;
  maskState.dirty = false;
  const source = sourceEntries[index];
  if (!source) return;
  [...$("maskStrip").children].forEach((b, i) => b.classList.toggle("active", i === index));
  const image = new Image();
  image.onerror = () => {
    if (maskState.loadId === loadId) setStatus("Could not read this source frame. Select it again to retry.", true);
  };
  image.onload = async () => {
    // A second selection can complete before this one; drawing the old frame
    // into the new canvas size is what produced stretched images.
    if (maskState.loadId !== loadId) return;
    const canvas = $("maskCanvas");
    const scale = Math.min(1, 1400 / image.naturalWidth);
    canvas.width = Math.round(image.naturalWidth * scale);
    canvas.height = Math.round(image.naturalHeight * scale);
    maskBase.width = canvas.width; maskBase.height = canvas.height;
    maskLayer.width = canvas.width; maskLayer.height = canvas.height;
    maskBase.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
    const lctx = maskLayer.getContext("2d", {willReadFrequently: true});
    lctx.clearRect(0, 0, canvas.width, canvas.height);
    const existing = new Image();
    existing.onload = () => {
      if (maskState.loadId !== loadId) return;
      // The stored mask is an opaque black/white PNG.  Drawing it straight
      // onto the layer would make the layer opaque everywhere and tint the
      // whole frame red; convert it to white-on-transparent first.
      const tmp = document.createElement("canvas");
      tmp.width = canvas.width; tmp.height = canvas.height;
      const tctx = tmp.getContext("2d");
      tctx.drawImage(existing, 0, 0, canvas.width, canvas.height);
      const pixels = tctx.getImageData(0, 0, canvas.width, canvas.height);
      const data = pixels.data;
      for (let i = 0; i < data.length; i += 4) {
        const grey = (data[i] + data[i + 1] + data[i + 2]) / 3;
        data[i] = 255; data[i + 1] = 255; data[i + 2] = 255;
        data[i + 3] = grey > 0 ? 255 : 0;
      }
      tctx.putImageData(pixels, 0, 0);
      lctx.drawImage(tmp, 0, 0);
      maskState.ready = true;
      $("maskZoom").value = 100;
      applyMaskZoom();
      updateMaskReadout();
      renderMask();
    };
    existing.onerror = () => {
      if (maskState.loadId === loadId) setStatus("Could not read the saved mask. Select the frame again to retry.", true);
    };
    try {
      const response = await fetch("/api/masks");
      if (!response.ok) throw new Error("Could not check for saved masks.");
      const masked = (await response.json()).masked || [];
      if (maskState.loadId !== loadId) return;
      if (masked.includes(index)) {
        existing.src = "/api/mask/mask_" + index + ".png?t=" + Date.now();
      } else {
        maskState.ready = true;
        $("maskZoom").value = 100;
        applyMaskZoom(); updateMaskReadout(); renderMask();
      }
    } catch (error) {
      setStatus(error.message);
    }
  };
  image.src = "/artifact/" + encodeURIComponent(source.editor || source.thumbnail);
  // Saving here used to write the *previous* image's layer under the newly
  // selected index; strokes are persisted on release instead.
}
function paintMask(event) {
  if (!maskState.ready) return;
  const canvas = $("maskCanvas");
  const rect = canvas.getBoundingClientRect();
  const x = (event.clientX - rect.left) * (canvas.width / rect.width);
  const y = (event.clientY - rect.top) * (canvas.height / rect.height);
  const ctx = maskLayer.getContext("2d");
  const radius = Number($("maskSize").value) * (canvas.width / rect.width) * 0.5;
  ctx.save();
  ctx.globalCompositeOperation = maskState.mode === "erase" ? "destination-out" : "source-over";
  ctx.fillStyle = "#fff";
  ctx.beginPath();
  if (maskState.last) {
    ctx.lineWidth = radius * 2;
    ctx.lineCap = "round";
    ctx.strokeStyle = "#fff";
    ctx.moveTo(maskState.last.x, maskState.last.y);
    ctx.lineTo(x, y);
    ctx.stroke();
  } else {
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
  maskState.last = { x, y };
  maskChanged();
  if (!maskFrame) maskFrame = requestAnimationFrame(() => {
    maskFrame = null;
    if (maskState.ready) renderMask();
  });
}
function maskPng() {
  if (!maskHasContent()) return null;
  const flat = document.createElement("canvas");
  flat.width = maskLayer.width; flat.height = maskLayer.height;
  const fctx = flat.getContext("2d");
  fctx.fillStyle = "#000";
  fctx.fillRect(0, 0, flat.width, flat.height);
  fctx.drawImage(maskLayer, 0, 0);
  return flat.toDataURL("image/png");
}

async function saveMask(notify = true) {
  if (maskState.saving) return maskState.saving;
  if (!maskState.dirty) return true;
  if (maskState.index < 0 || !maskState.ready) return false;
  // A stroke can begin while an earlier save is in flight. Only acknowledge
  // the latest revision and never switch frames with a failed write.
  maskState.saving = (async () => {
    try {
      while (maskState.dirty) {
        const {index, revision} = maskState;
        const png = maskPng();
        const response = await fetch("/api/mask", {
          method: "POST", headers: {"Content-Type": "application/json"},
          body: JSON.stringify({index, png, session_id: lastState.session_id}),
        });
        const data = await response.json();
        if (!response.ok || !data.ok) throw new Error(data.error || "Mask not saved.");
        if (maskState.revision !== revision) continue;
        maskState.dirty = false;
        setProjectDirty();
        if (notify) setStatus(`Mask ${png ? "saved" : "cleared"} for frame ${index + 1}. Stitch to apply.`);
        if (lastState.panorama) lastState.panorama_stage = "stale";
        markStep(4, false);
        markStep(8, false);
        renderWarnings(lastState);
        applyStepGating();
        refreshMaskBadges();
      }
      return true;
    } catch (error) {
      setStatus("Could not save the mask: " + error.message, true);
      return false;
    }
  })();
  try { return await maskState.saving; }
  finally { maskState.saving = null; }
}
function maskHasContent() {
  const pixels = maskLayer.getContext("2d")
    .getImageData(0, 0, maskLayer.width, maskLayer.height).data;
  for (let i = 3; i < pixels.length; i += 4) if (pixels[i] > 0) return true;
  return false;
}
function updateMaskReadout() {
  const out = $("maskReadout");
  if (!out) return;
  const pixels = maskLayer.getContext("2d").getImageData(0, 0, maskLayer.width, maskLayer.height).data;
  let count = 0;
  for (let i = 0; i < pixels.length; i += 4) if (pixels[i + 3] > 0) count += 1;
  out.textContent = `Hidden: ${(100 * count / (maskLayer.width * maskLayer.height)).toFixed(1)}%`;
}
function buildMaskStrip() {
  const strip = $("maskStrip");
  strip.innerHTML = "";
  sourceEntries.forEach((source, i) => {
    const button = document.createElement("button");
    const img = document.createElement("img");
    img.alt = source.name;
    button.title = `${i + 1} · ${source.name}`;
    const label = document.createElement("span");
    label.textContent = i + 1;
    setImage(img, source.thumbnail);
    button.append(img, label);
    button.onclick = () => selectMaskImage(i);
    strip.appendChild(button);
  });
}
async function refreshMaskBadges() {
  let masked = [];
  try {
    const response = await fetch("/api/masks");
    masked = (await response.json()).masked || [];
  } catch (error) {
    return;
  }
  const set = new Set(masked);
  lastState.masked_images = masked;
  updateMaskBadge(masked);
  [...$("maskStrip").children].forEach((button, i) => {
    button.classList.toggle("masked", set.has(i));
  });
  document.querySelectorAll(".source-card").forEach(card => {
    card.classList.toggle("has-mask", set.has(Number(card.dataset.sourceIndex)));
  });
}
function openMaskEditor() {
  if (!sourceEntries.length) { setStatus("Load images before masking."); return; }
  $("maskEditor").hidden = false;
  $("workspace").inert = document.querySelector(".topbar").inert = true;
  buildMaskStrip();
  selectMaskImage(Math.max(0, selectedSourceNames().indexOf(activeSource)));
  refreshMaskBadges();
  $("maskClose").focus();
  setStatus("Changes save after each stroke. Shift-drag to pan.");
}
$("maskButton").onclick = openMaskEditor;
async function closeMaskEditor() {
  if (!(await saveMask(false))) return false;
  maskState.loadId++;
  maskState.ready = false;
  maskHistory.length = 0;
  $("maskEditor").hidden = true;
  $("workspace").inert = document.querySelector(".topbar").inert = false;
  $("maskButton").focus();
  setStatus(lastState.panorama_stage === "stale" ? "Stitch to apply your edits." : "Mask editor closed.");
  return true;
}
$("maskClose").onclick = closeMaskEditor;
$("maskRed").onclick = () => { maskState.mode = "red"; ["maskRed", "maskErase", "maskFill"].forEach(id => $(id).classList.remove("active")); $("maskRed").classList.add("active"); };
$("maskErase").onclick = () => { maskState.mode = "erase"; ["maskRed", "maskErase", "maskFill"].forEach(id => $(id).classList.remove("active")); $("maskErase").classList.add("active"); };
$("maskShow").onchange = renderMask;
$("maskInvert").onclick = async () => {
  if (!maskState.ready) return;
  rememberMask();
  // The most useful masking trick is to hide everything *except* the
  // small area that matters.  Painting that area and inverting is a click,
  // instead of painting 90% of the frame by hand.
  const ctx = maskLayer.getContext("2d");
  const data = ctx.getImageData(0, 0, maskLayer.width, maskLayer.height);
  const pixels = data.data;
  for (let i = 0; i < pixels.length; i += 4) {
    const hidden = pixels[i + 3] > 0;
    pixels[i] = pixels[i + 1] = pixels[i + 2] = 255;
    pixels[i + 3] = hidden ? 0 : 255;
  }
  ctx.putImageData(data, 0, 0);
  maskChanged();
  updateMaskReadout();
  renderMask();
  await saveMask();
};
$("maskClear").onclick = async () => {
  if (!maskState.ready || !maskHasContent()) return;
  rememberMask();
  maskLayer.getContext("2d").clearRect(0, 0, maskLayer.width, maskLayer.height);
  maskChanged();
  updateMaskReadout();
  renderMask();
  await saveMask();
};
const maskCanvasEl = $("maskCanvas");
maskCanvasEl.addEventListener("pointerdown", (event) => {
  if (!maskState.ready || event.button !== 0 || event.shiftKey || !event.isPrimary) return;
  if (maskState.mode === "fill") { bucketFill(event); return; }
  rememberMask();
  maskState.painting = true; maskState.last = null;
  maskCanvasEl.setPointerCapture(event.pointerId); paintMask(event);
});
maskCanvasEl.addEventListener("pointermove", (event) => { if (maskState.painting) paintMask(event); });
function finishMaskStroke() {
  if (!maskState.painting) return;
  maskState.painting = false;
  maskState.last = null;
  updateMaskReadout();
  saveMask();
}
maskCanvasEl.addEventListener("pointerup", finishMaskStroke);
maskCanvasEl.addEventListener("pointercancel", finishMaskStroke);
maskCanvasEl.addEventListener("lostpointercapture", finishMaskStroke);

// round brush cursor
const maskWrapEl = $("maskWrap");
const maskCursorEl = $("maskCursor");
function moveMaskCursor(event) {
  const size = Number($("maskSize").value);
  maskCursorEl.style.width = size + "px";
  maskCursorEl.style.height = size + "px";
  maskCursorEl.style.left = (event.clientX - size / 2) + "px";
  maskCursorEl.style.top = (event.clientY - size / 2) + "px";
}
maskCanvasEl.addEventListener("pointerenter", () => { maskCursorEl.style.display = "block"; });
maskCanvasEl.addEventListener("pointerleave", () => { maskCursorEl.style.display = "none"; });
maskCanvasEl.addEventListener("pointermove", moveMaskCursor);
new ResizeObserver(() => { if (maskState.ready) applyMaskZoom(); }).observe(maskWrapEl);

// zoom
function applyMaskZoom() {
  // 100% means "fit the frame in the window", not "pixel for pixel".  The
  // previous absolute scale could open an image already zoomed in from the
  // last one, hiding the edges where masks are most often needed.
  const canvas = $("maskCanvas");
  const zoom = Number($("maskZoom").value) / 100;
  const available = Math.max(160, maskWrapEl.clientWidth - 28);
  const fit = Math.min(1, available / Math.max(canvas.width, 1),
                       Math.max(120, maskWrapEl.clientHeight - 28) / Math.max(1, canvas.height));
  const scale = fit * zoom;
  const width = Math.max(1, Math.round(canvas.width * scale));
  canvas.style.width = width + "px";
  canvas.style.height = Math.max(1, Math.round(width * canvas.height / canvas.width)) + "px";
}
$("maskZoom").oninput = applyMaskZoom;
maskWrapEl.addEventListener("wheel", (event) => {
  event.preventDefault();
  const slider = $("maskZoom");
  const next = Number(slider.value) * (event.deltaY < 0 ? 1.12 : 0.89);
  slider.value = Math.max(Number(slider.min), Math.min(Number(slider.max), next));
  applyMaskZoom();
}, { passive: false });

// pan with the middle button (or shift + drag)
let maskPan = null;
maskWrapEl.addEventListener("pointerdown", (event) => {
  if (event.button !== 1 && !(event.button === 0 && event.shiftKey)) return;
  maskPan = { x: event.clientX, y: event.clientY,
              left: maskWrapEl.scrollLeft, top: maskWrapEl.scrollTop };
  event.preventDefault();
});
window.addEventListener("pointermove", (event) => {
  if (!maskPan) return;
  maskWrapEl.scrollLeft = maskPan.left - (event.clientX - maskPan.x);
  maskWrapEl.scrollTop = maskPan.top - (event.clientY - maskPan.y);
});
window.addEventListener("pointerup", () => { maskPan = null; });
window.addEventListener("pointercancel", () => { maskPan = null; });

// bucket fill: trace the outline, then click inside to fill it
function bucketFill(event) {
  const canvas = $("maskCanvas");
  const rect = canvas.getBoundingClientRect();
  const x = Math.floor((event.clientX - rect.left) * canvas.width / rect.width);
  const y = Math.floor((event.clientY - rect.top) * canvas.height / rect.height);
  const W = canvas.width, H = canvas.height;
  if (x < 0 || y < 0 || x >= W || y >= H) return;
  const ctx = maskLayer.getContext("2d");
  const image = ctx.getImageData(0, 0, W, H);
  const data = image.data;
  const start = y * W + x;
  if (data[start * 4 + 3] > 0) return;
  rememberMask();
  const visited = new Uint8Array(W * H);
  const filled = new Uint8Array(W * H);
  const stack = new Int32Array(W * H);
  let top = 0;
  stack[top++] = start;
  visited[start] = 1;
  while (top > 0) {
    const p = stack[--top];
    const o = p * 4;
    if (data[o + 3] > 0) continue;
    data[o] = 255; data[o + 1] = 255; data[o + 2] = 255; data[o + 3] = 255;
    filled[p] = 1;
    const px = p % W, py = (p / W) | 0;
    if (px > 0 && !visited[p - 1]) { visited[p - 1] = 1; stack[top++] = p - 1; }
    if (px < W - 1 && !visited[p + 1]) { visited[p + 1] = 1; stack[top++] = p + 1; }
    if (py > 0 && !visited[p - W]) { visited[p - W] = 1; stack[top++] = p - W; }
    if (py < H - 1 && !visited[p + W]) { visited[p + W] = 1; stack[top++] = p + W; }
  }
  // The brush outline is anti-aliased: its inner rim is semi-transparent
  // (alpha 1..127).  The flood stops at the first painted pixel and leaves
  // that rim unpainted; the saved mask then has a dotted seam between the
  // outline and the fill.  Seal only the semi-transparent pixels that touch
  // the filled interior; the opaque outline core stops it, so the outer edge
  // of the mask does not grow.
  let changed = true;
  while (changed) {
    changed = false;
    for (let p = 0; p < W * H; p++) {
      const alpha = data[p * 4 + 3];
      if (alpha === 0 || alpha >= 128) continue;
      const px = p % W, py = (p / W) | 0;
      if ((px > 0 && filled[p - 1]) || (px < W - 1 && filled[p + 1]) ||
          (py > 0 && filled[p - W]) || (py < H - 1 && filled[p + W])) {
        data[p * 4] = 255; data[p * 4 + 1] = 255;
        data[p * 4 + 2] = 255; data[p * 4 + 3] = 255;
        filled[p] = 1;
        changed = true;
      }
    }
  }
  ctx.putImageData(image, 0, 0);
  maskChanged();
  updateMaskReadout();
  renderMask();
  saveMask();
}

$("maskFill").onclick = () => {
  maskState.mode = "fill";
  ["maskRed", "maskErase", "maskFill"].forEach(id => $(id).classList.remove("active"));
  $("maskFill").classList.add("active");
};
$("maskOptimize").onclick = async () => {
  if (await closeMaskEditor()) $("preview").click();
};
