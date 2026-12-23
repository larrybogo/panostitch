// ---- integrated 360 viewer -------------------------------------------------
// An equirectangular panorama is only useful if you can look at the poles.
// This is a pinhole projection rendered per pixel onto a canvas: no plugin,
// no external viewer, and the same code will serve the patch tool because it
// already knows how a screen point maps to a longitude and latitude.
const sphere = {
  // Positive pitch is downward here: the ray's y becomes -dz after the pitch
  // rotation, and a negative latitude is the floor.
  yaw: 0, pitch: 0, fov: 75 * Math.PI / 180,
  source: null, w: 0, h: 0, data: null, drag: null, frame: null, homePending: true,
};
function sphereHome({data, w, h}) {
  // A short strip can sit entirely to one side of the equirectangular
  // canvas. Keep the usual heading when it has content. Otherwise face
  // the middle of the widest photographed arc, including across the seam.
  const visible = (x, y) => {
    const offset = 4 * (y * w + x);
    return Math.max(data[offset], data[offset + 1], data[offset + 2]) > 5;
  };
  const center = {yaw: 0, pitch: 0};
  const mid = Math.floor(w / 2);
  const equator = Math.floor(h / 2);
  if (visible(mid, equator)) return center;
  const samples = Math.min(w, 720);
  for (const fraction of [0, -0.1, 0.1, -0.2, 0.2, -0.3, 0.3, -0.4, 0.4]) {
    const y = Math.floor(h * (0.5 + fraction));
    const row = Array.from({length: samples}, (_, i) => visible(Math.floor(i * w / samples), y));
    if (!fraction && row.filter(Boolean).length > samples * 0.9) return center;
    let run = 0, best = 0, middle = 0;
    for (let i = 0; i < samples * 2; i++) {
      run = row[i % samples] ? Math.min(samples, run + 1) : 0;
      if (run > best) { best = run; middle = i + 1 - best / 2; }
    }
    if (best >= 2) return {yaw: ((middle % samples) / samples - 0.5) * 2 * Math.PI, pitch: fraction * Math.PI};
  }
  return center;
}

function sphereEnsureSource() {
  const img = $("panoImg");
  if (!img || !img.complete || !img.naturalWidth) return false;
  if (sphere.source === img.src && sphere.data) return true;
  const off = document.createElement("canvas");
  off.width = img.naturalWidth || img.width;
  off.height = img.naturalHeight || img.height;
  if (!off.width || !off.height) return false;
  off.getContext("2d").drawImage(img, 0, 0);
  sphere.w = off.width; sphere.h = off.height;
  sphere.data = off.getContext("2d").getImageData(0, 0, off.width, off.height).data;
  sphere.source = img.src;
  return true;
}
function sphereDraw() {
  const canvas = $("sphereCanvas");
  if (!canvas || canvas.offsetParent === null) return;
  if (!sphereEnsureSource()) return;
  if (sphere.homePending) {
    Object.assign(sphere, sphereHome(sphere));
    sphere.homePending = false;
  }
  const cssW = canvas.clientWidth || 800;
  const cssH = canvas.clientHeight || 420;
  // Keep interaction responsive on high-DPI displays. Release renders at
  // display resolution again. The underlying photo is never resized here.
  const dpr = Math.min(2, window.devicePixelRatio || 1,
    Math.sqrt((sphere.drag ? 240000 : 3000000) / (cssW * cssH)));
  if (canvas.width !== Math.round(cssW * dpr)) { canvas.width = Math.round(cssW * dpr); }
  if (canvas.height !== Math.round(cssH * dpr)) { canvas.height = Math.round(cssH * dpr); }
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  if (sphere.frame?.width !== w || sphere.frame?.height !== h) sphere.frame = ctx.createImageData(w, h);
  const image = sphere.frame;
  const out = image.data;
  const src = sphere.data, sw = sphere.w, sh = sphere.h;
  const focal = (h / 2) / Math.tan(sphere.fov / 2);
  const cy = Math.cos(sphere.yaw), sy = Math.sin(sphere.yaw);
  const cp = Math.cos(sphere.pitch), sp = Math.sin(sphere.pitch);
  for (let y = 0; y < h; y++) {
    const vy = (h / 2 - y) / focal;
    const dy = vy * cp - sp, nz = vy * sp + cp;
    for (let x = 0; x < w; x++) {
      const vx = (x - w / 2) / focal;
      const dx = vx * cy + nz * sy, dz = -vx * sy + nz * cy;
      const len = Math.sqrt(vx * vx + vy * vy + 1);
      const lat = Math.asin(Math.max(-1, Math.min(1, dy / len)));
      const lon = Math.atan2(dx, dz);
      const u = ((lon / (2 * Math.PI)) + 0.5) * sw;
      const v = (0.5 - lat / Math.PI) * sh;
      const x0 = ((u | 0) + sw) % sw, y0 = Math.max(0, Math.min(sh - 1, v | 0));
      const x1 = (x0 + 1) % sw, y1 = Math.min(sh - 1, y0 + 1);
      const fx = u - Math.floor(u), fy = v - Math.floor(v);
      const o = (y * w + x) * 4;
      for (let c = 0; c < 3; c++) {
        const a = src[(y0 * sw + x0) * 4 + c], b = src[(y0 * sw + x1) * 4 + c];
        const cc = src[(y1 * sw + x0) * 4 + c], d = src[(y1 * sw + x1) * 4 + c];
        const top = a + (b - a) * fx, bot = cc + (d - cc) * fx;
        out[o + c] = top + (bot - top) * fy;
      }
      out[o + 3] = 255;
    }
  }
  ctx.putImageData(image, 0, 0);
  patchDrawOutline(ctx, w, h);
}
function sphereSetVisible(on) {
  $("sphereWrap").hidden = !on;
  const img = $("panoImg");
  img.hidden = on ? true : !img.src;
  $("sphereToggle").textContent = on ? "Flat view" : "360° view";
  $("sphereToggle").setAttribute("aria-pressed", String(on));
  if (on) sphereDraw();
}
let sphereFrame;
function requestSphereDraw() {
  if (sphereFrame) return;
  sphereFrame = requestAnimationFrame(() => { sphereFrame = null; sphereDraw(); });
}
if ($("sphereToggle")) {
  $("sphereToggle").onclick = () => sphereSetVisible($("sphereWrap").hidden);
  const canvas = $("sphereCanvas");
  canvas.addEventListener("pointerdown", event => {
    if (event.button !== 0 || !event.isPrimary) return;
    sphere.drag = { x: event.clientX, y: event.clientY, yaw: sphere.yaw, pitch: sphere.pitch };
    canvas.setPointerCapture(event.pointerId);
    canvas.style.cursor = "grabbing";
  });
  canvas.addEventListener("pointermove", event => {
    if (!sphere.drag) return;
    const k = sphere.fov / Math.max(200, canvas.clientHeight);
    sphere.yaw = sphere.drag.yaw - (event.clientX - sphere.drag.x) * k;
    sphere.pitch = Math.max(-Math.PI / 2, Math.min(Math.PI / 2,
      sphere.drag.pitch - (event.clientY - sphere.drag.y) * k));
    requestSphereDraw();
  });
  const stopDrag = () => {
    if (!sphere.drag) return;
    sphere.drag = null;
    canvas.style.cursor = "grab";
    requestSphereDraw();
  };
  canvas.addEventListener("pointerup", stopDrag);
  canvas.addEventListener("pointercancel", stopDrag);
  canvas.addEventListener("lostpointercapture", stopDrag);
  canvas.addEventListener("wheel", event => {
    event.preventDefault();
    sphere.fov = Math.max(20 * Math.PI / 180,
      Math.min(110 * Math.PI / 180, sphere.fov * (event.deltaY > 0 ? 1.08 : 0.92)));
    requestSphereDraw();
  }, { passive: false });
  canvas.addEventListener("dblclick", () => {
    sphere.homePending = $("patchPanel").hidden;
    sphere.yaw = 0; sphere.pitch = $("patchPanel").hidden ? 0 : Math.PI / 2; sphere.fov = 75 * Math.PI / 180;
    sphereDraw();
  });
  canvas.addEventListener("keydown", event => {
    const step = sphere.fov / 12;
    if (event.key === "ArrowLeft") sphere.yaw -= step;
    else if (event.key === "ArrowRight") sphere.yaw += step;
    else if (event.key === "ArrowUp") sphere.pitch = Math.max(-Math.PI / 2, sphere.pitch - step);
    else if (event.key === "ArrowDown") sphere.pitch = Math.min(Math.PI / 2, sphere.pitch + step);
    else return;
    event.preventDefault();
    requestSphereDraw();
  });
}

// ---- Nadir Patch Editor ---------------------------------------------------
// The same projection the viewer draws with, used backwards: a point on the
// canvas is a ray, and the ray is a latitude and longitude.  A drag selects a
// direction and a width; the server cuts that square out of the full-resolution
// panorama so the patch is not limited by what is on screen.
const patchState = {armed: false, drag: null, entry: null, working: false, edited: false, ready: false};

async function patchTask(task) {
  if (patchState.working) return;
  patchState.working = true;
  $("patchPanel").inert = true;
  try { await task(); }
  catch (error) {
    if (!patchState.entry && !$("patchPanel").hidden) {
      patchState.armed = true;
      $("sphereCanvas").style.cursor = "crosshair";
    }
    setStatus(error.message, true);
  }
  finally {
    patchState.working = false;
    $("patchPanel").inert = false;
    patchButtons();
  }
}

function sphereRayAt(clientX, clientY) {
  const canvas = $("sphereCanvas");
  const rect = canvas.getBoundingClientRect();
  const dpr = canvas.width / Math.max(1, rect.width);
  const x = (clientX - rect.left) * dpr;
  const y = (clientY - rect.top) * canvas.height / Math.max(1, rect.height);
  const w = canvas.width, h = canvas.height;
  const focal = (h / 2) / Math.tan(sphere.fov / 2);
  // Canvas Y increases downwards. Match sphereDraw and the inverse projection.
  let dx = (x - w / 2) / focal, dy = (h / 2 - y) / focal, dz = 1.0;
  const cp = Math.cos(sphere.pitch), sp = Math.sin(sphere.pitch);
  const ny = dy * cp - dz * sp, nz = dy * sp + dz * cp;
  dy = ny; dz = nz;
  const cy = Math.cos(sphere.yaw), sy = Math.sin(sphere.yaw);
  const nx = dx * cy + dz * sy, nz2 = -dx * sy + dz * cy;
  dx = nx; dz = nz2;
  const len = Math.hypot(dx, dy, dz);
  return { lat: Math.asin(Math.max(-1, Math.min(1, dy / len))), lon: Math.atan2(dx, dz) };
}

function patchBasis(lat, lon) {
  const c = [Math.cos(lat) * Math.sin(lon), Math.sin(lat), Math.cos(lat) * Math.cos(lon)];
  const up = [-Math.sin(lat) * Math.sin(lon), Math.cos(lat), -Math.sin(lat) * Math.cos(lon)];
  let right = [up[1] * c[2] - up[2] * c[1], up[2] * c[0] - up[0] * c[2],
               up[0] * c[1] - up[1] * c[0]];
  const rl = Math.hypot(...right) || 1;
  right = right.map(v => v / rl);
  const ul = Math.hypot(...up) || 1;
  return { c, right, up: up.map(v => v / ul) };
}

function patchProject(d) {
  const canvas = $("sphereCanvas");
  const cy = Math.cos(sphere.yaw), sy = Math.sin(sphere.yaw);
  let dx = d[0] * cy - d[2] * sy;
  let dz = d[0] * sy + d[2] * cy;
  const cp = Math.cos(sphere.pitch), sp = Math.sin(sphere.pitch);
  const dy = d[1] * cp + dz * sp;
  const dz2 = -d[1] * sp + dz * cp;
  if (dz2 <= 1e-4) return null;
  const focal = (canvas.height / 2) / Math.tan(sphere.fov / 2);
  return [canvas.width / 2 + (dx / dz2) * focal,
          canvas.height / 2 - (dy / dz2) * focal];
}

function patchCorners() {
  const entry = patchState.entry;
  if (!entry) return null;
  const { c, right, up } = patchBasis(entry.lat, entry.lon);
  const t = Math.tan(entry.half);
  const out = [];
  for (const [su, sv] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
    const d = [c[0] + right[0] * su * t + up[0] * sv * t,
               c[1] + right[1] * su * t + up[1] * sv * t,
               c[2] + right[2] * su * t + up[2] * sv * t];
    const len = Math.hypot(...d) || 1;
    out.push(patchProject(d.map(v => v / len)));
  }
  return out;
}

function patchDrawOutline(ctx, w, h) {
  if (!patchState.entry || !ctx) return;
  const corners = patchCorners();
  if (!corners || corners.some(point => !point)) return;
  ctx.save();
  ctx.strokeStyle = "#c3f36a";
  ctx.lineWidth = Math.max(2, w / 500);
  ctx.setLineDash([9, 7]);
  ctx.beginPath();
  corners.forEach(([x, y], index) => index ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
  ctx.closePath();
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "#c3f36a";
  corners.forEach(([x, y]) => {
    ctx.beginPath();
    ctx.arc(x, y, Math.max(6, w / 160), 0, Math.PI * 2);
    ctx.fill();
  });
  ctx.restore();
}

function patchCanvasPoint(event) {
  const canvas = $("sphereCanvas");
  const rect = canvas.getBoundingClientRect();
  const dpr = canvas.width / Math.max(1, rect.width);
  return { x: (event.clientX - rect.left) * dpr,
           y: (event.clientY - rect.top) * canvas.height / Math.max(1, rect.height), dpr };
}

function patchHit(event) {
  const corners = patchCorners();
  if (!corners || corners.some(point => !point)) return "";
  const { x, y, dpr } = patchCanvasPoint(event);
  for (let i = 0; i < 4; i++) {
    const [cx, cy] = corners[i];
    if (Math.hypot(cx - x, cy - y) <= 16 * dpr) return `corner:${i}`;
  }
  const inside = corners.every((_, i) => {
    const a = corners[i], b = corners[(i + 1) % 4];
    return (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) >= 0;
  }) || corners.every((_, i) => {
    const a = corners[i], b = corners[(i + 1) % 4];
    return (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) <= 0;
  });
  return inside ? "move" : "";
}

function patchBoxShow(a, b) {
  const box = $("patchBox");
  const wrap = $("sphereWrap").getBoundingClientRect();
  box.hidden = false;
  box.style.left = `${Math.min(a.x, b.x) - wrap.left}px`;
  box.style.top = `${Math.min(a.y, b.y) - wrap.top}px`;
  box.style.width = `${Math.abs(a.x - b.x)}px`;
  box.style.height = `${Math.abs(a.y - b.y)}px`;
}

const patchMaskCanvas = () => {
  if (!patchState.mask) {
    patchState.mask = document.createElement("canvas");
  }
  return patchState.mask;
};

function patchCtx() {
  return $("patchCanvas").getContext("2d");
}

async function patchShowPreview(entry) {
  patchState.ready = false;
  const image = new Image();
  image.src = artifact(entry.url, Date.now());
  try { await image.decode(); }
  catch { throw new Error("Could not load the patch preview. Select Retry preview or close this patch."); }
  if (patchState.entry !== entry) return;
  const canvas = $("patchCanvas");
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  const mask = patchMaskCanvas();
  mask.width = canvas.width;
  mask.height = canvas.height;
  patchCtx().drawImage(image, 0, 0);
  patchState.ready = true;
}

function patchEventPoint(event) {
  const canvas = $("patchCanvas");
  const rect = canvas.getBoundingClientRect();
  return {
    x: (event.clientX - rect.left) * (canvas.width / Math.max(1, rect.width)),
    y: (event.clientY - rect.top) * (canvas.height / Math.max(1, rect.height)),
    scale: canvas.width / Math.max(1, rect.width),
  };
}

function patchStroke(from, to, radius) {
  const mask = patchMaskCanvas();
  for (const [ctx, colour] of [[patchCtx(), "rgba(255,70,70,0.55)"],
                               [mask.getContext("2d"), "#fff"]]) {
    ctx.save();
    ctx.strokeStyle = colour;
    ctx.fillStyle = colour;
    ctx.lineWidth = radius * 2;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(to.x, to.y, radius, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
}

async function patchApplyBrush() {
  const entry = patchState.entry;
  const mask = patchState.mask;
  if (!entry || !mask) return;
  const data = mask.getContext("2d").getImageData(0, 0, mask.width, mask.height).data;
  let painted = false;
  for (let i = 3; i < data.length; i += 4) {
    if (data[i] > 0) { painted = true; break; }
  }
  if (!painted) return;
  setStatus("Filling from the surrounding floor…");
  await patchTask(async () => {
    try {
      await api("patch/paint", {id: entry.id, draft_only: true, mask: mask.toDataURL("image/png")});
      patchState.edited = true;
      setStatus("Filled from the surrounding floor. Apply the patch to keep the edit.");
    } finally { await patchShowPreview(entry); }
  });
}

function patchInfoUpdate() {
  const entry = patchState.entry;
  if (!entry) return;
  const pan = ((entry.lon * 180 / Math.PI) + 360) % 360;
  const tilt = entry.lat * 180 / Math.PI;
  const fov = entry.half * 2 * 180 / Math.PI;
  $("patchInfo").textContent = `Pan ${pan.toFixed(1)}° · Tilt ${tilt.toFixed(1)}° · FOV ${fov.toFixed(1)}°`;
  $("patchInfo").title = entry.file || "";
}

async function patchReextract() {
  const entry = patchState.entry;
  if (!entry) return;
  await patchCreateAt(entry.lat, entry.lon, entry.half);
}

function patchButtons() {
  const draft = Boolean(patchState.entry);
  const ready = draft && patchState.ready;
  $("patchSave").disabled = !ready || !patchState.edited;
  $("patchUndo").disabled = !draft || (ready && !patchState.edited);
  $("patchUndo").textContent = draft && !ready ? "Retry preview" : "Reset edits";
  $("patchDiscard").disabled = !draft;
  $("patchUseFile").disabled = !ready;
  $("patchOpen").disabled = !ready || !$("patchEditor").value;
  $("patchOpen").title = $("patchEditor").value ? $("patchEditor").selectedOptions[0].textContent :
    "No external editor detected. Use the brush or load an edited file.";
  $("patchSavePano").hidden = draft;
  $("patchCanvas").hidden = !ready;
  $("patchBrush").parentElement.hidden = !ready;
  $("patchInfo").hidden = !ready;
  $("patchHint").textContent = !draft ? "Click the floor to place a patch, or drag a box to size it." :
    !ready ? "The preview is unavailable. Retry to keep working on this patch." :
    "Paint over an object to remove it. Drag the outline to move or resize the patch.";
  applyStepGating();
}

function clearPatch() {
  patchState.entry = null;
  patchState.armed = false;
  patchState.edited = false;
  patchState.ready = false;
  $("patchPanel").hidden = true;
  $("patchBox").hidden = true;
  $("sphereCanvas").style.cursor = "grab";
  patchState.drag = null;
  patchButtons();
  sphereDraw();
}
async function patchClose(discard = false) {
  if (patchState.working) return;
  if (patchState.edited && !discard && !(await dialog("Discard patch edits?", "The current patch has not been applied.",
      {confirm: true, action: "Discard"}))) return;
  await patchTask(async () => {
    if (patchState.entry) await api("patch/discard", {id: patchState.entry.id, draft_only: true});
    clearPatch();
    setStatus("Patch editor closed. The panorama is unchanged.");
  });
}

function patchHalfAngle({c, right, up}, ray) {
  // The patch is a square on a tangent plane. Its angular half-width is
  // measured along a side; the diagonal is longer by a factor of sqrt(2).
  const v = patchBasis(ray.lat, ray.lon).c;
  const dot = axis => axis[0] * v[0] + axis[1] * v[1] + axis[2] * v[2];
  return Math.atan2(Math.max(Math.abs(dot(right)), Math.abs(dot(up))), dot(c));
}

async function patchExtract(a, b) {
  if (Math.abs(a.x - b.x) < 12 || Math.abs(a.y - b.y) < 12) {
    patchState.armed = true;
    setStatus("Drag a bigger box to select a patch area.");
    return;
  }
  const centre = sphereRayAt((a.x + b.x) / 2, (a.y + b.y) / 2);
  const corners = [[a.x, a.y], [b.x, a.y], [a.x, b.y], [b.x, b.y]]
    .map(([x, y]) => sphereRayAt(x, y));
  const basis = patchBasis(centre.lat, centre.lon);
  const half = Math.max(...corners.map(corner => patchHalfAngle(basis, corner)));
  await patchCreateAt(centre.lat, centre.lon, half);
}

async function patchCreateAt(lat, lon, half) {
  $("patchBox").hidden = true;
  await patchTask(async () => {
    if (patchState.edited && !(await dialog("Replace this patch?", "Cutting a new patch resets the current brush or external edits.",
        {confirm: true, action: "Replace"}))) return;
    setStatus("Extracting the selected area…");
    const entry = await api("patch/extract", {lat, lon, half, previous: patchState.entry?.id || null});
    await showPatchDraft(entry);
    setStatus("Patch ready. Paint with the brush or load an edited file.");
  });
}

async function showPatchDraft(entry) {
  patchState.entry = {...entry};
  patchState.edited = Boolean(entry.edited);
  patchState.armed = false;
  $("patchPanel").hidden = false;
  $("patchPanel").open = true;
  setInspector(true);
  $("inspectorContent").scrollTop = 0;
  patchInfoUpdate();
  sphereDraw();
  await patchShowPreview(patchState.entry);
}

function resumePatch(entry) {
  // Keep the cut the photographer actually edited. Extracting again here
  // would silently replace that file with a fresh copy of the panorama.
  sphere.homePending = false;
  sphere.yaw = entry.lon;
  sphere.pitch = -entry.lat;
  sphereSetVisible(true);
  patchTask(async () => {
    await showPatchDraft(entry);
    setStatus("Patch restored. Apply it to keep the edit, or discard it.");
  });
}

let panoIdle = null;
function panoResetIdle() {
  const side = $("inspector");
  side.classList.remove("idle");
  clearTimeout(panoIdle);
  if (!document.body.classList.contains("fullscreen") || !$("patchPanel").hidden) return;
  panoIdle = setTimeout(() => {
    if ($("patchPanel").hidden) side.classList.add("idle");
  }, 3000);
}

let inspectorBeforeFullscreen = false;
function setPanoramaFullscreen(entering) {
  document.body.classList.toggle("fullscreen", entering);
  $("panoFullscreen").textContent = entering ? "Exit fullscreen" : "Fullscreen";
  $("panoFullscreen").setAttribute("aria-pressed", String(entering));
  $("fullscreenInspector").hidden = !entering;
  if (entering) {
    inspectorBeforeFullscreen = !document.body.classList.contains("inspector-hidden");
    if ($("patchPanel").hidden) setInspector(false);
    if ($("sphereWrap").hidden) sphereSetVisible(true);
  } else {
    setInspector(inspectorBeforeFullscreen || Boolean(patchState.entry));
  }
  sphereDraw();
  panoResetIdle();
}
$("panoFullscreen").onclick = () => setPanoramaFullscreen(!document.body.classList.contains("fullscreen"));
document.addEventListener("pointermove", panoResetIdle);
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && document.body.classList.contains("fullscreen") && !document.querySelector("dialog[open]")) {
    setPanoramaFullscreen(false);
    event.preventDefault();
  }
});

if ($("nadirPatch")) {
  $("nadirPatch").onclick = () => {
    setPanoMapVisible(false);
    sphere.homePending = false;
    if ($("sphereWrap").hidden) sphereSetVisible(true);
    sphere.yaw = 0; sphere.pitch = Math.PI / 2; sphereDraw();
    $("patchPanel").hidden = false;
    $("patchPanel").open = true;
    setInspector(!floatingInspector.matches);
    $("inspectorContent").scrollTop = 0;
    $("sphereCanvas").style.cursor = "crosshair";
    patchButtons();
    patchState.armed = true;
    setStatus("Click the floor to place a patch, or drag a box to size it.");
  };
  const canvas = $("sphereCanvas");
  canvas.addEventListener("pointerdown", event => {
    if (!patchState.armed || patchState.working || event.button !== 0) return;
    // Without this the viewer also starts its look-around, so the sphere spins
    // under the box and the drag never becomes a patch.
    event.preventDefault();
    event.stopImmediatePropagation();
    patchState.drag = { x: event.clientX, y: event.clientY };
    canvas.setPointerCapture(event.pointerId);
    patchBoxShow(patchState.drag, patchState.drag);
    canvas.style.cursor = "crosshair";
  }, true);
  canvas.addEventListener("pointermove", event => {
    if (!patchState.armed || !patchState.drag) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    patchBoxShow(patchState.drag, { x: event.clientX, y: event.clientY });
  }, true);
  const finish = event => {
    if (!patchState.armed || !patchState.drag) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    const start = patchState.drag;
    patchState.drag = null;
    $("patchBox").hidden = true;
    patchState.armed = false;
    canvas.style.cursor = "grab";
    const moved = Math.hypot(event.clientX - start.x, event.clientY - start.y);
    if (moved < 12) {
      // A click is how a patch tool is expected to work: put one where the
      // user pointed, at a sensible size, and let the corners adjust it.
      const ray = sphereRayAt(event.clientX, event.clientY);
      patchCreateAt(ray.lat, ray.lon, 0.52);
    } else {
      patchExtract(start, { x: event.clientX, y: event.clientY });
    }
  };
  canvas.addEventListener("pointerup", finish, true);

  // Moving and resizing the patch, the way a patch tool should behave: grab a
  // corner to resize, grab the middle to move it, release to re-cut.
  let patchDrag = null;
  canvas.addEventListener("pointerdown", event => {
    if (patchState.armed || !patchState.entry || patchState.working || !event.isPrimary || event.button !== 0) return;
    const hit = patchHit(event);
    if (!hit) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    patchDrag = {mode: hit, previous: {...patchState.entry}, x: event.clientX, y: event.clientY};
    canvas.setPointerCapture(event.pointerId);
  }, true);
  canvas.addEventListener("pointermove", event => {
    if (!patchDrag || !patchState.entry) return;
    if (Math.hypot(event.clientX - patchDrag.x, event.clientY - patchDrag.y) < 3 && !patchDrag.moved) return;
    patchDrag.moved = true;
    event.preventDefault();
    event.stopImmediatePropagation();
    const ray = sphereRayAt(event.clientX, event.clientY);
    if (patchDrag.mode === "move") {
      patchState.entry.lat = ray.lat;
      patchState.entry.lon = ray.lon;
    } else {
      const basis = patchBasis(patchState.entry.lat, patchState.entry.lon);
      patchState.entry.half = Math.max(0.14, Math.min(1.45, patchHalfAngle(basis, ray)));
    }
    patchInfoUpdate();
    requestSphereDraw();
  }, true);
  canvas.addEventListener("pointerup", async event => {
    if (!patchDrag) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    const drag = patchDrag;
    patchDrag = null;
    if (!drag.moved) return;
    const {lat, lon, half} = patchState.entry;
    patchState.entry = drag.previous;
    await patchCreateAt(lat, lon, half);
    patchInfoUpdate();
    sphereDraw();
  }, true);
  canvas.addEventListener("pointercancel", () => {
    if (patchDrag) patchState.entry = patchDrag.previous;
    patchDrag = null;
    patchState.drag = null;
    $("patchBox").hidden = true;
    requestSphereDraw();
  });

  $("patchClose").onclick = () => patchClose();
  $("patchDiscard").onclick = () => patchClose(true);
  $("patchSave").onclick = () => patchTask(async () => {
    setStatus("Applying the patch…");
    const data = await api("patch/save", {id: patchState.entry.id});
    if (!data.edited) {
      setStatus("No edits found. Use the brush or choose the edited file.", true);
      return;
    }
    clearPatch();
    setProjectDirty();
    showPanoramaOverlay = false;
    await poll();
    setStatus(data.adopted ? `Applied ${data.adopted}.` : "Patch applied. Check the result in the viewer.");
  });
  const patchCanvasEl = $("patchCanvas");
  let brushDown = false, brushLast = null;
  const brushRadius = point => (Number($("patchBrush").value) || 34) / 2 * point.scale;
  patchCanvasEl.addEventListener("pointerdown", event => {
    if (!patchState.entry || patchState.working || event.button !== 0) return;
    event.preventDefault();
    brushDown = true;
    brushLast = patchEventPoint(event);
    patchStroke(brushLast, brushLast, brushRadius(brushLast));
    patchCanvasEl.setPointerCapture(event.pointerId);
  });
  patchCanvasEl.addEventListener("pointermove", event => {
    if (!brushDown) return;
    const point = patchEventPoint(event);
    patchStroke(brushLast, point, brushRadius(point));
    brushLast = point;
  });
  const endBrush = async () => {
    if (!brushDown) return;
    brushDown = false;
    await patchApplyBrush();
  };
  patchCanvasEl.addEventListener("pointerup", endBrush);
  patchCanvasEl.addEventListener("pointercancel", endBrush);
  $("patchUndo").onclick = () => patchState.ready ? patchReextract() :
    patchTask(() => patchShowPreview(patchState.entry));

  $("patchNew").onclick = () => {
    if (floatingInspector.matches) setInspector(false);
    sphere.homePending = false;
    if ($("sphereWrap").hidden) sphereSetVisible(true);
    sphere.yaw = 0; sphere.pitch = Math.PI / 2; sphereDraw();
    patchState.armed = true;
    $("sphereCanvas").style.cursor = "crosshair";
    setStatus("Click the floor to place a patch, or drag to size it.");
  };
  $("patchSavePano").onclick = () => { clearPatch(); saveFinished(); };
  $("patchUseFile").onclick = () => patchTask(async () => {
    const entry = patchState.entry;
    if (!entry) return;
    const path = await choosePath("choose-file", entry.file);
    if (!path) return;
    await api("patch/replace", {id: entry.id, draft_only: true, path});
    patchState.edited = true;
    await patchShowPreview(entry);
    setStatus("Edited patch loaded. Press Apply patch to put it into the panorama.");
  });
  $("patchOpen").onclick = () => patchTask(async () => {
    await api("patch/open", {id: patchState.entry.id, draft_only: true, editor: $("patchEditor").value});
    patchState.edited = true;
    setStatus(`Save changes to ${patchState.entry.file}, then apply the patch. Use edited file to select a copy.`);
  });
}
