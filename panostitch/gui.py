from __future__ import annotations

import itertools
import json
import mimetypes
import os
import shutil
import subprocess
import threading
import time
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import copy

from .cli import IMG_EXTS
from .config import StitchConfig
from .detector import descriptor_norm, detect_features
from .matcher import match_pair
from .stitcher import PanoStitcher


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Panostitch visual test bench</title>
<style>
:root { color-scheme: dark; --bg:#101318; --panel:#191e26; --line:#303846;
        --muted:#9aa6b5; --text:#edf2f7; --good:#45d483; --bad:#ff7272;
        --warn:#f0bd58; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text); font:14px system-ui,sans-serif; }
header { padding:18px 24px; border-bottom:1px solid var(--line); }
h1 { margin:0 0 5px; font-size:21px; }
p { color:var(--muted); margin:5px 0; }
.menu-bar { display:flex; gap:2px; margin:-6px -8px 14px; }
.menu { position:relative; }
.menu > button { color:var(--text); background:transparent; padding:5px 9px; font-weight:500; }
.menu > button:hover { background:#293241; }
.dropdown { display:none; position:absolute; z-index:5; min-width:170px; padding:5px;
            background:#202733; border:1px solid var(--line); border-radius:6px; box-shadow:0 8px 20px #0008; }
.menu:hover .dropdown, .menu:focus-within .dropdown { display:block; }
.dropdown button { display:block; width:100%; text-align:left; color:var(--text);
                   background:transparent; padding:8px 9px; font-weight:500; }
.dropdown button:hover { background:#303a4a; }
.assistant-tabs { display:flex; gap:6px; margin-bottom:16px; }
.assistant-tabs button { flex:1; background:#293241; color:var(--text); }
.assistant-tabs button.active { background:#536783; }
.step { border-left:3px solid #657997; padding:0 0 14px 12px; margin:0 0 15px; }
.step-title { font-weight:700; margin-bottom:8px; }
.step-number { display:inline-grid; place-items:center; width:22px; height:22px;
               margin-right:5px; border-radius:50%; background:#9eafd2; color:#17202e; }
.setup-grid { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
.setup-grid label { font-size:12px; }
.setup-grid input, .setup-grid select { width:100%; margin-top:4px; padding:7px; color:var(--text);
                                         background:#0d1015; border:1px solid var(--line); border-radius:5px; }
.setup-note { color:var(--muted); font-size:12px; margin-top:8px; }
.folder-row { display:flex; gap:6px; align-items:stretch; }
.folder-row input { min-width:0; flex:1; }
.folder-button { flex:0 0 auto; padding:8px 10px; background:#293241; color:var(--text); }
.drop-target { margin-top:7px; padding:9px; border:1px dashed #657997; border-radius:6px;
               color:var(--muted); text-align:center; font-size:12px; }
.drop-target.dragover { border-color:var(--good); background:#183226; color:var(--text); }
.progress-actions { display:flex; justify-content:flex-end; margin-top:12px; }
.progress-actions button { background:#293241; color:var(--text); padding:7px 12px; }
.advanced-panel { display:none; }
.advanced-panel.visible { display:block; }
.assistant-panel.hidden { display:none; }
main { display:grid; grid-template-columns:360px 1fr; min-height:calc(100vh - 76px); }
aside { padding:18px; border-right:1px solid var(--line); background:#14181f; }
section { padding:18px; min-width:0; }
label { display:block; color:var(--muted); margin:0 0 6px; }
input { width:100%; padding:10px; color:var(--text); background:#0d1015; border:1px solid var(--line); border-radius:6px; }
button { cursor:pointer; color:#07120b; background:var(--good); border:0; border-radius:6px; padding:10px 13px; font-weight:700; }
button:disabled { cursor:default; opacity:.5; }
#run { margin-top:12px; width:100%; }
#status { margin-top:14px; padding:10px; border:1px solid var(--line); border-radius:6px; white-space:pre-wrap; }
#progressModal { display:none; position:fixed; inset:0; z-index:20; align-items:center;
                justify-content:center; background:#0009; }
#progressModal.visible { display:flex; }
.progress-card { width:min(460px, calc(100vw - 32px)); padding:22px; background:var(--panel);
                 border:1px solid var(--line); border-radius:10px; box-shadow:0 12px 40px #000b; }
.progress-card h3 { margin:0 0 8px; }
.progress-card p { min-height:36px; margin:8px 0 12px; }
.progress-track { height:14px; overflow:hidden; background:#0b0e13; border:1px solid var(--line); border-radius:8px; }
.progress-fill { width:0%; height:100%; background:var(--good); transition:width .2s ease; }
.progress-meta { display:flex; justify-content:space-between; margin-top:8px; color:var(--muted); }
.summary { display:grid; grid-template-columns:repeat(auto-fit,minmax(130px,1fr)); gap:10px; margin-bottom:14px; }
.card { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:12px; }
.card b { display:block; font-size:21px; margin-top:4px; }
.muted { color:var(--muted); }
.toolbar { display:flex; gap:8px; align-items:center; margin-bottom:12px; }
.toolbar button { background:#293241; color:var(--text); }
#pairList { display:flex; flex-wrap:wrap; gap:6px; margin-bottom:12px; }
.pair { padding:7px 9px; font-weight:600; border:1px solid var(--line); background:#242b35; color:var(--text); }
.pair.good { border-color:var(--good); }
.pair.bad { border-color:var(--bad); }
.pair.selected { outline:2px solid white; }
.viewer { background:#090b0e; border:1px solid var(--line); border-radius:8px; padding:8px; text-align:center; min-height:160px; }
.viewer img { max-width:100%; max-height:62vh; object-fit:contain; }
.viewer .empty { padding:70px 10px; color:var(--muted); }
.source-status { color:var(--muted); margin:0 0 10px; }
.source-grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(150px,1fr)); gap:10px; }
.source-card { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:8px; }
.source-card img { display:block; width:100%; height:120px; object-fit:contain; background:#090b0e; border-radius:5px; }
.source-card b { display:block; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; margin-top:7px; }
.source-card small { color:var(--muted); }
.source-remove { width:100%; margin-top:7px; padding:6px 8px; background:#3a2530; color:#ffd8df; }
.editor { background:#090b0e; border:1px solid var(--line); border-radius:8px; padding:8px; }
.editor-help { color:var(--muted); margin:8px 0; }
.pair-picker { display:grid; grid-template-columns:1fr 1fr; gap:10px; margin:10px 0; }
.image-choice-strip { display:flex; gap:6px; overflow-x:auto; padding:4px 0 8px; }
.image-choice { position:relative; flex:0 0 74px; padding:3px; background:#242b35; color:var(--text); border:2px solid var(--line); }
.image-choice.active { border-color:#fff; outline:2px solid #6d8fd1; }
.image-choice img { display:block; width:64px; height:48px; object-fit:contain; background:#090b0e; }
.image-choice span { position:absolute; top:5px; left:5px; min-width:18px; padding:1px 4px; border-radius:3px; background:#fff; color:#111; font-weight:800; }
.control-workbench { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:10px; }
.control-pane { min-width:0; background:#090b0e; border:1px solid var(--line); border-radius:8px; overflow:hidden; }
.control-pane-title { padding:7px 9px; font-weight:700; border-bottom:1px solid var(--line); }
.control-viewport { height:58vh; overflow:auto; background:#050608; }
.control-viewport img { display:block; max-width:none; cursor:crosshair; }
.control-stage { position:relative; width:max-content; min-width:100%; }
.control-stage img { position:relative; display:block; z-index:1; }
.editor-overlay { position:absolute; inset:0; z-index:2; pointer-events:none; }
.editor-point { position:absolute; transform:translate(-50%,-50%); min-width:18px;
                padding:2px 4px; border-radius:3px; background:#19e6a0; color:#07120b;
                font-size:11px; font-weight:800; text-align:center; pointer-events:none; }
.editor-point.manual { background:#ffd45c; }
.editor-point.predicted { background:#70a7ff; color:#07120b; }
.editor-sight { position:absolute; display:none; transform:translate(-50%,-50%);
                color:#fff; font-size:24px; font-weight:900; text-shadow:0 0 3px #000;
                pointer-events:none; }
.control-tools { display:flex; align-items:center; justify-content:center; gap:8px; margin-top:8px; }
.control-tools button { padding:6px 10px; background:#293241; color:var(--text); }
.control-tools span { min-width:58px; text-align:center; color:var(--muted); }
.editor-help { color:var(--muted); margin:8px 0; }
table { border-collapse:collapse; width:100%; margin-top:10px; }
td { border-bottom:1px solid var(--line); padding:6px 4px; text-align:left; }
td:first-child { color:var(--muted); width:42%; }
.ok { color:var(--good); } .fail { color:var(--bad); }
@media(max-width:900px) { main { grid-template-columns:1fr; } aside { border-right:0; border-bottom:1px solid var(--line); } }
</style>
</head>
<body>
<div id="progressModal" role="status" aria-live="polite">
  <div class="progress-card">
    <h3 id="progressTitle">Working…</h3>
    <p id="progressDetail">Starting…</p>
    <div class="progress-track"><div id="progressFill" class="progress-fill"></div></div>
    <div class="progress-meta"><span>Panostitch is working</span><span id="progressPercent">0%</span></div>
    <div class="progress-actions"><button id="cancelProgress" type="button" hidden>Cancel</button></div>
  </div>
</div>
<header>
  <nav class="menu-bar">
    <div class="menu"><button>File</button><div class="dropdown"><button onclick="newProject()">New project</button><button onclick="openProject()">Open project…</button><button onclick="saveProject()">Save project…</button><button onclick="resetView()">Reset view</button></div></div>
    <div class="menu"><button>Edit</button><div class="dropdown"><button onclick="resetView()">Reset results</button></div></div>
    <div class="menu"><button>View</button><div class="dropdown"><button onclick="viewMode='points';showSelected()">Control points</button><button onclick="viewMode='matches';showSelected()">Match lines</button><button onclick="viewMode='warp';showSelected()">Warped blend</button></div></div>
    <div class="menu"><button>Images</button><div class="dropdown"><button onclick="document.getElementById('path').focus()">Image folder</button><button onclick="setStatus('Images are loaded from the folder path when Run alignment is pressed.')">Image order</button></div></div>
    <div class="menu"><button>Mask</button><div class="dropdown"><button onclick="setStatus('No feature mask is enabled in this diagnostic build.')">Feature mask</button></div></div>
    <div class="menu"><button>Control Points</button><div class="dropdown"><button onclick="document.getElementById('pairList').scrollIntoView()">Pair overlays</button><button onclick="setStatus('Control points are the SIFT correspondences shown in the pair overlays.')">About points</button></div></div>
    <div class="menu"><button>Tools</button><div class="dropdown"><button onclick="document.getElementById('run').click()">Run alignment</button></div></div>
    <div class="menu"><button>Project</button><div class="dropdown"><button onclick="setStatus('Lens and crop settings are applied to the next run.')">Project settings</button></div></div>
    <div class="menu"><button>Help</button><div class="dropdown"><button onclick="setStatus('Enter the lens projection, focal length and crop factor before alignment.')">Lens setup help</button></div></div>
  </nav>
  <h1>Panostitch visual test bench</h1><p>Set the lens profile first, then inspect alignment and panorama results.</p>
</header>
<main>
<aside>
  <div class="assistant-tabs"><button id="assistantTab" class="active">Project Assistant</button><button id="advancedTab">Advanced</button></div>
  <div id="assistantPanel" class="assistant-panel">
    <div class="step"><div class="step-title"><span class="step-number">1</span>Load images</div>
      <label for="path">Image folder</label>
      <div class="folder-row"><input id="path" spellcheck="false" placeholder="/home/des/Downloads/Sample Pano /6 panos"><button id="chooseFolder" class="folder-button" type="button">Choose…</button></div>
      <div id="folderDrop" class="drop-target">Drop a folder here, or paste its path above</div>
      <button id="loadFolder" style="margin-top:8px;width:100%;">Choose folder &amp; load images</button>
    </div>
    <div class="step"><div class="step-title"><span class="step-number">2</span>Set up panorama</div>
      <div class="setup-grid">
        <label>Lens projection<select id="lensModel"><option value="circular_fisheye">Circular fisheye</option><option value="full_frame_fisheye">Full-frame fisheye</option><option value="rectilinear">Rectilinear</option></select></label>
        <label>Focal length (mm)<input id="focalLength" type="number" min="0.1" step="0.1" value="7.5"></label>
        <label>Crop factor<input id="cropFactor" type="number" min="0.1" step="0.1" value="1.5"></label>
        <label>Output surface<select id="surface"><option value="spherical">Spherical</option><option value="cylindrical">Cylindrical</option></select></label>
      </div>
      <div id="sensorNote" class="setup-note"></div>
      <div class="setup-note">Lens values are recorded in the run configuration. The full fisheye ray model is the next calibration step.</div>
    </div>
    <div class="step"><div class="step-title"><span class="step-number">3</span>Align and preview</div>
      <button id="run" style="width:100%;">Align images</button>
      <button id="preview" style="width:100%;margin-top:8px;background:#536783;color:var(--text);" disabled>Control points editor</button>
      <button id="openViewer" style="width:100%;margin-top:8px;background:#536783;color:var(--text);" disabled>Open in SphereView</button>
      <label style="margin-top:10px;">Save path<input id="savePath" spellcheck="false" value="/home/des/Pictures/panostitch-panorama.jpg"></label>
      <button id="save" style="width:100%;margin-top:8px;background:#536783;color:var(--text);" disabled>Save equirectangular image</button>
    </div>
  </div>
  <div id="advancedPanel" class="advanced-panel">
    <label>Lowe ratio<input id="ratio" type="number" min="0.5" max="0.99" step="0.01" value="0.75"></label>
    <label style="margin-top:10px;">RANSAC threshold (px)<input id="ransac" type="number" min="0.5" step="0.5" value="3.0"></label>
    <label style="margin-top:10px;">Minimum inliers<input id="minInliers" type="number" min="4" step="1" value="30"></label>
  </div>
  <div id="status">Ready.</div>
  <p style="margin-top:16px">The folder path is read by the local Python process; the browser does not upload your images.</p>
</aside>
<section>
  <div class="summary">
    <div class="card">Images<b id="images">—</b></div>
    <div class="card">Verified pairs<b id="verified">—</b></div>
    <div class="card">Best inliers<b id="best">—</b></div>
    <div class="card">Result<b id="result">—</b></div>
    <div class="card">Lens<b id="lensProfile">—</b></div>
    <div class="card">Optimizer<b id="optimizer">—</b></div>
  </div>
  <h3>Source images</h3>
  <p id="sourceStatus" class="source-status">No images loaded.</p>
  <div id="sourceImages" class="source-grid"><div class="viewer empty">Choose a folder and click Load images.</div></div>
  <div class="toolbar"><strong>Pair overlays</strong><span id="viewHint" class="muted">green = RANSAC inlier, red = rejected mutual match</span><button id="matchesMode">Match lines</button><button id="warpMode">Warped blend</button><button id="controlMode">Control points</button></div>
  <div id="pairList"></div>
  <div class="viewer"><div id="viewerEmpty" class="empty">Run a folder to view match overlays.</div><img id="viewerImg" hidden></div>
  <table id="pairTable" hidden></table>
  <div id="controlEditor" hidden>
    <h3>Manual control points</h3>
    <p class="editor-help">Choose any image number on each side, including 6 → 1. Detected inlier points are numbered in both views. Zoom stays synchronized; pan each image independently with its scrollbars. Click a point on the left, then accept or correct the predicted point on the right.</p>
    <div class="pair-picker">
      <div><strong>Left image</strong><div id="editorLeftChoices" class="image-choice-strip"></div></div>
      <div><strong>Right image</strong><div id="editorRightChoices" class="image-choice-strip"></div></div>
    </div>
    <div class="control-workbench">
      <div class="control-pane"><div id="editorLeftLabel" class="control-pane-title">Left image</div><div id="editorLeftViewport" class="control-viewport"><div id="editorLeftStage" class="control-stage"><img id="editorLeftImg"><div id="editorLeftOverlay" class="editor-overlay"><span id="editorLeftSight" class="editor-sight">×</span></div></div></div></div>
      <div class="control-pane"><div id="editorRightLabel" class="control-pane-title">Right image</div><div id="editorRightViewport" class="control-viewport"><div id="editorRightStage" class="control-stage"><img id="editorRightImg"><div id="editorRightOverlay" class="editor-overlay"><span id="editorRightSight" class="editor-sight">×</span></div></div></div></div>
    </div>
    <div class="control-tools"><button id="zoomOut">−</button><span id="zoomLabel">Fit</span><button id="zoomIn">+</button><button id="zoomFit">Fit</button></div>
    <p id="editorStatus" class="editor-help">No manual points added.</p>
  </div>
  <h3>Panorama</h3>
  <div class="viewer"><div id="panoEmpty" class="empty">An initial panorama will appear here after alignment.</div><img id="panoImg" hidden></div>
</section>
</main>
<script>
const $ = id => document.getElementById(id);
let reports = [];
let pollTimer = null;
let selectedIndex = -1;
let viewMode = "points";
let manualPoints = {};
let pendingPoint = null;
let editorLeftIndex = -1;
let editorRightIndex = -1;
let editorZoom = 0.14;
let editorFit = false;
let lastEditorPair = "";
let editorControlPoints = [];
let sourceEntries = [];
let removedSources = new Set();
let folderSelected = false;
let pendingProject = null;
let needsOptimization = false;
$("path").value = __INITIAL_PATH__ || "/home/des/Downloads/Sample Pano /6 panos";
function setImageFolder(value) {
  const path = String(value || "").trim();
  if (!path) return false;
  $("path").value = path;
  folderSelected = true;
  $("sourceStatus").textContent = `Folder selected: ${path}`;
  setStatus("Folder selected. Click Load images when ready.");
  return true;
}
function fileUriToPath(value) {
  const uri = String(value || "").trim();
  if (!uri.toLowerCase().startsWith("file://")) return "";
  try { return decodeURIComponent(new URL(uri).pathname); }
  catch (_) { return decodeURIComponent(uri.replace(/^file:\/\//i, "")); }
}
function droppedFolderPath(event) {
  const transfer = event.dataTransfer;
  const uri = (transfer.getData("text/uri-list") || "").split(/\r?\n/)
    .find(value => value && !value.startsWith("#"));
  const uriPath = fileUriToPath(uri);
  if (uriPath) return uriPath;
  const files = transfer.files || [];
  if (files.length && files[0].path) return files[0].path;
  const textPath = (transfer.getData("text/plain") || "").trim();
  return textPath.startsWith("/") ? textPath : "";
}
$("folderDrop").ondragover = event => { event.preventDefault(); $("folderDrop").classList.add("dragover"); };
$("folderDrop").ondragleave = () => $("folderDrop").classList.remove("dragover");
$("folderDrop").ondrop = event => {
  event.preventDefault(); $("folderDrop").classList.remove("dragover");
  if (!setImageFolder(droppedFolderPath(event))) {
    setStatus("The browser did not provide the folder path. Paste the local path or use Choose….");
  }
};
function showProgress(title, detail, percent = 0, cancellable = false) {
  $("progressTitle").textContent = title;
  $("progressDetail").textContent = detail;
  const value = Math.max(0, Math.min(100, Number(percent) || 0));
  $("progressFill").style.width = `${value}%`;
  $("progressPercent").textContent = `${Math.round(value)}%`;
  $("cancelProgress").hidden = !cancellable;
  $("cancelProgress").disabled = false;
  $("progressModal").classList.add("visible");
}
function updateProgress(data) {
  if (data.status !== "running") {
    hideProgress();
    return;
  }
  showProgress(data.operation || "Working…", data.message || "Working…", data.progress ?? 0,
               true);
}
function hideProgress() {
  $("progressModal").classList.remove("visible");
  $("cancelProgress").hidden = true;
  $("cancelProgress").disabled = false;
}
function updateSensorNote() {
  const crop = parseFloat($("cropFactor").value) || 1;
  const focal = parseFloat($("focalLength").value) || 0;
  const width = 36 / crop;
  const equivalent = focal * crop;
  $("sensorNote").textContent = `${focal.toFixed(2)} mm × ${crop.toFixed(1)} crop = ${equivalent.toFixed(2)} mm full-frame-equivalent focal length; estimated sensor width ${width.toFixed(1)} mm`;
}
function clearAlignmentResults() {
  reports = []; selectedIndex = -1; $("pairList").innerHTML = ""; $("pairTable").hidden = true;
  $("viewerEmpty").hidden = false; $("viewerImg").hidden = true; $("viewerImg").removeAttribute("src");
  $("controlEditor").hidden = true; $("panoEmpty").hidden = false; $("panoEmpty").textContent = "An initial panorama will appear here after alignment."; $("panoImg").hidden = true; $("panoImg").removeAttribute("src");
  $("verified").textContent = "—"; $("best").textContent = "—"; $("result").textContent = "—"; $("result").className = ""; $("optimizer").textContent = "—";
  needsOptimization = false; $("preview").textContent = "Control points editor"; $("save").disabled = true; $("openViewer").disabled = true;
  editorLeftIndex = -1; editorRightIndex = -1; editorControlPoints = []; pendingPoint = null; editorZoom = 0.14; editorFit = false;
}
function resetView() { sourceEntries = []; removedSources.clear(); manualPoints = {}; pendingProject = null; clearAlignmentResults(); $("sourceImages").innerHTML = '<div class="viewer empty">Choose a folder and click Load images.</div>'; $("sourceStatus").textContent = "No images loaded."; $("images").textContent = "—"; $("preview").disabled = true; setStatus("View reset."); }
function projectNumber(id, fallback) {
  const value = Number.parseFloat($(id).value);
  return Number.isFinite(value) ? value : fallback;
}
function projectSnapshot() {
  return {
    format: "panostitch-project",
    version: 1,
    image_folder: $("path").value.trim(),
    excluded_images: sourceEntries.filter(source => removedSources.has(source.name)).map(source => source.name),
    settings: {
      lens_model: $("lensModel").value,
      focal_length_mm: projectNumber("focalLength", 7.5),
      crop_factor: projectNumber("cropFactor", 1.5),
      surface: $("surface").value,
      ratio: projectNumber("ratio", 0.75),
      ransac_thresh_px: projectNumber("ransac", 3.0),
      min_inliers: Math.round(projectNumber("minInliers", 30)),
    },
    manual_points: manualPoints,
    save_path: $("savePath").value.trim(),
  };
}
async function chooseProjectPath(mode) {
  const response = await fetch("/api/choose-project-path", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({mode, path: $("path").value})});
  const data = await response.json();
  if (!response.ok || !data.path) {
    setStatus(data.error || "No project file was selected.");
    return "";
  }
  return data.path;
}
async function saveProject() {
  const path = await chooseProjectPath("save");
  if (!path) return;
  setStatus("Saving project…");
  const response = await fetch("/api/save-project", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({path, project:projectSnapshot()})});
  const data = await response.json();
  setStatus(response.ok ? `Project saved to ${data.path}.` : (data.error || "Could not save the project."));
}
function setProjectSettings(settings) {
  const values = settings || {};
  $("lensModel").value = values.lens_model || "circular_fisheye";
  $("focalLength").value = values.focal_length_mm ?? 7.5;
  $("cropFactor").value = values.crop_factor ?? 1.5;
  $("surface").value = values.surface || "spherical";
  $("ratio").value = values.ratio ?? 0.75;
  $("ransac").value = values.ransac_thresh_px ?? 3.0;
  $("minInliers").value = values.min_inliers ?? 30;
  updateSensorNote();
}
async function openProject() {
  const path = await chooseProjectPath("open");
  if (!path) return;
  const response = await fetch("/api/open-project", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({path})});
  const data = await response.json();
  if (!response.ok || !data.project) { setStatus(data.error || "Could not open the project."); return; }
  const project = data.project;
  pendingProject = project;
  manualPoints = project.manual_points || {};
  $("path").value = project.image_folder || "";
  $("savePath").value = project.save_path || "/home/des/Pictures/panostitch-panorama.jpg";
  setProjectSettings(project.settings);
  folderSelected = Boolean($("path").value.trim());
  if (!folderSelected) { setStatus("Project opened, but it has no image folder."); return; }
  setStatus(`Project opened. Loading images from ${$("path").value}…`);
  loadCurrentFolder();
}
async function newProject() {
  if (!window.confirm("Start a new project? Unsaved project settings and alignment results will be cleared, but image files will not be deleted.")) return;
  const response = await fetch("/api/new-project", {method:"POST", headers:{"Content-Type":"application/json"}, body:"{}"});
  const data = await response.json();
  if (!response.ok) { setStatus(data.error || "Finish or cancel the current operation first."); return; }
  resetView();
  $("path").value = ""; folderSelected = false;
  setProjectSettings({}); $("savePath").value = "/home/des/Pictures/panostitch-panorama.jpg";
  setStatus("New project ready. Choose an image folder to begin.");
}
function setStatus(text) { $("status").textContent = text; }
function renderSourceCards() {
  const sources = sourceEntries.filter(source => !removedSources.has(source.name));
  $("images").textContent = sources.length || "—";
  $("sourceStatus").textContent = sourceEntries.length
    ? `${sources.length} selected of ${sourceEntries.length} loaded.`
    : "No images loaded.";
  const grid = $("sourceImages"); grid.innerHTML = "";
  if (!sources.length) {
    grid.innerHTML = '<div class="viewer empty">All loaded images have been removed from this project.</div>';
    return;
  }
  sources.forEach(source => {
    const card = document.createElement("div"); card.className = "source-card";
    const img = document.createElement("img"); img.src = "/artifact/" + encodeURIComponent(source.thumbnail) + "?t=" + Date.now(); img.alt = source.name;
    const title = document.createElement("b"); title.textContent = `${source.index}. ${source.name}`; title.title = source.name;
    const size = document.createElement("small"); size.textContent = `${source.width} × ${source.height}`;
    const remove = document.createElement("button"); remove.className = "source-remove"; remove.textContent = "Remove";
    remove.onclick = () => { removedSources.add(source.name); manualPoints = {}; pendingPoint = null; clearAlignmentResults(); $("preview").disabled = true; renderSourceCards(); setStatus(`${source.name} removed from this project. Previous alignment results were cleared; the original file was not deleted.`); };
    card.append(img, title, size, remove); grid.appendChild(card);
  });
}
function renderSources(data) {
  sourceEntries = data.source_images || [];
  removedSources.clear();
  if (pendingProject) {
    removedSources = new Set(pendingProject.excluded_images || []);
    manualPoints = pendingProject.manual_points || {};
    pendingProject = null;
  }
  $("images").textContent = data.images ?? sourceEntries.length ?? "—";
  renderSourceCards();
}
function selectedSourceNames() {
  return sourceEntries.filter(source => !removedSources.has(source.name)).map(source => source.name);
}
function showSelected() {
  const r = reports[selectedIndex]; if (!r) return;
  $("viewerEmpty").hidden = true; $("viewerImg").hidden = false;
  const name = viewMode === "warp" ? r.warp : viewMode === "points" ? (r.control || r.overlay) : r.overlay;
  $("viewHint").textContent = viewMode === "points" ? "numbered control points; click Control points to add manual pairs" : viewMode === "warp" ? "left image blended with the warped right image" : "green = RANSAC inlier, red = rejected mutual match";
  $("viewerImg").src = "/artifact/" + encodeURIComponent(name) + "?t=" + Date.now();
}
function pairForEditor() {
  if (editorLeftIndex === editorRightIndex) return -1;
  const a = Math.min(editorLeftIndex, editorRightIndex);
  const b = Math.max(editorLeftIndex, editorRightIndex);
  return reports.findIndex(r => r.i === a && r.j === b);
}
function renderPairSelectors() {
  const makeStrip = (containerId, side) => {
    const strip = $(containerId); if (!strip) return;
    strip.innerHTML = "";
    sourceEntries.forEach((source, index) => {
      if (removedSources.has(source.name)) return;
      const button = document.createElement("button");
      button.className = "image-choice" + ((side === "left" ? editorLeftIndex : editorRightIndex) === index ? " active" : "");
      button.title = source.name;
      const image = document.createElement("img");
      image.src = "/artifact/" + encodeURIComponent(source.thumbnail) + "?t=" + Date.now();
      image.alt = source.name;
      const number = document.createElement("span");
      number.textContent = source.index;
      button.append(image, number);
      button.onclick = () => {
        if (side === "left") editorLeftIndex = index;
        else editorRightIndex = index;
        pendingPoint = null;
        showEditor();
      };
      strip.appendChild(button);
    });
  };
  makeStrip("editorLeftChoices", "left");
  makeStrip("editorRightChoices", "right");
}
function applyEditorZoom() {
  [$("editorLeftImg"), $("editorRightImg")].forEach((image, index) => {
    if (!image || !image.naturalWidth) return;
    const width = Math.max(1, Math.round(image.naturalWidth * editorZoom));
    const height = Math.max(1, Math.round(image.naturalHeight * editorZoom));
    image.style.width = `${width}px`;
    image.style.height = `${height}px`;
    const stage = index === 0 ? $("editorLeftStage") : $("editorRightStage");
    if (stage) {
      stage.style.width = `${width}px`;
      stage.style.height = `${height}px`;
    }
  });
  $("zoomLabel").textContent = `${Math.round(editorZoom * 100)}%`;
  renderEditorPoints();
}
function fitEditor() {
  const image = $("editorLeftImg"); const viewport = $("editorLeftViewport");
  if (!image || !image.naturalWidth || !viewport) return;
  editorZoom = Math.min(1, viewport.clientWidth / image.naturalWidth,
                        viewport.clientHeight / image.naturalHeight);
  editorZoom = Math.max(editorZoom, 0.02);
  applyEditorZoom();
  $("editorLeftViewport").scrollLeft = 0; $("editorLeftViewport").scrollTop = 0;
  $("editorRightViewport").scrollLeft = 0; $("editorRightViewport").scrollTop = 0;
}
function setEditorZoom(value) {
  editorFit = false;
  editorZoom = Math.min(4, Math.max(0.02, value));
  applyEditorZoom();
}
function editorImagesReady() {
  if (editorFit && $("editorLeftImg").naturalWidth && $("editorRightImg").naturalWidth) fitEditor();
  else applyEditorZoom();
}
function editorPointFromEvent(image, event) {
  const rect = image.getBoundingClientRect();
  return [
    Math.max(0, Math.min(image.naturalWidth,
      (event.clientX - rect.left) * image.naturalWidth / rect.width)),
    Math.max(0, Math.min(image.naturalHeight,
      (event.clientY - rect.top) * image.naturalHeight / rect.height)),
  ];
}
function editorPairKey() {
  return `${Math.min(editorLeftIndex, editorRightIndex)}-${Math.max(editorLeftIndex, editorRightIndex)}`;
}
function editorPointForSide(point, side) {
  if (editorLeftIndex < editorRightIndex) return side === "left" ? point.left : point.right;
  return side === "left" ? point.right : point.left;
}
function renderPointLayer(side) {
  const overlay = $(side === "left" ? "editorLeftOverlay" : "editorRightOverlay");
  if (!overlay) return;
  overlay.querySelectorAll(".editor-point").forEach(node => node.remove());
  const addPoint = (point, label, className) => {
    const [x, y] = editorPointForSide(point, side);
    const marker = document.createElement("span");
    marker.className = `editor-point ${className}`;
    marker.textContent = label;
    marker.style.left = `${x * editorZoom}px`;
    marker.style.top = `${y * editorZoom}px`;
    overlay.appendChild(marker);
  };
  let number = 1;
  editorControlPoints.forEach(point => {
    addPoint(point, point.manual ? `M${point.manual}` : number++, point.manual ? "manual" : "auto");
  });
  if (pendingPoint) {
    const [x, y] = side === "left"
      ? pendingPoint.point
      : (pendingPoint.prediction || pendingPoint.point);
    const marker = document.createElement("span");
    marker.className = "editor-point predicted";
    marker.textContent = "?";
    marker.style.left = `${x * editorZoom}px`;
    marker.style.top = `${y * editorZoom}px`;
    overlay.appendChild(marker);
  }
}
function renderEditorPoints() {
  renderPointLayer("left");
  renderPointLayer("right");
}
function pointDistance(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}
function nearestEditorPrediction(point) {
  let nearest = null;
  let distance = Infinity;
  editorControlPoints.forEach(candidate => {
    if (candidate.manual) return;
    const left = editorPointForSide(candidate, "left");
    const current = pointDistance(point, left);
    if (current < distance) {
      distance = current;
      nearest = editorPointForSide(candidate, "right");
    }
  });
  return distance <= 180 ? nearest : null;
}
function focusEditorPoint(side, point) {
  if (!point) return;
  const viewport = $(side === "left" ? "editorLeftViewport" : "editorRightViewport");
  viewport.scrollLeft = Math.max(0, point[0] * editorZoom - viewport.clientWidth / 2);
  viewport.scrollTop = Math.max(0, point[1] * editorZoom - viewport.clientHeight / 2);
}
function moveEditorSight(side, event) {
  const point = editorPointFromEvent(event.currentTarget, event);
  const sight = $(side === "left" ? "editorLeftSight" : "editorRightSight");
  sight.style.left = `${point[0] * editorZoom}px`;
  sight.style.top = `${point[1] * editorZoom}px`;
  sight.style.display = "block";
}
function hideEditorSight(side) {
  $(side === "left" ? "editorLeftSight" : "editorRightSight").style.display = "none";
}
function showEditor() {
  $("controlEditor").hidden = false;
  renderPairSelectors();
  if (editorLeftIndex < 0 || editorRightIndex < 0) {
    $("editorStatus").textContent = "Choose one image on the left and a different image on the right.";
    return;
  }
  const pairIndex = pairForEditor();
  if (pairIndex < 0) {
    $("editorStatus").textContent = "Choose two different image numbers.";
    return;
  }
  const r = reports[pairIndex];
  const leftSource = sourceEntries[editorLeftIndex];
  const rightSource = sourceEntries[editorRightIndex];
  if (!r || !leftSource || !rightSource) return;
  const pairKey = `${editorLeftIndex}-${editorRightIndex}`;
  if (pairKey !== lastEditorPair) { lastEditorPair = pairKey; editorZoom = 0.14; editorFit = false; }
  $("editorLeftLabel").textContent = `Image ${leftSource.index}: ${leftSource.name}`;
  $("editorRightLabel").textContent = `Image ${rightSource.index}: ${rightSource.name}`;
  const leftName = editorLeftIndex === r.i
    ? (r.control_left || leftSource.editor || leftSource.thumbnail)
    : (r.control_right || leftSource.editor || leftSource.thumbnail);
  const rightName = editorRightIndex === r.i
    ? (r.control_left || rightSource.editor || rightSource.thumbnail)
    : (r.control_right || rightSource.editor || rightSource.thumbnail);
  $("editorLeftImg").onload = editorImagesReady;
  $("editorRightImg").onload = editorImagesReady;
  if ($("editorLeftImg").dataset.artifactName !== leftName) {
    $("editorLeftImg").dataset.artifactName = leftName;
    $("editorLeftImg").src = "/artifact/" + encodeURIComponent(leftName);
  }
  if ($("editorRightImg").dataset.artifactName !== rightName) {
    $("editorRightImg").dataset.artifactName = rightName;
    $("editorRightImg").src = "/artifact/" + encodeURIComponent(rightName);
  }
  const a = Math.min(editorLeftIndex, editorRightIndex);
  const b = Math.max(editorLeftIndex, editorRightIndex);
  const key = `${a}-${b}`;
  editorControlPoints = (r.control_points || []).map(point => ({
    left: point.left,
    right: point.right,
    manual: false,
  }));
  (manualPoints[key] || []).forEach((value, index) => {
    const canonical = {left: [value[0], value[1]], right: [value[2], value[3]], manual: index + 1};
    editorControlPoints.push(canonical);
  });
  renderEditorPoints();
  const count = (manualPoints[key] || []).length;
  $("editorStatus").textContent = `${count} manual point pair${count === 1 ? "" : "s"} added for image pair ${a + 1}–${b + 1}.` + (pendingPoint ? " Now click its match in the right image." : "");
}
function openControlEditor() {
  if (!reports.length) {
    setStatus("Align images before opening the control points editor.");
    return;
  }
  const selected = reports[selectedIndex] || reports[0];
  if (editorLeftIndex < 0 || editorRightIndex < 0) {
    editorLeftIndex = selected.i;
    editorRightIndex = selected.j;
  }
  viewMode = "points";
  showSelected();
  showEditor();
  $("controlEditor").scrollIntoView({behavior:"smooth", block:"start"});
}
function selectPair(index) {
  selectedIndex = index;
  reports.forEach((r, i) => { const b = $("pair-" + i); if (b) b.classList.toggle("selected", i === index); });
  const r = reports[index]; if (!r) return;
  showSelected();
  const rows = [["Pair", `${r.i + 1}–${r.j + 1}`], ["Status", r.status], ["Keypoints", `${r.keypoints_i} / ${r.keypoints_j}`], ["Raw knn", `${r.raw_i} / ${r.raw_j}`], ["After Lowe", `${r.lowe_i} / ${r.lowe_j}`], ["Mutual", r.mutual], ["RANSAC inliers", r.inliers], ["Confidence", r.confidence.toFixed(2)]];
  $("pairTable").hidden = false; $("pairTable").innerHTML = rows.map(x => `<tr><td>${x[0]}</td><td>${x[1]}</td></tr>`).join("");
  if (!$("controlEditor").hidden) showEditor();
}
function render(data) {
  reports = data.pairs || [];
  renderSources(data);
  needsOptimization = false; $("preview").textContent = "Control points editor"; $("save").disabled = !data.panorama; $("openViewer").disabled = !data.panorama;
  $("images").textContent = data.images ?? "—";
  $("verified").textContent = `${data.verified ?? 0}/${reports.length}`;
  $("best").textContent = data.best_inliers ?? "—";
  const equivalentFocal = data.lens ? (data.lens.equivalent_focal_length_mm ?? data.lens.focal_length_mm * data.lens.crop_factor) : null;
  $("lensProfile").textContent = data.lens ? `${data.lens.focal_length_mm}mm → ${equivalentFocal.toFixed(2)}mm eq` : "—";
  $("optimizer").textContent = data.optimizer ? `${data.optimizer.rms_before.toFixed(2)} → ${data.optimizer.rms_after.toFixed(2)} px` : "—";
  const aligned = data.status === "aligned" || data.can_preview;
  $("result").textContent = data.panorama ? (data.panorama_stage === "initial" ? "INITIAL" : "OK") : aligned ? "ALIGNED" : "FAILED";
  $("result").className = data.panorama || aligned ? "ok" : "fail";
  const list = $("pairList"); list.innerHTML = "";
  reports.forEach((r, i) => { const b = document.createElement("button"); b.id = "pair-" + i; b.className = "pair " + (r.verified ? "good" : "bad"); b.textContent = `${r.i + 1}–${r.j + 1}: ${r.inliers}`; b.onclick = () => selectPair(i); list.appendChild(b); });
  if (data.panorama) { $("panoEmpty").hidden = true; $("panoImg").hidden = false; $("panoImg").src = "/artifact/" + encodeURIComponent(data.panorama) + "?t=" + Date.now(); }
  if (reports.length) selectPair(0);
}
$("matchesMode").onclick = () => { viewMode = "matches"; $("controlEditor").hidden = true; showSelected(); };
$("warpMode").onclick = () => { viewMode = "warp"; $("controlEditor").hidden = true; showSelected(); };
$("controlMode").onclick = openControlEditor;
function addEditorPoint(side, event) {
  const pairIndex = pairForEditor();
  if (pairIndex < 0) { $("editorStatus").textContent = "Choose two different image numbers."; return; }
  const image = event.currentTarget;
  const point = editorPointFromEvent(image, event);
  if (side === "left") {
    pendingPoint = {index: editorLeftIndex, point, prediction: nearestEditorPrediction(point)};
    renderEditorPoints();
    focusEditorPoint("right", pendingPoint.prediction);
    $("editorStatus").textContent = pendingPoint.prediction
      ? "Predicted match marked with ?. The right view was centered there; correct it if needed, then click the right image."
      : "No nearby detected match. Find the corresponding feature and click the right image.";
    return;
  }
  if (!pendingPoint) {
    $("editorStatus").textContent = "Click the left-image point first, then its right-image match.";
    return;
  }
  const leftPoint = pendingPoint.point;
  const a = Math.min(editorLeftIndex, editorRightIndex);
  const b = Math.max(editorLeftIndex, editorRightIndex);
  const values = editorLeftIndex < editorRightIndex
    ? [leftPoint[0], leftPoint[1], point[0], point[1]]
    : [point[0], point[1], leftPoint[0], leftPoint[1]];
  const key = `${a}-${b}`;
  manualPoints[key] = manualPoints[key] || [];
  manualPoints[key].push(values);
  needsOptimization = true; $("preview").disabled = false; $("preview").textContent = "Optimize panorama"; $("save").disabled = true; $("openViewer").disabled = true;
  pendingPoint = null;
  editorControlPoints.push({
    left: editorLeftIndex < editorRightIndex ? [values[0], values[1]] : [values[2], values[3]],
    right: editorLeftIndex < editorRightIndex ? [values[2], values[3]] : [values[0], values[1]],
    manual: manualPoints[key].length,
  });
  renderEditorPoints();
  setStatus("Manual control point added. Run the optimizer to re-align the panorama.");
  $("editorStatus").textContent = `${manualPoints[key].length} manual point pair${manualPoints[key].length === 1 ? "" : "s"} added for image pair ${a + 1}–${b + 1}. Click another left-image feature to add more.`;
}
$("editorLeftImg").onclick = event => addEditorPoint("left", event);
$("editorRightImg").onclick = event => addEditorPoint("right", event);
$("editorLeftImg").onmousemove = event => moveEditorSight("left", event);
$("editorRightImg").onmousemove = event => moveEditorSight("right", event);
$("editorLeftImg").onmouseenter = event => moveEditorSight("left", event);
$("editorRightImg").onmouseenter = event => moveEditorSight("right", event);
$("editorLeftImg").onmouseleave = () => hideEditorSight("left");
$("editorRightImg").onmouseleave = () => hideEditorSight("right");
[$("editorLeftViewport"), $("editorRightViewport")].forEach(viewport => viewport.addEventListener("wheel", event => {
  if (!event.ctrlKey) return;
  event.preventDefault();
  setEditorZoom(editorZoom * (event.deltaY < 0 ? 1.15 : 0.87));
}, {passive:false}));
$("zoomOut").onclick = () => setEditorZoom(editorZoom * 0.8);
$("zoomIn").onclick = () => setEditorZoom(editorZoom * 1.25);
$("zoomFit").onclick = () => { editorFit = true; fitEditor(); };
$("cropFactor").oninput = updateSensorNote;
$("focalLength").oninput = updateSensorNote;
$("path").oninput = () => { folderSelected = true; };
async function requestFolder() {
  const response = await fetch("/api/choose-folder", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({path: $("path").value})});
  const data = await response.json();
  if (!response.ok || !data.path) {
    setStatus(data.error || "No folder was selected.");
    return "";
  }
  return data.path;
}
$("chooseFolder").onclick = async () => {
  $("chooseFolder").disabled = true;
  setStatus("Opening the native folder chooser…");
  const path = await requestFolder();
  $("chooseFolder").disabled = false;
  if (path) setImageFolder(path);
};
async function loadCurrentFolder() {
  const restoringProject = pendingProject;
  $("loadFolder").disabled = true; clearAlignmentResults();
  $("preview").disabled = true; manualPoints = restoringProject ? (restoringProject.manual_points || {}) : {}; pendingPoint = null; removedSources = new Set(restoringProject ? (restoringProject.excluded_images || []) : []);
  $("sourceStatus").textContent = "Loading images…"; $("sourceImages").innerHTML = '<div class="viewer empty">Reading the image folder…</div>';
  showProgress("Loading images", `Opening ${$("path").value}…`, 0); setStatus(`Loading images from ${$("path").value}…`);
  const response = await fetch("/api/load", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({path: $("path").value})});
  if (!response.ok) { const error = await response.json(); hideProgress(); setStatus(error.error || "Could not load images."); $("loadFolder").disabled = false; return; }
  poll();
};
$("loadFolder").onclick = async () => {
  if (!folderSelected) {
    $("loadFolder").disabled = true;
    setStatus("Opening the folder chooser…");
    const path = await requestFolder();
    if (!path) { $("loadFolder").disabled = false; return; }
    setImageFolder(path);
  }
  loadCurrentFolder();
};
$("assistantTab").onclick = () => { $("assistantTab").classList.add("active"); $("advancedTab").classList.remove("active"); $("assistantPanel").classList.remove("hidden"); $("advancedPanel").classList.remove("visible"); };
$("advancedTab").onclick = () => { $("advancedTab").classList.add("active"); $("assistantTab").classList.remove("active"); $("assistantPanel").classList.add("hidden"); $("advancedPanel").classList.add("visible"); };
updateSensorNote();
async function poll() {
  const r = await fetch("/api/state"); const data = await r.json();
  updateProgress(data);
  if (data.status === "running") { setStatus(data.message); pollTimer = setTimeout(poll, 800); return; }
  if (data.status === "loaded") { renderSources(data); setStatus(data.message); $("loadFolder").disabled = false; return; }
  if (data.status === "aligned") { render(data); setStatus(data.message); $("run").disabled = false; $("preview").disabled = !data.can_preview; $("save").disabled = !data.panorama; $("openViewer").disabled = !data.panorama; return; }
  if (data.status === "done") { render(data); setStatus(data.message); $("run").disabled = false; $("preview").disabled = !data.can_preview; $("save").disabled = !data.panorama; $("openViewer").disabled = !data.panorama; return; }
  if (data.status === "cancelled") { setStatus(data.message); $("loadFolder").disabled = false; $("run").disabled = false; $("preview").disabled = !data.can_preview; $("save").disabled = !data.panorama; $("openViewer").disabled = !data.panorama; return; }
  if (data.status === "error") { setStatus(data.message); $("loadFolder").disabled = false; $("run").disabled = false; $("preview").disabled = !data.can_preview; $("save").disabled = !data.panorama; $("openViewer").disabled = !data.panorama; return; }
  setStatus(data.message || "Ready.");
}
$("run").onclick = async () => {
  const selected = selectedSourceNames();
  if (selected.length < 2) { setStatus("Select at least two images before alignment."); return; }
  $("run").disabled = true; $("preview").disabled = true; reports = []; $("pairList").innerHTML = ""; showProgress("Aligning images", "Starting alignment…", 0); setStatus("Starting alignment…");
  const response = await fetch("/api/run", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({path: $("path").value, excluded_images: sourceEntries.filter(source => removedSources.has(source.name)).map(source => source.name), settings: {lens_model: $("lensModel").value, focal_length_mm: parseFloat($("focalLength").value), crop_factor: parseFloat($("cropFactor").value), surface: $("surface").value, ratio: parseFloat($("ratio").value), ransac_thresh_px: parseFloat($("ransac").value), min_inliers: parseInt($("minInliers").value, 10)}, manual_points: manualPoints})});
  if (!response.ok) { const error = await response.json(); hideProgress(); setStatus(error.error || "Could not start alignment."); $("run").disabled = false; return; }
  poll();
};
$("preview").onclick = async () => {
  if (!needsOptimization) {
    openControlEditor();
    return;
  }
  $("preview").disabled = true; showProgress("Optimizing panorama", "Starting…", 0); setStatus("Running optimizer with the new control points…");
  const response = await fetch("/api/preview", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({manual_points: manualPoints})});
  if (!response.ok) { const error = await response.json(); hideProgress(); setStatus(error.error || "Could not start panorama preview."); $("preview").disabled = false; return; }
  poll();
};
$("openViewer").onclick = async () => {
  $("openViewer").disabled = true; showProgress("Opening panorama viewer", "Starting SphereView…", 10); setStatus("Opening the available panorama in SphereView…");
  const response = await fetch("/api/open-viewer", {method:"POST", headers:{"Content-Type":"application/json"}, body:"{}"});
  const data = await response.json();
  hideProgress();
  setStatus(data.message || data.error || "SphereView could not be opened.");
  $("openViewer").disabled = !response.ok;
};
$("cancelProgress").onclick = async () => {
  $("cancelProgress").disabled = true;
  $("progressDetail").textContent = "Cancelling…";
  setStatus("Cancelling the current operation…");
  await fetch("/api/cancel", {method:"POST", headers:{"Content-Type":"application/json"}, body:"{}"});
};
$("save").onclick = async () => {
  $("save").disabled = true; setStatus("Opening the save dialog…");
  const chooser = await fetch("/api/choose-save-path", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({path: $("savePath").value})});
  const choice = await chooser.json();
  if (!chooser.ok || !choice.path) { setStatus(choice.error || "No save location was selected."); $("save").disabled = false; return; }
  $("savePath").value = choice.path;
  showProgress("Saving panorama", "Writing the equirectangular image…", 0, true); setStatus("Saving the optimized equirectangular image…");
  const response = await fetch("/api/save", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({path: $("savePath").value})});
  const data = await response.json();
  if (!response.ok) { hideProgress(); setStatus(data.error || "Could not save the panorama."); $("save").disabled = false; return; }
  poll();
};
</script>
</body>
</html>"""


def _image_files(image_dir: str) -> List[Path]:
    root = Path(image_dir)
    return sorted(
        (path for path in root.iterdir()
         if path.is_file() and path.suffix.lower() in IMG_EXTS),
        key=lambda path: path.name,
    )


def _set_progress(state: Dict[str, Any], lock: threading.Lock,
                  percent: int, message: str,
                  operation: str = "Working") -> None:
    with lock:
        state.update(status="running", progress=max(0, min(100, int(percent))),
                     message=message, operation=operation)


class _OperationCancelled(Exception):
    pass


def _raise_if_cancelled(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise _OperationCancelled()


def _load_images_with_progress(image_dir: str, state: Dict[str, Any],
                               lock: threading.Lock,
                               excluded_names: set[str] | None = None,
                               progress_start: int = 0,
                               progress_end: int = 100,
                               cancel: threading.Event | None = None
                               ) -> Tuple[List[Path], List[np.ndarray]]:
    files = _image_files(image_dir)
    if excluded_names:
        files = [path for path in files if path.name not in excluded_names]
    if not files:
        raise ValueError(f"No images found in {image_dir!r}")
    images: List[np.ndarray] = []
    for index, path in enumerate(files, 1):
        _raise_if_cancelled(cancel)
        with lock:
            fraction = index / max(len(files), 1)
            progress = progress_start + int((progress_end - progress_start) * fraction)
            state.update(status="running", progress=progress,
                         operation="Loading images",
                         message=f"Loading image {index}/{len(files)}: {path.name}")
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Failed to read {path.name!r}")
        images.append(image)
    _raise_if_cancelled(cancel)
    return files, images


def _save_source_previews(files: List[Path], images: List[np.ndarray],
                          out_dir: Path) -> List[Dict[str, Any]]:
    previews: List[Dict[str, Any]] = []
    for index, (path, image) in enumerate(zip(files, images), 1):
        height, width = image.shape[:2]
        scale = min(1.0, 260.0 / max(height, width))
        thumb = image if scale >= 0.999 else cv2.resize(
            image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        name = f"source_{index}.jpg"
        target = out_dir / name
        if not cv2.imwrite(str(target), thumb):
            raise ValueError(f"Could not write preview for {path.name!r}")
        previews.append({
            "index": index,
            "name": path.name,
            "width": width,
            "height": height,
            "thumbnail": name,
        })
    return previews


def _load_job(image_dir: str, state: Dict[str, Any],
              lock: threading.Lock, cancel: threading.Event) -> None:
    try:
        image_dir = os.path.abspath(os.path.expanduser(image_dir))
        out_dir = Path("/tmp") / f"panostitch-gui-load-{os.getpid()}-{time.time_ns()}"
        out_dir.mkdir(parents=True, exist_ok=True)
        files, images = _load_images_with_progress(
            image_dir, state, lock, progress_start=0, progress_end=100,
            cancel=cancel)
        source_images = _save_source_previews(files, images, out_dir)
        with lock:
            state.clear()
            state.update(
                status="loaded",
                progress=100,
                message=f"Loaded {len(images)} images from {image_dir}.",
                images=len(images),
                source_images=source_images,
                artifact_dir=str(out_dir),
            )
    except _OperationCancelled:
        with lock:
            state.update(status="cancelled", progress=100,
                         operation="Load cancelled",
                         message="Image loading cancelled.")
    except Exception as exc:
        with lock:
            state.clear()
            state.update(status="error", message=f"Could not load images: {exc}")


def _lowe_matches(bf: cv2.BFMatcher, src: np.ndarray, dst: np.ndarray,
                  ratio: float) -> Tuple[int, List[Tuple[int, int]]]:
    matches = bf.knnMatch(src, dst, k=2)
    good = [(m.queryIdx, m.trainIdx) for m, n in matches
            if m.distance < ratio * n.distance]
    return len(matches), good


def _pair_report(fi: Any, fj: Any, cfg: StitchConfig,
                 manual_points: List[Tuple[float, float, float, float]] | None = None
                 ) -> Tuple[Dict[str, Any], List[Tuple[Tuple[float, float], Tuple[float, float], bool]], np.ndarray | None]:
    bf = cv2.BFMatcher(descriptor_norm(cfg))
    raw_i, fwd = _lowe_matches(bf, fi.descriptors, fj.descriptors, cfg.ratio)
    raw_j, bwd = _lowe_matches(bf, fj.descriptors, fi.descriptors, cfg.ratio)
    backward = dict(bwd)
    mutual = [(qi, ti) for qi, ti in fwd if backward.get(ti) == qi]
    manual = manual_points or []
    if cfg.lens_model == "circular_fisheye":
        pair = match_pair(fi, fj, cfg, manual)
        if pair is None:
            points = [((float(fi.keypoints[q][0]), float(fi.keypoints[q][1])),
                       (float(fj.keypoints[t][0]), float(fj.keypoints[t][1])),
                       False) for q, t in mutual]
            points.extend([((p[0], p[1]), (p[2], p[3]), False)
                           for p in manual])
            return ({
                "i": fi.index, "j": fj.index,
                "keypoints_i": len(fi.keypoints),
                "keypoints_j": len(fj.keypoints), "raw_i": raw_i,
                "raw_j": raw_j, "lowe_i": len(fwd), "lowe_j": len(bwd),
                "mutual": len(mutual), "inliers": 0,
                "manual_points": len(manual), "confidence": 0.0,
                "status": "not verified", "verified": False,
            }, points, None)
        points = [(tuple(map(float, left)), tuple(map(float, right)), True)
                  for left, right in zip(pair.pts_i, pair.pts_j)]
        return ({
            "i": fi.index, "j": fj.index,
            "keypoints_i": len(fi.keypoints), "keypoints_j": len(fj.keypoints),
            "raw_i": raw_i, "raw_j": raw_j, "lowe_i": len(fwd),
            "lowe_j": len(bwd), "mutual": len(mutual),
            "inliers": len(pair.pts_i), "manual_points": len(manual),
            "confidence": pair.confidence, "status": "verified",
            "verified": True,
        }, points, pair.H)
    required = (max(4, min(max(cfg.min_inliers, 4), len(manual)))
                if manual else max(cfg.min_inliers, 4))
    inlier_mask = np.zeros(len(mutual) + len(manual), dtype=bool)
    homography = None
    status = "too few mutual matches"
    confidence = 0.0
    if len(mutual) + len(manual) >= required:
        src = fj.keypoints[[t for _, t in mutual]].astype(np.float64)
        dst = fi.keypoints[[q for q, _ in mutual]].astype(np.float64)
        if manual:
            manual_arr = np.asarray(manual, dtype=np.float64).reshape(-1, 4)
            dst = np.vstack([dst, manual_arr[:, 0:2]])
            src = np.vstack([src, manual_arr[:, 2:4]])
        homography, mask = cv2.findHomography(
            src, dst, cv2.RANSAC, cfg.ransac_thresh_px,
            maxIters=2000, confidence=0.999)
        if mask is not None:
            inlier_mask = mask.ravel().astype(bool)
            n_in = int(inlier_mask.sum())
            confidence = n_in / (8.0 + 0.3 * (len(mutual) + len(manual)))
            manual_inliers = int(inlier_mask[len(mutual):].sum()) if manual else 0
            manual_override = manual_inliers >= cfg.manual_min_inliers
            if n_in < cfg.min_inliers and not manual_override:
                status = "too few RANSAC inliers"
            elif confidence < cfg.min_confidence and not manual_override:
                status = "confidence below threshold"
            else:
                status = "verified"
        else:
            status = "RANSAC failed"
    points = [((float(fi.keypoints[q][0]), float(fi.keypoints[q][1])),
               (float(fj.keypoints[t][0]), float(fj.keypoints[t][1])),
               bool(inlier_mask[k])) for k, (q, t) in enumerate(mutual)]
    points.extend([((p[0], p[1]), (p[2], p[3]),
                    bool(inlier_mask[len(mutual) + k]))
                   for k, p in enumerate(manual)])
    return ({
        "i": fi.index, "j": fj.index, "keypoints_i": len(fi.keypoints),
        "keypoints_j": len(fj.keypoints), "raw_i": raw_i, "raw_j": raw_j,
        "lowe_i": len(fwd), "lowe_j": len(bwd), "mutual": len(mutual),
        "inliers": int(inlier_mask.sum()), "manual_points": len(manual),
        "confidence": confidence,
        "status": status, "verified": status == "verified",
    }, points, homography)


def _save_overlay(images: List[np.ndarray], report: Dict[str, Any],
                  points: List[Tuple[Tuple[float, float], Tuple[float, float], bool]],
                  path: Path) -> None:
    left, right = images[report["i"]], images[report["j"]]
    max_height, max_width = 900, 1800
    scale = min(1.0, max_height / max(left.shape[0], right.shape[0]),
                max_width / (left.shape[1] + right.shape[1]))
    if scale < 1:
        left = cv2.resize(left, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_AREA)
        right = cv2.resize(right, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_AREA)
    canvas = np.zeros((max(left.shape[0], right.shape[0]),
                      left.shape[1] + right.shape[1], 3), dtype=np.uint8)
    canvas[:left.shape[0], :left.shape[1]] = left
    canvas[:right.shape[0], left.shape[1]:] = right
    report["overlay_scale"] = scale
    report["overlay_left_width"] = left.shape[1]
    cv2.putText(canvas, f"{report['i'] + 1} -> {report['j'] + 1}",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    chosen = np.arange(len(points))
    if len(chosen) > 160:
        chosen = np.linspace(0, len(points) - 1, 160).astype(int)
    for idx in chosen:
        (x1, y1), (x2, y2), inlier = points[int(idx)]
        p = (int(round(x1 * scale)), int(round(y1 * scale)))
        q = (int(round(x2 * scale + left.shape[1])), int(round(y2 * scale)))
        color = (50, 220, 80) if inlier else (50, 70, 235)
        cv2.line(canvas, p, q, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, p, 3, color, -1)
        cv2.circle(canvas, q, 3, color, -1)
    cv2.imwrite(str(path), canvas)


def _save_control_points(images: List[np.ndarray], report: Dict[str, Any],
                         points: List[Tuple[Tuple[float, float], Tuple[float, float], bool]],
                         path: Path) -> None:
    left, right = images[report["i"]], images[report["j"]]
    max_height, max_width = 900, 1800
    scale = min(1.0, max_height / max(left.shape[0], right.shape[0]),
                max_width / (left.shape[1] + right.shape[1]))
    if scale < 1:
        left = cv2.resize(left, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_AREA)
        right = cv2.resize(right, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_AREA)
    left_width = left.shape[1]
    canvas = np.zeros((max(left.shape[0], right.shape[0]),
                      left_width + right.shape[1], 3), dtype=np.uint8)
    canvas[:left.shape[0], :left_width] = left
    canvas[:right.shape[0], left_width:] = right
    report["control_scale"] = scale
    report["control_left_width"] = left_width
    display_points = [(point, index) for index, point in enumerate(points)
                      if point[2]]
    if not display_points:
        display_points = [(point, index) for index, point in enumerate(points)]
    if len(display_points) > 80:
        selected = np.linspace(0, len(display_points) - 1, 80).astype(int)
        display_points = [display_points[int(index)] for index in selected]
    palette = [(40, 220, 80), (255, 190, 40), (210, 80, 220),
               (40, 190, 235), (235, 120, 50)]
    for number, (point, _) in enumerate(display_points, 1):
        (x1, y1), (x2, y2), _ = point
        color = palette[(number - 1) % len(palette)]
        p = (int(round(x1 * scale)), int(round(y1 * scale)))
        q = (int(round(x2 * scale + left_width)), int(round(y2 * scale)))
        for x, y in (p, q):
            cv2.drawMarker(canvas, (x, y), (255, 255, 255),
                           cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
            label = str(number)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                          0.42, 1)
            x0, y0 = x + 5, y - 5
            cv2.rectangle(canvas, (x0 - 2, y0 - th - 2),
                          (x0 + tw + 2, y0 + 2), color, -1)
            cv2.putText(canvas, label, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (10, 10, 10), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{report['i'] + 1} -> {report['j'] + 1} | numbered control points",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas)


def _save_control_point_views(
        images: List[np.ndarray], report: Dict[str, Any],
        points: List[Tuple[Tuple[float, float], Tuple[float, float], bool]],
        out_dir: Path) -> None:
    display_points = [point for point in points if point[2]]
    if not display_points:
        display_points = list(points)
    if len(display_points) > 80:
        selected = np.linspace(0, len(display_points) - 1, 80).astype(int)
        display_points = [display_points[int(index)] for index in selected]

    palette = [(40, 220, 80), (255, 190, 40), (210, 80, 220),
               (40, 190, 235), (235, 120, 50)]
    for side, image_index in (("left", report["i"]), ("right", report["j"])):
        view = images[image_index].copy()
        h, w = view.shape[:2]
        marker_size = max(18, int(min(w, h) / 90))
        font_scale = max(0.55, min(1.25, min(w, h) / 2200.0))
        thickness = max(1, int(round(font_scale * 1.5)))
        for number, point in enumerate(display_points, 1):
            x, y = point[0 if side == "left" else 1]
            px, py = int(round(x)), int(round(y))
            color = palette[(number - 1) % len(palette)]
            cv2.drawMarker(view, (px, py), (255, 255, 255),
                           cv2.MARKER_CROSS, marker_size, thickness,
                           cv2.LINE_AA)
            label = str(number)
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            x0 = min(max(2, px + marker_size // 2), max(2, w - tw - 6))
            y0 = min(max(th + 5, py - marker_size // 2), max(th + 5, h - 4))
            cv2.rectangle(view, (x0 - 3, y0 - th - 4),
                          (x0 + tw + 3, y0 + 3), color, -1)
            cv2.putText(view, label, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, (10, 10, 10), thickness, cv2.LINE_AA)
        cv2.putText(view, f"Image {image_index + 1} | numbered control points",
                    (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (255, 255, 255), 2, cv2.LINE_AA)
        name = f"control_{side}_{report['i'] + 1}_{report['j'] + 1}.jpg"
        if not cv2.imwrite(str(out_dir / name), view,
                           [cv2.IMWRITE_JPEG_QUALITY, 92]):
            raise ValueError(f"Could not write {side} control-point view")
        report[f"control_{side}"] = name


def _save_warp_preview(images: List[np.ndarray], report: Dict[str, Any],
                       homography: np.ndarray | None, path: Path) -> None:
    left, right = images[report["i"]], images[report["j"]]
    height, width = left.shape[:2]
    if homography is None:
        preview = left.copy()
        cv2.putText(preview, "No homography available for this pair",
                    (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (40, 60, 235), 2, cv2.LINE_AA)
    else:
        warped = cv2.warpPerspective(right, homography, (width, height))
        valid = cv2.warpPerspective(
            np.full(right.shape[:2], 255, dtype=np.uint8),
            homography, (width, height)) > 0
        preview = left.copy()
        blended = cv2.addWeighted(left, 0.5, warped, 0.5, 0)
        preview[valid] = blended[valid]
        cv2.putText(preview, "left image + warped right image",
                    (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (50, 220, 80), 2, cv2.LINE_AA)
    cv2.putText(preview, f"{report['i'] + 1} -> {report['j'] + 1} | {report['status']}",
                (24, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), preview)


def _number(settings: Dict[str, Any], name: str, default: float) -> float:
    try:
        value = float(settings.get(name, default))
    except (TypeError, ValueError):
        return default
    return value if np.isfinite(value) else default


def _build_config(settings: Dict[str, Any], out_dir: Path) -> StitchConfig:
    crop_factor = max(_number(settings, "crop_factor", 1.5), 0.1)
    focal_length_mm = max(_number(settings, "focal_length_mm", 7.5), 0.1)
    return StitchConfig(
        # Keep feature detection and seam analysis bounded, while composing and
        # saving at the full resolution of the selected source images.
        max_features=1800,
        work_megapix=0.30,
        ba_max_iters=8,
        compose_megapix=-1.0,
        seam_megapix=0.05,
        blend_bands=4,
        save_diagnostics=False,
        lens_model=str(settings.get("lens_model", "circular_fisheye")),
        lens_focal_mm=focal_length_mm,
        crop_factor=crop_factor,
        sensor_width_mm=36.0 / crop_factor,
        surface=str(settings.get("surface", "spherical")),
        ratio=min(max(_number(settings, "ratio", 0.75), 0.5), 0.99),
        ransac_thresh_px=max(_number(settings, "ransac_thresh_px", 3.0), 0.5),
        min_inliers=max(int(_number(settings, "min_inliers", 30)), 4),
        diag_dir=str(out_dir / "diag"),
    ).validate()


def _open_in_sphereview(path: Path) -> str:
    executable = shutil.which("flatpak")
    if not executable:
        return " SphereView requires Flatpak, but Flatpak is not on PATH."
    path = path.resolve()
    command = [executable, "run", "--filesystem=/tmp:ro"]
    home = Path.home().resolve()
    try:
        path.relative_to(home)
    except ValueError:
        pass
    else:
        command.append(f"--filesystem={path.parent}:ro")
    command.extend(["io.github.dynobo.sphereview", str(path)])
    try:
        subprocess.Popen(
            command,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError as exc:
        return f" Could not open SphereView: {exc}."
    return " Opened in SphereView."


def _choose_folder(initial_path: str = "") -> Tuple[str | None, str | None]:
    """Open a native folder chooser when one is available on the desktop."""
    initial = Path(os.path.expanduser(initial_path))
    initial_arg = f"--filename={initial}{os.sep}" if initial.is_dir() else None
    choices = (
        ("zenity", ["--file-selection", "--directory",
                    "--title=Choose image folder", "--modal",
                    "--width=900", "--height=600"]),
        ("kdialog", ["--getexistingdirectory", str(initial if initial.is_dir() else Path.home()),
                      "Choose image folder"]),
        ("yad", ["--file-selection", "--directory",
                  "--title=Choose image folder", "--center"]),
    )
    for executable_name, arguments in choices:
        executable = shutil.which(executable_name)
        if not executable:
            continue
        try:
            command = [executable, *arguments]
            if initial_arg and executable_name in ("zenity", "yad"):
                command.append(initial_arg)
            result = subprocess.run(
                command, check=False, capture_output=True,
                text=True, timeout=120,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return None, f"Folder chooser failed: {exc}"
        if result.returncode == 0:
            selected = result.stdout.strip()
            if selected:
                return selected, None
            return None, "No folder was selected."
        return None, "No folder was selected."
    return None, "No native folder chooser was found. Paste the path or drag the folder here."


def _choose_save_path(initial_path: str = "") -> Tuple[str | None, str | None]:
    """Open a visible native save dialog and return the chosen file path."""
    initial = Path(os.path.expanduser(initial_path))
    if not initial.is_absolute():
        initial = Path.cwd() / initial
    if not initial.suffix:
        initial = initial.with_suffix(".jpg")
    initial_arg = f"--filename={initial}" if initial.parent.is_dir() else None
    choices = (
        ("zenity", ["--file-selection", "--save", "--confirm-overwrite",
                    "--title=Save panorama", "--modal",
                    "--width=900", "--height=600"]),
        ("kdialog", ["--getsavefilename", str(initial), "Save panorama"]),
        ("yad", ["--file-selection", "--save", "--confirm-overwrite",
                  "--title=Save panorama", "--center"]),
    )
    for executable_name, arguments in choices:
        executable = shutil.which(executable_name)
        if not executable:
            continue
        try:
            command = [executable, *arguments]
            if initial_arg and executable_name in ("zenity", "yad"):
                command.append(initial_arg)
            result = subprocess.run(
                command, check=False, capture_output=True,
                text=True, timeout=120,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return None, f"Save dialog failed: {exc}"
        if result.returncode == 0:
            selected = result.stdout.strip()
            if selected:
                return selected, None
            return None, "No save location was selected."
        return None, "No save location was selected."
    return None, "No native save dialog was found. Enter a save path manually."


def _choose_project_path(initial_path: str = "", save: bool = False) -> Tuple[str | None, str | None]:
    """Open a native chooser for a Panostitch project file."""
    initial = Path(os.path.expanduser(initial_path))
    if not initial.is_absolute():
        initial = Path.cwd() / initial
    if save:
        if initial.is_dir() or not initial.suffix:
            initial = initial / "panostitch-project.panostitch.json" if initial.is_dir() else initial.with_suffix(".panostitch.json")
        initial_arg = f"--filename={initial}" if initial.parent.is_dir() else None
    else:
        initial_arg = f"--filename={initial}" if initial.is_file() else None
    title = "Save Panostitch project" if save else "Open Panostitch project"
    choices = (
        ("zenity", ["--file-selection", "--title=" + title, "--modal",
                    "--width=900", "--height=600",
                    "--file-filter=Panostitch project | *.panostitch.json"]
         + (["--save", "--confirm-overwrite"] if save else [])),
        ("kdialog", (["--getsavefilename", str(initial), title]
                      if save else ["--getopenfilename", str(initial.parent), title])),
        ("yad", ["--file-selection", "--title=" + title, "--center",
                 "--file-filter=Panostitch project | *.panostitch.json"]
         + (["--save", "--confirm-overwrite"] if save else [])),
    )
    for executable_name, arguments in choices:
        executable = shutil.which(executable_name)
        if not executable:
            continue
        try:
            command = [executable, *arguments]
            if initial_arg and executable_name in ("zenity", "yad"):
                command.append(initial_arg)
            result = subprocess.run(
                command, check=False, capture_output=True,
                text=True, timeout=120,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return None, f"Project chooser failed: {exc}"
        if result.returncode == 0:
            selected = result.stdout.strip()
            if selected:
                return selected, None
            return None, "No project file was selected."
        return None, "No project file was selected."
    return None, "No native project chooser was found."


def _project_file_path(value: str) -> Path:
    target = Path(os.path.expanduser(value.strip()))
    if not target.is_absolute():
        target = Path.cwd() / target
    if target.suffix.lower() not in (".json", ".panostitch"):
        target = target.with_name(target.name + ".panostitch.json")
    return target


def _read_project_file(path: str) -> Dict[str, Any]:
    target = Path(os.path.expanduser(path)).resolve()
    if not target.is_file():
        raise ValueError(f"Project file does not exist: {target}")
    with target.open("r", encoding="utf-8") as handle:
        project = json.load(handle)
    if not isinstance(project, dict) or project.get("format") != "panostitch-project":
        raise ValueError("This is not a Panostitch project file.")
    if int(project.get("version", 0)) != 1:
        raise ValueError("This Panostitch project version is not supported.")
    project.setdefault("image_folder", "")
    project.setdefault("excluded_images", [])
    project.setdefault("settings", {})
    project.setdefault("manual_points", {})
    project.setdefault("save_path", "")
    return project


def _write_project_file(path: str, project: Dict[str, Any]) -> Path:
    target = _project_file_path(path)
    if not target.parent.is_dir():
        raise ValueError("The project folder does not exist.")
    payload = dict(project)
    payload.update(format="panostitch-project", version=1)
    temporary = target.with_name(
        f".{target.name}.tmp-{os.getpid()}-{threading.get_ident()}"
    )
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return target


def _normalize_manual_points(manual_points: Dict[str, Any]
                             ) -> Dict[Tuple[int, int], List[Tuple[float, float, float, float]]]:
    normalized: Dict[Tuple[int, int], List[Tuple[float, float, float, float]]] = {}
    for key, values in (manual_points or {}).items():
        try:
            a, b = (int(v) for v in str(key).split("-", 1))
        except (TypeError, ValueError):
            continue
        clean: List[Tuple[float, float, float, float]] = []
        for value in values or []:
            try:
                point = tuple(float(v) for v in value)
            except (TypeError, ValueError):
                continue
            if len(point) == 4:
                clean.append(point)
        if clean:
            normalized[(a, b)] = clean
    return normalized


def _editor_control_payload(
        points: List[Tuple[Tuple[float, float], Tuple[float, float], bool]],
        manual_count: int = 0) -> List[Dict[str, Any]]:
    """Return the numbered correspondences needed by the browser editor."""
    entries = [(index, point) for index, point in enumerate(points) if point[2]]
    if not entries:
        entries = list(enumerate(points))
    manual_entries = list(enumerate(points))[-manual_count:] if manual_count else []
    chosen_indices = {index for index, _ in entries}
    for index, point in manual_entries:
        if index not in chosen_indices:
            entries.append((index, point))
            chosen_indices.add(index)
    if len(entries) > 80:
        mandatory = [(index, point) for index, point in entries
                     if index in {item[0] for item in manual_entries}]
        optional = [(index, point) for index, point in entries
                    if index not in {item[0] for item in mandatory}]
        slots = max(0, 80 - len(mandatory))
        if len(optional) > slots:
            keep = np.linspace(0, len(optional) - 1, slots).astype(int)
            optional = [optional[int(index)] for index in keep]
        entries = optional + mandatory
    payload: List[Dict[str, Any]] = []
    for _, ((left, right, inlier)) in entries:
        payload.append({
            "left": [float(left[0]), float(left[1])],
            "right": [float(right[0]), float(right[1])],
            "inlier": bool(inlier),
        })
    return payload


def _run_job(image_dir: str, settings: Dict[str, Any],
             manual_points: Dict[str, Any],
             excluded_images: List[str],
             state: Dict[str, Any], lock: threading.Lock,
             cancel: threading.Event) -> None:
    try:
        image_dir = os.path.abspath(os.path.expanduser(image_dir))
        stamp = time.strftime("%Y%m%d-%H%M%S")
        out_dir = Path("/tmp") / f"panostitch-gui-{stamp}-{os.getpid()}"
        out_dir.mkdir(parents=True, exist_ok=True)
        files, images = _load_images_with_progress(
            image_dir, state, lock, set(excluded_images or []),
            progress_start=0, progress_end=12, cancel=cancel)
        _raise_if_cancelled(cancel)
        source_images = _save_source_previews(files, images, out_dir)
        cfg = _build_config(settings, out_dir)
        normalized_manual = _normalize_manual_points(manual_points)
        _set_progress(state, lock, 14,
                      f"Loaded {len(images)} images. Detecting features…",
                      "Aligning images")
        def detect_progress(done: int, total: int) -> None:
            _raise_if_cancelled(cancel)
            _set_progress(
                state, lock, 14 + int(16 * done / max(total, 1)),
                f"Detecting features ({done}/{total})", "Aligning images")

        features = detect_features(images, cfg, detect_progress)
        reports: List[Dict[str, Any]] = []
        combinations = list(itertools.combinations(range(len(features)), 2))
        for pair_number, (a, b) in enumerate(combinations, 1):
            _raise_if_cancelled(cancel)
            _set_progress(
                state, lock, 30 + int(25 * (pair_number - 1) / max(len(combinations), 1)),
                f"Matching image pair {a + 1} → {b + 1} ({pair_number}/{len(combinations)})",
                "Aligning images")
            report, points, homography = _pair_report(
                features[a], features[b], cfg,
                normalized_manual.get((a, b), []))
            report["overlay"] = f"pair_{a + 1}_{b + 1}.jpg"
            report["control"] = f"control_{a + 1}_{b + 1}.jpg"
            report["warp"] = f"warp_{a + 1}_{b + 1}.jpg"
            report["control_points"] = _editor_control_payload(
                points, len(normalized_manual.get((a, b), [])))
            _save_overlay(images, report, points, out_dir / report["overlay"])
            _save_control_points(images, report, points, out_dir / report["control"])
            _save_control_point_views(images, report, points, out_dir)
            _save_warp_preview(images, report, homography, out_dir / report["warp"])
            reports.append(report)
        _raise_if_cancelled(cancel)
        verified = sum(1 for r in reports if r["verified"])
        best = max((r["inliers"] for r in reports), default=0)
        message = f"Inspected {len(images)} images and {len(reports)} pairs; {verified} verified."
        initial_panorama = None
        initial_message = " Initial panorama unavailable until the overlap graph has enough connected pairs."
        _set_progress(state, lock, 57,
                      message + " Building the initial alignment panorama…",
                      "Building initial panorama")
        try:
            initial_cfg = copy.copy(cfg)
            initial_cfg.min_inliers = min(cfg.min_inliers, 6)
            initial_cfg.min_confidence = 0.0
            # The initial panorama is for fast visual inspection. For the
            # current 3376-pixel-wide sources, this is roughly a 3700-pixel
            # panorama width, close to the user's PTGui preview size.
            initial_cfg.compose_megapix = 1.5
            def initial_progress(percent: int, detail: str) -> None:
                _raise_if_cancelled(cancel)
                _set_progress(
                    state, lock, 57 + int(42 * percent / 100),
                    detail, "Building initial panorama")

            initial_result = PanoStitcher(initial_cfg).stitch(
                images, normalized_manual, optimize=False,
                progress=initial_progress)
            _raise_if_cancelled(cancel)
            initial_panorama = "initial_panorama.jpg"
            if not cv2.imwrite(
                    str(out_dir / initial_panorama), initial_result.panorama,
                    [cv2.IMWRITE_JPEG_QUALITY, 100]):
                initial_panorama = None
            else:
                initial_message = " Initial panorama ready for inspection."
        except _OperationCancelled:
            raise
        except Exception as exc:
            initial_message = f" Initial panorama unavailable: {exc}"
        with lock:
            state.clear()
            state.update(status="aligned", progress=100,
                         operation="Alignment complete",
                         message=message + initial_message + " Review the pairs, then preview the panorama.",
                         images=len(images),
                         verified=verified, best_inliers=best, pairs=reports,
                         panorama=initial_panorama, panorama_stage="initial",
                         can_preview=True, artifact_dir=str(out_dir),
                         source_images=source_images,
                         manual_points=manual_points,
                         run_spec={"image_dir": image_dir,
                                   "settings": settings,
                                   "manual_points": manual_points,
                                   "excluded_images": excluded_images},
                         lens={"model": cfg.lens_model,
                               "focal_length_mm": cfg.lens_focal_mm,
                               "equivalent_focal_length_mm": cfg.lens_focal_mm * cfg.crop_factor,
                               "crop_factor": cfg.crop_factor,
                               "sensor_width_mm": cfg.sensor_width_mm})
    except _OperationCancelled:
        with lock:
            state.clear()
            state.update(status="cancelled", progress=100,
                         operation="Alignment cancelled",
                         message="Alignment cancelled.")
    except Exception as exc:
        with lock:
            state.clear()
            state.update(status="error", progress=100,
                         message=f"Could not run test: {exc}")


def _preview_job(state: Dict[str, Any], lock: threading.Lock,
                 updated_manual_points: Dict[str, Any] | None = None,
                 cancel: threading.Event | None = None) -> None:
    try:
        with lock:
            spec = dict(state.get("run_spec") or {})
            artifact_dir = state.get("artifact_dir")
        if not spec or not artifact_dir:
            raise ValueError("Align images before creating a panorama preview")
        image_dir = str(spec["image_dir"])
        settings = dict(spec.get("settings") or {})
        manual_points = (dict(updated_manual_points)
                         if updated_manual_points is not None
                         else dict(spec.get("manual_points") or {}))
        excluded_images = list(spec.get("excluded_images") or [])
        out_dir = Path(artifact_dir)
        spec["manual_points"] = manual_points
        _set_progress(state, lock, 2,
                      "Loading the selected images for panorama preview…",
                      "Building panorama preview")
        with lock:
            state.update(run_spec=spec, manual_points=manual_points)
        files, images = _load_images_with_progress(
            image_dir, state, lock, set(excluded_images),
            progress_start=2, progress_end=10, cancel=cancel)
        cfg = _build_config(settings, out_dir)
        # This button is for interactive inspection. Match the sharp,
        # responsive initial panorama; reserve full-resolution composition
        # for an explicit export path rather than blocking the GUI here.
        cfg.compose_megapix = 1.5
        normalized_manual = _normalize_manual_points(manual_points)
        _set_progress(state, lock, 12,
                      "Running optimizer and building panorama preview…",
                      "Building panorama preview")
        def preview_progress(percent: int, detail: str) -> None:
            _raise_if_cancelled(cancel)
            _set_progress(
                state, lock, 12 + int(84 * percent / 100),
                detail, "Building panorama preview")

        result = PanoStitcher(cfg).stitch(
            images, normalized_manual, progress=preview_progress)
        _raise_if_cancelled(cancel)
        panorama = "panorama.jpg"
        _set_progress(state, lock, 98, "Writing the preview image…",
                      "Building panorama preview")
        if not cv2.imwrite(str(out_dir / panorama), result.panorama,
                           [cv2.IMWRITE_JPEG_QUALITY, 100]):
            raise ValueError("Could not write panorama preview")
        viewer_message = _open_in_sphereview(out_dir / panorama)
        report = result.ba_report
        message = ("Panorama preview completed. Optimizer RMS: "
                   f"{report.rms_before:.2f}px → {report.rms_after:.2f}px."
                   + viewer_message)
        with lock:
            state.update(status="done", progress=100,
                         operation="Preview complete", message=message, panorama=panorama,
                         panorama_stage="optimized", can_preview=True, run_spec=spec,
                         manual_points=manual_points,
                         optimizer={"rms_before": report.rms_before,
                                    "rms_after": report.rms_after,
                                    "iterations": report.iterations,
                                    "converged": report.converged})
    except _OperationCancelled:
        with lock:
            state.update(status="cancelled", progress=100,
                         operation="Preview cancelled",
                         message="Panorama preview cancelled. The previous panorama remains available.",
                         can_preview=True)
    except Exception as exc:
        with lock:
            state.update(status="error", progress=100,
                         message=f"Could not create preview: {exc}",
                         can_preview=True)


class _SaveCancelled(Exception):
    pass


def _save_job(target: Path, source: Path, state: Dict[str, Any],
              lock: threading.Lock, cancel: threading.Event) -> None:
    temporary: Path | None = None
    try:
        if cancel.is_set():
            raise _SaveCancelled()
        _set_progress(state, lock, 10, "Reading the optimized panorama…",
                      "Saving panorama")
        temporary = target.with_name(
            f".{target.stem}.panostitch-{os.getpid()}-{threading.get_ident()}"
            f"{target.suffix}"
        )
        same_jpeg = (source.suffix.lower() in (".jpg", ".jpeg")
                     and target.suffix.lower() in (".jpg", ".jpeg"))
        if same_jpeg:
            _set_progress(state, lock, 45, "Copying the full-resolution JPEG…",
                          "Saving panorama")
            shutil.copyfile(source, temporary)
        else:
            image = cv2.imread(str(source), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Could not read the optimized panorama")
            if cancel.is_set():
                raise _SaveCancelled()
            _set_progress(state, lock, 45, "Encoding the selected output format…",
                          "Saving panorama")
            suffix = target.suffix.lower()
            params = []
            if suffix in (".jpg", ".jpeg"):
                params = [cv2.IMWRITE_JPEG_QUALITY, 100]
            elif suffix == ".webp":
                params = [cv2.IMWRITE_WEBP_QUALITY, 100]
            if not cv2.imwrite(str(temporary), image, params):
                raise ValueError("Could not write the equirectangular image")
        if cancel.is_set():
            raise _SaveCancelled()
        _set_progress(state, lock, 90, "Finalizing the saved file…",
                      "Saving panorama")
        os.replace(temporary, target)
        temporary = None
        message = f"Saved equirectangular panorama to {target}."
        with lock:
            state.update(status="done", progress=100,
                         operation="Save complete", message=message,
                         saved_path=str(target))
    except _SaveCancelled:
        with lock:
            state.update(status="cancelled", progress=100,
                         operation="Save cancelled",
                         message="Panorama save cancelled; no incomplete file was kept.")
    except Exception as exc:
        with lock:
            state.update(status="error", progress=100,
                         operation="Save failed",
                         message=f"Could not save the panorama: {exc}")
    finally:
        if temporary is not None:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass


def launch(host: str = "127.0.0.1", port: int = 8765,
           initial_path: str = "", open_browser: bool = True) -> None:
    # Keep interactive alignment from monopolizing the desktop CPU.
    cv2.setNumThreads(2)
    state: Dict[str, Any] = {"status": "idle", "message": "Ready."}
    lock = threading.Lock()
    cancel_event = threading.Event()
    page = HTML.replace(
        "__INITIAL_PATH__",
        json.dumps(initial_path or "/home/des/Downloads/Sample Pano /6 panos"),
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/":
                self._send(page.encode(), "text/html; charset=utf-8")
                return
            if parsed.path == "/api/state":
                with lock:
                    body = json.dumps({k: v for k, v in state.items()
                                       if k != "artifact_dir"}).encode()
                self._send(body, "application/json")
                return
            if parsed.path.startswith("/artifact/"):
                name = urllib.parse.unquote(parsed.path[len("/artifact/"):])
                with lock:
                    root = state.get("artifact_dir")
                if not root or Path(name).name != name:
                    self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
                    return
                target = Path(root) / name
                if not target.is_file():
                    self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
                    return
                self._send(target.read_bytes(), mimetypes.guess_type(name)[0] or "application/octet-stream")
                return
            self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            endpoint = urllib.parse.urlparse(self.path).path
            if endpoint not in ("/api/load", "/api/run", "/api/preview",
                                "/api/open-viewer", "/api/save",
                                "/api/choose-folder", "/api/choose-save-path",
                                "/api/choose-project-path", "/api/open-project",
                                "/api/save-project", "/api/new-project",
                                "/api/cancel", "/api/cancel-save"):
                self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            if endpoint == "/api/choose-folder":
                selected, error = _choose_folder(str(payload.get("path", "")))
                if not selected:
                    self._send(json.dumps({"error": error or "No folder was selected."}).encode(),
                               "application/json", 400)
                    return
                self._send(json.dumps({"path": selected}).encode(),
                           "application/json")
                return
            if endpoint == "/api/choose-save-path":
                selected, error = _choose_save_path(str(payload.get("path", "")))
                if not selected:
                    self._send(json.dumps({"error": error or "No save location was selected."}).encode(),
                               "application/json", 400)
                    return
                self._send(json.dumps({"path": selected}).encode(),
                           "application/json")
                return
            if endpoint == "/api/choose-project-path":
                mode = str(payload.get("mode", "open"))
                selected, error = _choose_project_path(
                    str(payload.get("path", "")), save=mode == "save")
                if not selected:
                    self._send(json.dumps({"error": error or "No project file was selected."}).encode(),
                               "application/json", 400)
                    return
                self._send(json.dumps({"path": selected}).encode(),
                           "application/json")
                return
            if endpoint == "/api/open-project":
                try:
                    project = _read_project_file(str(payload.get("path", "")))
                except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    self._send(json.dumps({"error": f"Could not open project: {exc}"}).encode(),
                               "application/json", 400)
                    return
                self._send(json.dumps({"project": project}).encode(),
                           "application/json")
                return
            if endpoint == "/api/save-project":
                try:
                    project = payload.get("project")
                    if not isinstance(project, dict):
                        raise ValueError("No project data was provided.")
                    target = _write_project_file(str(payload.get("path", "")), project)
                except (OSError, TypeError, ValueError) as exc:
                    self._send(json.dumps({"error": f"Could not save project: {exc}"}).encode(),
                               "application/json", 400)
                    return
                self._send(json.dumps({"ok": True, "path": str(target)}).encode(),
                           "application/json")
                return
            if endpoint == "/api/new-project":
                with lock:
                    if state.get("status") == "running":
                        self._send(json.dumps({"error": "Finish or cancel the current operation first."}).encode(),
                                   "application/json", 409)
                        return
                    state.clear()
                    state.update(status="idle", message="New project ready.")
                cancel_event.clear()
                self._send(b'{"ok":true}', "application/json")
                return
            if endpoint in ("/api/cancel", "/api/cancel-save"):
                with lock:
                    active = state.get("status") == "running"
                if active:
                    cancel_event.set()
                    with lock:
                        state.update(message="Cancellation requested; finishing the current image warp…")
                self._send(b'{"ok":true}', "application/json")
                return
            if endpoint == "/api/open-viewer":
                with lock:
                    source_root = state.get("artifact_dir")
                    panorama = state.get("panorama")
                    panorama_stage = state.get("panorama_stage")
                if panorama_stage not in ("initial", "optimized") or not source_root or not panorama:
                    self._send(json.dumps({"error": "Create a panorama before opening SphereView."}).encode(),
                               "application/json", 400)
                    return
                message = _open_in_sphereview(Path(source_root) / panorama)
                self._send(json.dumps({"ok": True, "message": message.strip()}).encode(),
                           "application/json")
                return
            if endpoint == "/api/save":
                output_path = str(payload.get("path", "")).strip()
                with lock:
                    source_root = state.get("artifact_dir")
                    panorama = state.get("panorama")
                    panorama_stage = state.get("panorama_stage")
                if panorama_stage not in ("initial", "optimized") or not source_root or not panorama:
                    self._send(json.dumps({"error": "Create a panorama before saving it."}).encode(),
                               "application/json", 400)
                    return
                if not output_path:
                    self._send(json.dumps({"error": "Enter a save path."}).encode(),
                               "application/json", 400)
                    return
                target = Path(os.path.expanduser(output_path))
                if not target.is_absolute():
                    target = Path.cwd() / target
                if not target.suffix:
                    target = target.with_suffix(".jpg")
                if not target.parent.is_dir():
                    self._send(json.dumps({"error": "The save folder does not exist."}).encode(),
                               "application/json", 400)
                    return
                source = Path(source_root) / panorama
                cancel_event.clear()
                with lock:
                    state.update(status="running", progress=0,
                                 operation="Saving panorama",
                                 message="Preparing the panorama download…")
                threading.Thread(target=_save_job,
                                 args=(target, source, state, lock, cancel_event), daemon=True).start()
                self._send(b'{"ok":true}',
                           "application/json")
                return
            if endpoint == "/api/preview":
                with lock:
                    ready = bool(state.get("can_preview"))
                if not ready:
                    self._send(json.dumps({"error": "Align images before creating a preview."}).encode(),
                               "application/json", 400)
                    return
                with lock:
                    state.update(status="running", progress=0,
                                 operation="Building panorama preview",
                                 message="Starting panorama preview…")
                cancel_event.clear()
                updated_manual_points = payload.get("manual_points")
                threading.Thread(target=_preview_job,
                                 args=(state, lock, updated_manual_points, cancel_event),
                                 daemon=True).start()
                self._send(b'{"ok":true}', "application/json")
                return
            image_dir = str(payload.get("path", "")).strip()
            if not image_dir or not Path(image_dir).is_dir():
                self._send(json.dumps({"error": "Image folder does not exist."}).encode(), "application/json", 400)
                return
            if endpoint == "/api/load":
                cancel_event.clear()
                with lock:
                    state.clear()
                    state.update(status="running", progress=0,
                                 operation="Loading images",
                                 message="Opening the image folder…")
                threading.Thread(target=_load_job,
                                 args=(image_dir, state, lock, cancel_event),
                                 daemon=True).start()
                self._send(b'{"ok":true}', "application/json")
                return
            settings = payload.get("settings") or {}
            manual_points = payload.get("manual_points") or {}
            excluded_images = [str(name) for name in (payload.get("excluded_images") or [])]
            cancel_event.clear()
            with lock:
                state.clear()
                state.update(status="running", progress=0,
                             operation="Aligning images", message="Starting…")
            threading.Thread(target=_run_job,
                             args=(image_dir, settings, manual_points, excluded_images,
                                   state, lock, cancel_event),
                             daemon=True).start()
            self._send(b'{"ok":true}', "application/json")

    server = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{server.server_port}/"
    print(f"Panostitch GUI: {url}")
    if initial_path:
        print(f"Image folder: {initial_path}")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv: List[str] | None = None) -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Start the Panostitch visual test bench")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--path", default="")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    launch(args.host, args.port, args.path, not args.no_browser)

