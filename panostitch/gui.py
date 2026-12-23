from __future__ import annotations

import base64
import hashlib
import itertools
import dataclasses
import json
import mimetypes
import os
import pickle
import re
import shutil
import tempfile
import subprocess
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Tuple

import cv2
import numpy as np
import copy

from .cli import IMG_EXTS
from . import patches as patch_tools
from . import __version__
from .config import StitchConfig
from .detector import descriptor_norm, detect_features
from .bundle_adjust import bundle_adjust
from .match_graph import build_topology
from .matcher import PairMatch
from .masks import load_mask_files
from .matcher import candidate_pairs, lowe_matches, match_missing_manual_pairs, match_pair
from .stitcher import PanoStitcher, alignment_quality


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Panostitch — 360º image stitching — v__APP_VERSION__</title>
<style>
:root {
  color-scheme: dark;
  /* Palette sampled from the Panostitch app icon: deep teal, lime,
     sky blue, sunset orange and warm white. */
  --bg:#032f32; --panel:#04464a; --line:#0b6a6e;
  --muted:#9cc9c7; --text:#f4fbf8; --good:#a8da15; --bad:#ff7a6b;
  --warn:#fbab47; --accent:#31a2f3;
  --surface:#075458; --surface-2:#06494d; --field:#02292c;
  --deep:#011d1f; --on-good:#08250a;
}
* { box-sizing:border-box; }
/* The hidden attribute must win over a display rule: a flex or grid container
   kept its layout and its padding while "hidden", which made gaps appear from
   nowhere. */
[hidden] { display:none !important; }
body { margin:0; border-top:3px solid var(--good); background:var(--bg); color:var(--text); font:14px system-ui,sans-serif; }
header { padding:18px 24px; border-bottom:1px solid var(--line); background:linear-gradient(180deg,#04565a,#033a3d); }
h1 { margin:0 0 5px; font-size:21px; }
p { color:var(--muted); margin:5px 0; }
.menu-bar { display:flex; gap:2px; margin:-6px -8px 14px; }
.menu { position:relative; }
.save-state { font-size:12px; color:var(--muted); white-space:nowrap; }
.save-state.dirty { color:var(--warn); font-weight:600; }
.app-version { color:var(--good); font-size:12px; font-weight:600;
                padding:4px 8px; border:1px solid var(--line); border-radius:5px;
                margin-right:8px; white-space:nowrap; }
.update-check { cursor:pointer; background:transparent; font:inherit; }
.update-check:hover { background:var(--surface); }
.update-panel { position:fixed; z-index:60; top:74px; right:24px;
                width:min(470px, calc(100vw - 32px)); background:var(--panel);
                border:1px solid var(--line); border-radius:8px; padding:14px 16px;
                box-shadow:0 14px 40px #000a; }
.update-head { display:flex; align-items:center; justify-content:space-between; }
.update-head strong { font-size:15px; }
.update-x { background:transparent; border:0; color:var(--muted); font-size:20px;
            line-height:1; cursor:pointer; padding:0 4px; }
.update-panel p { margin:8px 0; color:var(--text); }
.update-panel code { display:block; margin:8px 0 0; padding:8px;
                     background:var(--field); border:1px solid var(--line);
                     border-radius:6px; font-size:12px; white-space:pre-wrap;
                     word-break:break-all; }
.update-actions { display:flex; gap:8px; margin-top:10px; flex-wrap:wrap; }
.menu > button { color:var(--text); background:transparent; padding:5px 9px; font-weight:500; }
.menu > button:hover { background:var(--surface); }
.dropdown { display:none; position:absolute; z-index:5; min-width:170px; padding:5px;
            background:var(--surface-2); border:1px solid var(--line); border-radius:6px; box-shadow:0 8px 20px #0008; }
.menu:hover .dropdown, .menu:focus-within .dropdown { display:block; }
.dropdown button { display:block; width:100%; text-align:left; color:var(--text);
                   background:transparent; padding:8px 9px; font-weight:500; }
.dropdown button:hover { background:var(--surface); }
dialog { width:min(420px, calc(100vw - 32px)); color:var(--text); background:var(--panel);
         border:1px solid var(--line); border-radius:10px; padding:22px;
         box-shadow:0 14px 44px #000b; }
dialog::backdrop { background:#0009; }
dialog h2 { margin:0 0 10px; }
dialog p { margin:8px 0; }
dialog form { display:flex; flex-direction:column; gap:12px; }
dialog form button { align-self:flex-end; background:var(--surface); color:var(--text); }
.assistant-tabs { display:flex; flex-direction:column; gap:6px; margin-bottom:16px; }
.assistant-tabs button { flex:1; background:var(--surface); color:var(--text); }
.assistant-tabs button.active { background:var(--surface); color:var(--good); }
.step { border-left:3px solid var(--line); padding:0 0 14px 12px; margin:0 0 15px; }
.step-title { font-weight:700; margin-bottom:8px; }
.step-number { display:inline-grid; place-items:center; width:22px; height:22px;
               margin-right:5px; border-radius:50%; background:var(--good); color:var(--on-good); }
/* Hover explanation for a button: the label names the task, this says what
   the task is and, where it matters, that it is the slow one. */
.tip { position:relative; }
.tip:hover::after {
  content: attr(data-tip);
  position:absolute; left:0; top:calc(100% + 10px);
  width:280px; padding:9px 11px; border-radius:8px; pointer-events:none;
  background:var(--deep); color:var(--text); border:1px solid var(--line);
  font-size:12px; line-height:1.45; font-weight:400; text-align:left;
  box-shadow:0 10px 24px #000a; z-index:120; white-space:normal;
}
/* Each numbered step is three aligned columns: number, button, note. */
.recovery-bar {
  display:flex; gap:10px; align-items:center; flex-wrap:wrap;
  margin:0 0 14px; padding:10px 12px; border-radius:8px;
  background:var(--surface-2); border:1px solid var(--line); font-size:13px;
}
.recovery-bar button { padding:8px 12px; }
.workflow-step {
  display:grid; grid-template-columns:26px 260px auto;
  align-items:center; column-gap:12px; margin:0;
}
.step-done { color:var(--good); font-size:12px; font-weight:700; letter-spacing:.02em; }
.workflow-step button.dragover { outline:2px dashed var(--good); outline-offset:2px; }
.workflow-step .step-number { justify-self:end; }
.workflow-step button { width:100% !important; margin:0 !important; text-align:center;
                        background:var(--good); color:var(--on-good); }
/* Unavailable steps stay obviously green but paler, so the row reads as one
   set rather than mixing a green button with grey ones. */
.workflow-step button:disabled { background:#6f9d24; color:#0a2406; opacity:1; cursor:default; }
@media (max-width: 700px) {
  .workflow-step { grid-template-columns:26px 1fr; }
}
.setup-grid { display:grid; grid-template-columns:1fr; gap:8px; }
.setup-grid label { font-size:12px; }
.setup-grid input, .setup-grid select { width:100%; margin-top:4px; padding:7px; color:var(--text);
                                         background:var(--field); border:1px solid var(--line); border-radius:5px; }
.setup-note { color:var(--muted); font-size:12px; margin-top:8px; }
.folder-row { display:flex; flex-direction:column; gap:6px; align-items:stretch; }
.folder-row input { min-width:0; flex:1; }
.folder-button { width:100%; flex:0 0 auto; padding:8px 10px; background:var(--surface); color:var(--text); }
.drop-target { margin-top:7px; padding:9px; border:1px dashed var(--line); border-radius:6px;
               color:var(--muted); text-align:center; font-size:12px; }
.drop-target.dragover { border-color:var(--good); background:#123f3a; color:var(--text); }
.progress-actions { display:flex; justify-content:flex-end; margin-top:12px; }
.progress-actions button { background:var(--surface); color:var(--text); padding:7px 12px; }
.advanced-panel { display:none; }
.advanced-panel.visible { display:block; }
.settings-group { margin-top:14px; padding-top:10px; border-top:1px solid var(--line); }
.settings-group summary { cursor:pointer; color:var(--text); font-weight:700; margin-bottom:9px; }
.settings-group label { margin-top:7px; font-size:12px; }
.settings-group input:not([type="checkbox"]) { margin-top:4px; padding:7px; }
.check-label { display:flex; align-items:center; gap:7px; color:var(--text) !important; }
.check-label input { width:auto; margin:0; accent-color:var(--good); }
.settings-note { font-size:12px; line-height:1.35; }
.assistant-panel.hidden { display:none; }
.result-panel[hidden] { display:none; }
main { display:block; min-height:calc(100vh - 76px); }
aside { padding:10px; border-right:1px solid var(--line); background:var(--surface-2); }
section { padding:18px 24px 32px; min-width:0; }
label { display:block; color:var(--muted); margin:0 0 6px; }
input { width:100%; padding:10px; color:var(--text); background:var(--field); border:1px solid var(--line); border-radius:6px; }
button { cursor:pointer; color:var(--on-good); background:var(--good); border:0; border-radius:6px; padding:10px 13px; font-weight:700; }
button:disabled { cursor:default; opacity:.5; }
#run { margin:0; }
#status { margin-top:10px; padding:6px 0; border:0; color:var(--muted); white-space:pre-wrap; }
/* The flat panorama image gives the panel its height.  When the 360 view
   replaces it there is nothing left to size the box, so the canvas used to
   collapse to the 160px minimum.  Give the sphere its own height. */
.app-dialog-backdrop { position:fixed; inset:0; z-index:120; display:flex; align-items:center; justify-content:center; background:rgba(1,20,22,.68); }
.app-dialog { width:min(560px, calc(100vw - 36px)); background:var(--panel); color:var(--text); border:1px solid var(--line); border-radius:10px; padding:18px 20px; box-shadow:0 18px 50px #000a; }
.app-dialog h3 { margin:0 0 10px; font-size:16px; color:var(--good); }
.app-dialog p { margin:0 0 16px; line-height:1.5; }
.app-dialog-actions { display:flex; justify-content:flex-end; }
.app-dialog-actions button { background:var(--good); color:var(--on-good); border:0; border-radius:6px; padding:8px 18px; font-weight:600; cursor:pointer; }
.app-dialog-actions #appDialogCancel { background:transparent; color:var(--text); border:1px solid var(--line); margin-right:8px; }
#sphereWrap { position:relative; width:100%; height:62vh; background:var(--deep); }
.patch-box { position:absolute; border:2px dashed var(--accent); background:rgba(127,209,255,.16);
  pointer-events:none; }
.patch-panel { margin-bottom:8px; }
.patch-panel .patch-body { padding:8px 10px 10px; }
.patch-canvas { display:block; margin:0 auto 7px; max-width:100%; max-height:18vh;
  background:var(--deep); border-radius:6px; touch-action:none; cursor:crosshair; }
.patch-brush { display:flex; align-items:center; gap:8px; margin:0 0 7px; }
.patch-brush label { display:flex; align-items:center; gap:6px; font-size:11px; color:var(--muted); }
.patch-brush input[type=range] { width:84px; }
.patch-panel p { margin:7px 0 0; font-size:11px; line-height:1.4; }
.patch-actions { display:flex; gap:6px; flex-wrap:wrap; }
/* Fullscreen editing: the sphere takes the window and the controls float over
   it, fading out of the way while the floor is being worked on. */
#panoPanel.patch-fullscreen { position:fixed; inset:0; z-index:40; margin:0; border:0;
  border-radius:0; background:var(--deep); padding:6px 10px; overflow:hidden; }
#panoPanel.patch-fullscreen .toolbar { margin-bottom:6px; }
#panoPanel.patch-fullscreen .pano-editor-shell { grid-template-columns:minmax(0,1fr);
  height:calc(100vh - 58px); }
#panoPanel.patch-fullscreen .viewer { height:100%; }
#panoPanel.patch-fullscreen #sphereWrap { height:100%; }
#panoPanel.patch-fullscreen .pano-editor-sidebar { position:fixed; right:14px; top:56px;
  width:272px; max-height:calc(100vh - 84px); overflow:auto; z-index:45;
  background:rgba(18,22,28,.94); box-shadow:0 10px 34px rgba(0,0,0,.6);
  transition:opacity .3s; }
#panoPanel.patch-fullscreen .pano-editor-sidebar.idle { opacity:.10; }
.patch-actions button { flex:1 1 46%; }
.image-exposure { display:grid; grid-template-columns:22px minmax(0,1fr) 58px; gap:6px;
  align-items:center; margin:4px 0; font-size:11px; }
.image-exposure input[type=range] { width:100%; }
.image-exposure output { text-align:right; font-variant-numeric:tabular-nums; color:var(--muted); }
#patchSavePano { flex:1 1 100%; }
#sphereCanvas { width:100%; height:100%; display:block; cursor:grab; }
#sphereWrap .sphere-hint { position:absolute; left:10px; bottom:8px; font-size:11px;
  color:var(--muted); background:rgba(0,0,0,0.45); padding:3px 7px; border-radius:5px; pointer-events:none; }
#progressModal { display:none; position:fixed; inset:0; z-index:20; align-items:center;
                justify-content:center; background:#0009; }
#progressModal.visible { display:flex; }
.progress-card { width:min(460px, calc(100vw - 32px)); padding:22px; background:var(--panel);
                 border:1px solid var(--line); border-radius:10px; box-shadow:0 12px 40px #000b; }
.progress-card h3 { margin:0 0 8px; }
.progress-card p { min-height:36px; margin:8px 0 12px; }
.progress-track { height:14px; overflow:hidden; background:var(--deep); border:1px solid var(--line); border-radius:8px; }
.progress-fill { width:0%; height:100%; background:var(--good); transition:width .2s ease; }
.progress-meta { display:flex; justify-content:space-between; margin-top:8px; color:var(--muted); }
.summary { display:none !important; }
.card { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:12px; }
.card b { display:block; font-size:21px; margin-top:4px; }
.muted { color:var(--muted); }
.toolbar { display:flex; gap:8px; align-items:center; margin-bottom:12px; }
.toolbar button { background:var(--surface); color:var(--text); }
#pairList { display:flex; flex-wrap:wrap; gap:6px; margin-bottom:12px; }
.pair { padding:7px 9px; font-weight:600; border:1px solid var(--line); background:var(--surface-2); color:var(--text); }
.pair.good { border-color:var(--good); }
.pair.bad { border-color:var(--bad); }
.pair.selected { outline:2px solid white; }
.viewer { background:var(--deep); border:1px solid var(--line); border-radius:8px; padding:8px; text-align:center; min-height:160px; }
.viewer img { max-width:100%; max-height:62vh; object-fit:contain; }
#panoPanel .viewer { padding:0; }
#panoPanel .viewer img { display:block; width:100%; max-width:none; max-height:none; height:auto; object-fit:contain; }
.pano-editor-shell { display:grid; grid-template-columns:minmax(0,1fr) 280px; gap:12px; align-items:start; }
/* Keep the picture in view while the right-hand menus scroll past it. */
.pano-editor-shell .viewer { position:sticky; top:12px; }
.pano-editor-sidebar { background:var(--surface-2); border:1px solid var(--line); border-radius:8px; padding:8px; align-self:start; }
.pano-editor-sidebar details { border:1px solid var(--line); border-radius:6px; margin-bottom:8px; background:var(--surface-2); }
.pano-editor-sidebar details:last-child { margin-bottom:0; }
.pano-editor-sidebar summary { cursor:pointer; padding:9px 10px; color:var(--text); font-weight:700; }
.pano-editor-sidebar .pano-settings-body { padding:2px 10px 10px; }
.pano-sep { border:0; border-top:1px solid var(--line); margin:10px 0; }
.pano-editor-sidebar label { margin-top:8px; font-size:12px; }
.pano-editor-sidebar label:first-child { margin-top:2px; }
.pano-editor-sidebar input[type="range"] { width:100%; padding:0; accent-color:var(--good); }
.pano-range { display:grid; grid-template-columns:minmax(0,1fr) 54px; gap:8px; align-items:center; margin-top:4px; }
.pano-range output { padding:6px 7px; color:var(--text); background:var(--field); border:1px solid var(--line); border-radius:5px; text-align:center; font-variant-numeric:tabular-nums; }
.pano-editor-sidebar .check-label { display:flex; gap:7px; align-items:center; color:var(--text); }
.pano-editor-sidebar .check-label input { width:auto; }
.pano-editor-sidebar .settings-note { font-size:11px; line-height:1.35; }
@media (max-width:900px) { .pano-editor-shell { grid-template-columns:1fr; } .pano-editor-sidebar { max-height:none; } }
.viewer .empty { padding:70px 10px; color:var(--muted); }
.source-status { color:var(--muted); margin:0 0 10px; }
.inline-project-controls { max-width:1240px; margin:0 0 18px; }
.path-details { margin-top:8px; }
.path-details summary { display:inline-block; cursor:pointer; color:var(--muted); font-size:12px; }
.path-details .folder-row { margin-top:7px; }
.inline-project-controls .folder-row { flex-direction:row; align-items:center; }
.inline-project-controls .folder-row input { flex:1; }
.inline-project-controls .folder-button { display:none; }
.inline-project-controls .setup-grid { grid-template-columns:repeat(4,minmax(120px,1fr)); }
#setupStep .setup-grid { grid-template-columns:repeat(4,minmax(130px,1fr)); }
#alignStep { display:flex; flex-direction:column; align-items:stretch; gap:10px; max-width:1100px; }
#alignStep .step-title { flex-basis:100%; margin-bottom:0; }
#alignStep button { width:auto !important; margin-top:0 !important; }
/* One column with a single gap, so every step sits the same distance
   apart regardless of which container it lives in. */
#postAlignActions { display:flex; flex-direction:column; gap:10px; }
#postAlignActions label { flex:1 1 220px; }
.advanced-details { margin:0 0 18px; }
.advanced-details summary { cursor:pointer; color:var(--muted); padding:8px 0; }
.inline-advanced { display:block; }
.inline-project-controls + #setupStep, #status { max-width:900px; }
.source-grid .viewer.empty { min-height:90px; padding:30px 10px; }
/* Thumbnails wrap onto more rows rather than scrolling sideways: a hidden
   strip and a scrollbar were both unwanted. */
.source-grid { display:flex; flex-wrap:wrap; gap:8px; align-items:flex-start; overflow:visible; padding:2px 0 8px; }
.source-card { position:relative; flex:0 0 108px; background:var(--panel); border:1px solid var(--line); border-radius:6px; padding:5px; }
.source-card[draggable="true"] { cursor:grab; }
.source-card.dragging { opacity:.45; border-color:var(--good); }
.source-card img { display:block; width:96px; height:112px; object-fit:contain; background:var(--deep); border-radius:4px; }
.source-number { position:absolute; top:8px; left:8px; min-width:18px; padding:1px 4px; border-radius:3px; background:#fff; color:var(--deep); font-weight:800; line-height:17px; text-align:center; }
.source-remove { position:absolute; top:5px; right:5px; width:20px; height:20px; margin:0; padding:0; border-radius:50%; background:#4a2028; color:#ffe1e4; font-size:16px; line-height:18px; }
.editor { background:var(--deep); border:1px solid var(--line); border-radius:8px; padding:8px; }
.editor-help { color:var(--muted); margin:8px 0; }
.pair-picker { display:grid; grid-template-columns:1fr 1fr; gap:10px; margin:10px 0; }
.image-choice-strip { display:flex; gap:6px; overflow-x:auto; padding:4px 0 8px; }
.image-choice { position:relative; flex:0 0 74px; padding:3px; background:var(--surface-2); color:var(--text); border:2px solid var(--line); }
.image-choice.active { border-color:#fff; outline:2px solid var(--accent); }
.image-choice img { display:block; width:64px; height:48px; object-fit:contain; background:var(--deep); }
.image-choice span { position:absolute; top:5px; left:5px; min-width:18px; padding:1px 4px; border-radius:3px; background:#fff; color:var(--deep); font-weight:800; }
.control-workbench { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:10px; }
.control-pane { min-width:0; background:var(--deep); border:1px solid var(--line); border-radius:8px; overflow:hidden; }
.control-pane-title { padding:7px 9px; font-weight:700; border-bottom:1px solid var(--line); }
.control-viewport { height:58vh; overflow:auto; background:var(--deep); }
.control-viewport img { display:block; max-width:none; cursor:crosshair; }
.control-stage { position:relative; width:max-content; min-width:100%; }
.control-stage img { position:relative; display:block; z-index:1; }
.editor-overlay { position:absolute; inset:0; z-index:2; pointer-events:none; }
.editor-point { position:absolute; transform:translate(-50%,-50%); width:14px; height:14px;
                padding:0; border:0; background:transparent;
                color:var(--warn); font-family:Arial,sans-serif; font-size:11px;
                font-weight:700; line-height:14px; text-align:left;
                text-shadow:0 1px 1px #000; -webkit-font-smoothing:antialiased;
                pointer-events:auto; cursor:grab; touch-action:none; z-index:4; }
.editor-point::before { content:"+"; position:absolute; left:50%; top:50%;
                        transform:translate(-50%,-54%); color:#050505;
                        font-family:monospace; font-size:15px; line-height:12px;
                        font-weight:700; text-shadow:0 0 1px #fff, 0 0 2px #fff; }
.editor-point-label { position:absolute; left:10px; top:50%;
                      transform:translateY(-50%); white-space:nowrap;
                      pointer-events:none; }
.editor-point.manual { color:var(--good); cursor:grab; }
.editor-point.pending { color:var(--accent); cursor:grab; font-size:11px; }
.editor-point:active { cursor:grabbing; }
.editor-sight { position:absolute; display:none; transform:translate(-50%,-50%);
                color:#fff; font-size:18px; font-weight:900; text-shadow:0 0 3px #000;
                pointer-events:none; }
.editor-magnifier { position:absolute; display:none; width:96px; height:96px;
                    border:2px solid #fff; border-radius:50%; overflow:hidden;
                    box-shadow:0 2px 12px #000b; background:var(--deep); pointer-events:none; z-index:3; }
.editor-magnifier canvas { display:block; width:96px; height:96px; }
.control-tools { display:flex; align-items:center; justify-content:center; gap:8px; margin-top:8px; }
.control-tools button { padding:6px 10px; background:var(--surface); color:var(--text); }
.control-tools span { min-width:58px; text-align:center; color:var(--muted); }
.editor-actions { display:flex; justify-content:flex-end; margin-top:10px; }
.editor-actions button { background:var(--good); color:var(--on-good); padding:8px 14px; font-weight:700; }
.editor-help { color:var(--muted); margin:8px 0; }
.editor-topbar { display:flex; align-items:center; gap:12px; padding:0 0 10px; }
.editor-topbar strong { flex:1; font-size:18px; }
.editor-topbar button { background:var(--surface); color:var(--text); padding:7px 11px; }
.editor-topbar #editorMerge { background:var(--good); color:var(--on-good); }
body.editor-page { overflow-y:auto; overflow-x:hidden; }
body.editor-page header, body.editor-page > main > aside,
body.editor-page section > :not(#controlEditor) { display:none !important; }
body.editor-page main { display:block; min-height:100vh; }
body.editor-page section { min-height:100vh; height:auto; padding:12px 14px; }
body.editor-page #controlEditor { display:flex; flex-direction:column; min-height:100vh; height:auto; }
body.editor-page #controlEditor .editor-help { margin:0 0 8px; }
body.editor-page .pair-picker { margin:4px 0 8px; }
body.editor-page .image-choice-strip { display:grid; grid-template-columns:repeat(auto-fit,minmax(66px,1fr));
                                       overflow:visible; padding:2px 0 6px; }
body.editor-page .image-choice { min-width:0; flex:initial; }
body.editor-page .image-choice img { width:100%; height:58px; }
body.editor-page .control-workbench { flex:none; height:calc(100vh - 330px); min-height:360px; }
body.editor-page .control-pane { display:flex; flex-direction:column; min-height:0; }
body.editor-page .control-viewport { height:auto; min-height:0; flex:1; overflow:auto; scrollbar-gutter:stable; }
body.editor-page .control-tools { margin-top:8px; }
table { border-collapse:collapse; width:100%; margin-top:10px; }
td { border-bottom:1px solid var(--line); padding:6px 4px; text-align:left; }
td:first-child { color:var(--muted); width:42%; }
.ok { color:var(--good); } .fail { color:var(--bad); }
@media(max-width:900px) {
  .inline-project-controls .setup-grid { grid-template-columns:1fr 1fr; }
}

#maskEditor { position:fixed; inset:0; z-index:60; background:#011d1ff2; display:flex; flex-direction:column; padding:14px 18px; gap:10px; }
#maskEditor[hidden] { display:none; }
.mask-head { display:flex; align-items:center; gap:14px; }
.mask-head strong { font-size:16px; }
.mask-head span { color:var(--muted); font-size:13px; flex:1; }
.mask-body { flex:1; display:flex; gap:12px; min-height:0; }
.mask-strip { width:120px; overflow:auto; display:flex; flex-direction:column; gap:6px; }
.mask-strip button { padding:0; border:2px solid transparent; background:var(--deep); }
.mask-strip button.active { border-color:var(--good); }
.mask-strip img { display:block; width:100%; }
.mask-canvas-wrap { flex:1; min-width:0; display:flex; align-items:center; justify-content:center; overflow:auto; }
#maskCanvas { cursor:none; background:var(--deep); }
#maskCursor { position:fixed; border:1.5px solid #fff; border-radius:50%; pointer-events:none; z-index:70; display:none; box-shadow:0 0 0 1px #0008 inset; }
.mask-tools { width:170px; display:flex; flex-direction:column; gap:8px; }
.mask-tools button.active { background:var(--bad); color:#fff; }
.mask-strip button.masked { border-color:var(--bad); }
.source-card.has-mask { outline:2px solid var(--bad); }

/* One geometry for every step: same rail, same indent, same button column.
   Per-step rules above were removed; this is the single source of alignment. */
/* The rail belongs to the container, not to each step, so the steps are one
   evenly spaced column instead of blocks with their own margins. */
/* The steps are moved into #inlineProjectControls at runtime, so that is the
   container to style.  Putting the rail here gives one continuous line and one
   gap value instead of nine blocks with their own margins. */
#inlineProjectControls {
  display:flex; flex-direction:column; gap:10px;
  border-left:3px solid var(--line); padding-left:12px;
}
#inlineProjectControls > .step {
  border-left:0; border-top:0; padding:0; margin:0; max-width:none;
}
.workflow-step {
  display:grid !important; grid-template-columns:26px 260px auto !important;
  column-gap:12px; align-items:center; margin:0;
}
.step-body { margin:10px 0 0 38px; }
</style>
</head>
<body>
<div id="appDialog" class="app-dialog-backdrop" hidden>
  <div class="app-dialog" role="dialog" aria-modal="true" aria-labelledby="appDialogTitle">
    <h3 id="appDialogTitle"></h3>
    <p id="appDialogMessage"></p>
    <div class="app-dialog-actions"><button id="appDialogCancel" type="button" hidden>Cancel</button><button id="appDialogOk" type="button">OK</button></div>
  </div>
</div>
<div id="progressModal" role="status" aria-live="polite">
  <div class="progress-card">
    <h3 id="progressTitle">Working…</h3>
    <p id="progressDetail">Starting…</p>
    <div class="progress-track"><div id="progressFill" class="progress-fill"></div></div>
    <div class="progress-meta"><span id="progressStatus">Panostitch is working</span><span id="progressPercent">0%</span></div>
    <div class="progress-actions"><button id="cancelProgress" type="button" hidden>Cancel</button></div>
  </div>
</div>
<dialog id="aboutDialog" aria-labelledby="aboutTitle">
  <form method="dialog">
    <h2 id="aboutTitle">About Panostitch</h2>
    <p>Panostitch visual test bench</p>
    <p><strong>Version __APP_VERSION__</strong></p>
    <button type="submit">Close</button>
  </form>
</dialog>
<header>
  <nav class="menu-bar">
    <span id="appVersion" class="app-version" title="Installed version">v__APP_VERSION__</span><button id="checkUpdates" class="app-version update-check" title="Look for a newer package in the folder where new builds are copied">Check for updates</button>
    <div class="menu"><button>File</button><div class="dropdown"><button onclick="newProject()">New project</button><button onclick="openProject()">Open project…</button><button onclick="saveProject()">Save project…</button><button onclick="resetEverything()">Reset view</button></div></div>
    <div class="menu"><button>View</button><div class="dropdown"><button onclick="viewMode='points';showSelected()">Control points</button><button onclick="viewMode='matches';showSelected()">Match lines</button><button onclick="viewMode='warp';showSelected()">Warped blend</button></div></div>
    <div class="menu"><button>Help</button><div class="dropdown"><button onclick="setStatus('Enter the lens projection, focal length and crop factor before alignment.')">Lens setup help</button><button onclick="showAbout()">About</button></div></div>
  </nav>
  <h1>Panostitch — 360º image stitching tool</h1><p>Load a set of fisheye frames, align them, and export an equirectangular panorama.</p>
</header>
<div id="updatePanel" class="update-panel" hidden>
  <div class="update-head"><strong>Updates</strong><button id="updateClose" class="update-x" title="Close">×</button></div>
  <p id="updateSummary">Checking…</p>
  <code id="updateCommand" hidden></code>
  <div class="update-actions">
    <button id="updateInstall" hidden>Install update</button>
    <button id="updateCopy" hidden>Copy install command</button>
    <button id="updateFolder">Choose build folder…</button>
  </div>
</div>
<main>
<aside>
  <div class="assistant-tabs"><button id="assistantTab" class="active">Project Assistant</button><button id="advancedTab">Advanced</button></div>
  <div id="assistantPanel" class="assistant-panel">
    <div id="loadStep" class="step">
      <div class="workflow-step"><span class="step-number">1</span>
        <button id="loadFolder" type="button" class="drop-target tip" data-tip="Choose a folder of fisheye frames, or drop a folder onto this button. The frame order is the ring order.">Upload Images</button><span class="step-done" id="done1" hidden>-done</span></div>
      <input id="path" type="hidden" value="">
    </div>
    <div id="setupStep" class="step">
      <div class="workflow-step"><span class="step-number">2</span>
        <button id="setupCamera" type="button" class="tip" data-tip="Lens type, output surface, patch editor, detection resolution and capture layout. These decide how the frames are interpreted." disabled>Setup Camera</button><span class="step-done" id="done2" hidden>-done</span></div>
      <div id="setupBody" class="step-body" hidden>
      <div class="setup-grid">
        <label>Lens projection<select id="lensModel"><option value="circular_fisheye">Circular fisheye</option><option value="full_frame_fisheye">Full-frame fisheye</option><option value="rectilinear">Rectilinear</option></select></label>
        <label>Output surface<select id="surface"><option value="spherical">Spherical</option><option value="cylindrical">Cylindrical</option></select></label>
        <label>Patch editor<select id="patchEditor"><option value="">Detecting…</option></select></label>
        <label>360 viewer<select id="viewerSelect"><option value="">Detecting…</option></select></label>
        <p class="settings-note">Which program opens a patch for retouching. The desktop default is usually an image viewer, so the list only offers editors that are installed.</p>
        <label>Output size<select id="outputRes"><option value="preview">Preview — fast, about 6 MP</option><option value="full">Full resolution — about 112 MP, slow</option></select></label>
        <label>CPU threads<select id="cpuThreads"><option value="0">Automatic — all cores</option><option value="1">1</option><option value="2">2</option><option value="4">4</option><option value="6">6</option><option value="8">8</option></select></label>
        <label>Detection resolution<select id="detectRes"><option value="0.8">Fast — 0.8 MP</option><option value="1.5" selected>Balanced — 1.5 MP</option><option value="2.0">Precision — 2 MP</option></select></label>
        <p class="settings-note">Higher settings fit the ring more tightly and take proportionally longer. The rafter and ceiling fixes do not depend on this.</p>
        <label>Capture layout<select id="captureLayout"><option value="auto">Automatic — infer from the image count</option><option value="ring6_zenith_nadir">Panohead ring — 6 around, then zenith, nadir pair, floor patch</option><option value="custom">Unconstrained — no ring assumptions (other rigs)</option></select></label>
        <p id="layoutHint" class="settings-note" hidden>Unconstrained mode switches off the ring, zenith/nadir and patch logic: every frame is treated as an unrelated camera. It is the right choice for a rig that is not a level ring, and usually a much worse one for a panohead capture.</p>
      </div>
      <div id="sensorNote" class="setup-note">Lens profile: circular fisheye, equisolid (k = −0.5), 131.36° field, 5164 px circle in a 6000 px frame. The stitcher solves the pose; it does not need the lens catalogue values.</div>
      </div>
    </div>
    <div id="alignStep" class="step">
      <div class="workflow-step"><span class="step-number">3</span>
        <button id="run" class="tip" data-tip="Detect features, match the frames and solve the cameras. No panorama is built at this stage; Stitch Image does that.">Align Images</button><span class="step-done" id="done3" hidden>-done</span></div>
      <div id="postAlignActions">
        <div class="workflow-step"><span class="step-number">4</span>
          <button id="preview" class="tip" data-tip="Stitch the solved cameras into the panorama. This is the slow step: warping, seam finding and blending." disabled>Stitch Image</button><span class="step-done" id="done4" hidden>-done</span></div>
        <div class="workflow-step"><span class="step-number">5</span>
          <button id="openViewer" class="tip" data-tip="Open the stitched panorama in the 360 viewer and look around it." disabled>Open in 360 viewer</button><span class="step-done" id="done5" hidden>-done</span></div>
        <div class="workflow-step"><span class="step-number">6</span>
          <button id="controlEditorButton" class="tip" data-tip="Add manual control points where automatic matching struggled. Choose a pair, then click the same feature in both images." disabled>Control Points</button><span class="step-done" id="done6" hidden>-done</span></div>
        <div class="workflow-step"><span class="step-number">7</span>
          <button id="maskButton" class="tip" data-tip="Paint over the tripod, pano head or hands in the frames that see them. Available once the cameras are aligned; the masks are applied by the next Stitch Image." disabled>Masking</button><span class="step-done" id="done7" hidden>-done</span></div>
        <div class="workflow-step"><span class="step-number">8</span>
          <button id="save" class="tip" data-tip="Write the panorama as it looks now, including colour edits. You choose the location; no re-stitch is needed." disabled>Save Finished Panorama</button><span class="step-done" id="done8" hidden>-done</span></div>
        <input id="savePath" type="hidden" value="__DEFAULT_SAVE__">
      </div>
    </div>
  </div>
  <div id="advancedPanel" class="advanced-panel">
    <label>Lowe ratio<input id="ratio" type="number" min="0.5" max="0.99" step="0.01" value="0.75"></label>
    <label style="margin-top:10px;">RANSAC threshold (px)<input id="ransac" type="number" min="0.5" step="0.5" value="3.0"></label>
    <label style="margin-top:10px;">Minimum inliers<input id="minInliers" type="number" min="4" step="1" value="30"></label>
    <p class="settings-note">Blending, tone and colour controls live in the <strong>Panorama</strong> panel on the right, next to the stitch map they affect. They are kept here in the page but not shown twice.</p>
    <details class="settings-group" open hidden><summary>Blending</summary>
      <label class="check-label"><input id="exposureCompensation" type="checkbox" checked> Exposure compensation</label>
      <label class="check-label"><input id="findOptimumSeams" type="checkbox" checked> Find optimum seams</label>
      <label>Blend bands<input id="blendBands" type="number" min="1" max="10" step="1" value="4"></label>
    </details>
    <details class="settings-group" open hidden><summary>Tone mapping</summary>
      <label class="check-label"><input id="toneMapping" type="checkbox" checked> Apply tone mapping</label>
      <label>Brightness<input id="toneBrightness" type="number" min="-1" max="1" step="0.01" value="0.20"></label>
      <label>Boost shadows<input id="toneShadows" type="number" min="0" max="1" step="0.01" value="0.18"></label>
      <label>Reduce highlights<input id="toneHighlights" type="number" min="0" max="1" step="0.01" value="0.12"></label>
      <label>Compression<input id="toneCompression" type="number" min="0" max="1" step="0.01" value="0.15"></label>
    </details>
    <details class="settings-group" hidden><summary>Colour and finish</summary>
      <label class="check-label"><input id="whiteBalance" type="checkbox"> Automatic white balance</label>
      <label class="check-label"><input id="postProcess" type="checkbox" checked> Apply post process</label>
      <label>Final exposure (EV)<input id="postExposure" type="number" min="-3" max="3" step="0.01" value="0"></label>
      <label>Saturation<input id="postSaturation" type="number" min="0" max="2" step="0.01" value="1.0"></label>
    </details>
  </div>
  <div id="status" hidden>Ready.</div>
</aside>
<section>
  <div id="recoveryBar" class="recovery-bar" hidden>
    <span>Panostitch was closed with unfinished work from an earlier session.</span>
    <button id="resumeRecovery" type="button">Resume that session</button>
    <button id="dismissRecovery" type="button">Start fresh</button>
  </div>

  <div class="summary" hidden>
    <div class="card">Images<b id="images">—</b></div>
    <div class="card">Verified pairs<b id="verified">—</b></div>
    <div class="card">Best inliers<b id="best">—</b></div>
    <div class="card">Result<b id="result">—</b></div>
    <div class="card">Lens<b id="lensProfile">—</b></div>
    <div class="card">Optimizer<b id="optimizer">—</b></div>
  </div>
  <h3 id="sourceHeading" hidden>Source images</h3>
  <p id="sourceStatus" class="source-status" hidden>No images loaded.</p>
  <div id="sourceImages" class="source-grid" hidden></div>
  <div id="alignmentResults" class="result-panel">
    <div class="toolbar"><strong>Pair overlays</strong><span id="viewHint" class="muted">green = RANSAC inlier, red = rejected mutual match</span><button id="matchesMode">Match lines</button><button id="warpMode">Warped blend</button><button id="controlMode">Control points</button></div>
    <div id="pairList"></div>
    <div class="viewer"><div id="viewerEmpty" class="empty">Run a folder to view match overlays.</div><img id="viewerImg" hidden></div>
    <table id="pairTable" hidden></table>
  </div>
  <div id="controlEditor" hidden>
    <div class="editor-topbar"><button id="editorBack" type="button">← Back to main menu</button><strong>Control Points</strong></div>
    <h3>Manual control points</h3>
    <p class="editor-help">Choose any image number on each side. Detected inlier points are numbered in both views. Zoom stays synchronized; pan each image independently with its scrollbars. Click the exact feature on the left, then click the exact matching feature on the right to save it as M1, M2, and so on. No automatic right-side guess is used. A click never moves a point; drag only after moving the pointer at least 5 pixels.</p>
    <div class="pair-picker">
      <div><strong>Left image</strong><div id="editorLeftChoices" class="image-choice-strip"></div></div>
      <div><strong>Right image</strong><div id="editorRightChoices" class="image-choice-strip"></div></div>
    </div>
    <div class="control-workbench">
      <div class="control-pane"><div id="editorLeftLabel" class="control-pane-title">Left image</div><div id="editorLeftViewport" class="control-viewport"><div id="editorLeftStage" class="control-stage"><img id="editorLeftImg"><div id="editorLeftOverlay" class="editor-overlay"><span id="editorLeftSight" class="editor-sight">×</span></div><div id="editorLeftMagnifier" class="editor-magnifier"><canvas width="96" height="96"></canvas></div></div></div></div>
      <div class="control-pane"><div id="editorRightLabel" class="control-pane-title">Right image</div><div id="editorRightViewport" class="control-viewport"><div id="editorRightStage" class="control-stage"><img id="editorRightImg"><div id="editorRightOverlay" class="editor-overlay"><span id="editorRightSight" class="editor-sight">×</span></div><div id="editorRightMagnifier" class="editor-magnifier"><canvas width="96" height="96"></canvas></div></div></div></div>
    </div>
    <div class="control-tools"><button id="zoomOut">−</button><span id="zoomLabel">Fit</span><button id="zoomIn">+</button><button id="zoomFit">Fit</button></div>
    <div class="editor-actions"><button id="editorMerge" type="button" disabled>Refine Image</button></div>
    <p id="editorStatus" class="editor-help">No manual points added.</p>
  </div>
  <div id="panoPanel" class="result-panel">
    <div class="toolbar"><strong>Panorama</strong><button id="sphereToggle" disabled>360 view</button>
    <button id="nadirPatch" disabled>Nadir Patch Editor</button>
    <button id="panoFullscreen" disabled>Fullscreen</button>
    <button id="panoMapToggle" disabled>Show stitch map</button>
    <button id="panoSave" disabled>Save image…</button><span id="saveState" class="save-state"></span><span class="muted">red lines = seam ownership · labels = source image numbers</span></div>
    <div class="pano-editor-shell">
      <div class="viewer">
        <div id="panoEmpty" class="empty">A panorama will appear here after stitching.</div>
        <img id="panoImg" hidden>
        <div id="sphereWrap" hidden>
          <canvas id="sphereCanvas"></canvas>
          <div id="patchBox" class="patch-box" hidden></div>
          <div class="sphere-hint">drag to look around · wheel to zoom · double-click to reset</div>
        </div>
      </div>
      <div class="pano-editor-sidebar">
        <details id="patchPanel" class="patch-panel" open hidden>
          <summary>Nadir Patch Editor</summary>
          <div class="patch-body">
            <canvas id="patchCanvas" class="patch-canvas"></canvas>
            <div class="patch-actions">
              <button id="patchNew" type="button">＋ New patch</button>
              <button id="patchUndo" type="button">Undo edits</button>
              <button id="patchOpen" type="button">Open in editor</button>
              <button id="patchUseFile" type="button">Use edited file…</button>
              <button id="patchSave" type="button">Apply patch</button>
              <button id="patchSavePano" type="button">Save edited panorama</button>
              <button id="patchDiscard" type="button">Discard</button>
              <button id="patchClose" type="button">Close</button>
            </div>
            <div class="patch-brush">
              <label>Brush <input type="range" id="patchBrush" min="8" max="90" value="34"></label>
            </div>
            <p class="muted" id="patchInfo"></p>
            <p class="muted" id="patchHint">Drag a corner to resize, the middle to move.</p>
          </div>
        </details>
        <details open><summary>Optimizer — exposure &amp; colour</summary><div class="pano-settings-body">
          <label class="check-label"><input id="panoExposureCompensation" type="checkbox" checked> Optimize exposure</label>
          <label class="check-label"><input id="panoWhiteBalance" type="checkbox"> Optimize white balance</label>
          <p class="settings-note">Fits each frame's brightness (and, if
            ticked, its colour) to its neighbours from the pixels they share.
            It never changes geometry. Off means the frames' own exposure and
            white balance. The per-image sliders below are added on top.</p>
        </div></details>
        <details id="panoImageExposure"><summary>Image exposure (EV)</summary><div class="pano-settings-body">
          <p class="settings-note">One slider per image; 0 = no offset. This
            offsets that frame's exposure on top of the Optimizer and applies
            immediately. Use it to fix one frame that is too bright or too
            dark.</p>
          <div id="imageExposureList"></div>
          <button id="imageExposureReset" type="button">Reset all to 0</button>
        </div></details>
        <details><summary>Tone mapping</summary><div class="pano-settings-body">
          <label class="check-label"><input id="panoToneMapping" type="checkbox" checked> Apply tone mapping</label>
          <label>Target brightness<div class="pano-range"><input id="panoToneBrightness" type="range" min="-1" max="1" step="0.01"><output data-value-for="panoToneBrightness">0.20</output></div></label>
          <label>Boost shadows<div class="pano-range"><input id="panoToneShadows" type="range" min="0" max="1" step="0.01"><output data-value-for="panoToneShadows">0.18</output></div></label>
          <label>Reduce highlights<div class="pano-range"><input id="panoToneHighlights" type="range" min="0" max="0.8" step="0.01"><output data-value-for="panoToneHighlights">0.12</output></div></label>
          <label>Compression<div class="pano-range"><input id="panoToneCompression" type="range" min="0" max="1" step="0.01"><output data-value-for="panoToneCompression">0.15</output></div></label>
          <p class="settings-note">This is applied to the finished panorama —
            one look for the whole image, not a per-frame exposure fix. A
            slider only changes the image while <b>Apply tone mapping</b> is
            ticked.</p>
          <hr class="pano-sep">
          <label class="check-label"><input id="panoPostProcess" type="checkbox" checked> Apply final adjustment</label>
          <label>Post exposure (EV)<div class="pano-range"><input id="panoPostExposure" type="range" min="-3" max="3" step="0.01"><output data-value-for="panoPostExposure">0.00</output></div></label>
          <label>Saturation<div class="pano-range"><input id="panoPostSaturation" type="range" min="0" max="2" step="0.01"><output data-value-for="panoPostSaturation">1.00</output></div></label>
          <p class="settings-note">Final exposure and saturation, applied to
            the finished panorama after tone mapping.</p>
        </div></details>
      </div>
    </div>
  </div>
<div id="maskEditor" hidden>
  <div class="mask-head">
    <strong>Mask</strong>
    <span>Paint over anything that is not scene: tripod, pano head, hands. Masked pixels are dropped before matching, so they never become control points.</span>
    <button id="maskClose">Done</button>
  </div>
  <div class="mask-body">
    <div id="maskStrip" class="mask-strip"></div>
    <div class="mask-canvas-wrap" id="maskWrap"><canvas id="maskCanvas" width="10" height="10"></canvas><div id="maskCursor"></div></div>
    <div class="mask-tools">
      <button id="maskRed" class="active">Red (hide)</button>
      <button id="maskErase">Eraser</button>
      <button id="maskFill">Bucket fill</button>
      <label>Brush size<input id="maskSize" type="range" min="6" max="160" value="48"></label>
      <label>Zoom<input id="maskZoom" type="range" min="50" max="400" value="100"></label>
      <label class="check-label"><input id="maskShow" type="checkbox" checked> Show mask</label>
      <button id="maskInvert">Invert mask</button>
      <button id="maskClear">Clear mask</button>
      <button id="maskOptimize" style="background:var(--surface);color:var(--text);">Save &amp; re-stitch</button>
      <p class="settings-note" id="maskReadout">Hidden: 0.0%</p>
      <p class="settings-note">Saved automatically when you release the brush.</p>
    </div>
  </div>
</div>
</section>
</main>
<script>
const DEFAULT_SAVE = document.getElementById('savePath').value || '/tmp/panorama.jpg';
// ---- workflow gating -------------------------------------------------------
// Steps unlock in order: after Align only Stitch makes sense, because there is
// nothing stitched to open, mask against or save.  Each completed step says so
// beside its button.
const stepDone = {1:false, 2:false, 3:false, 4:false, 5:false, 6:false, 7:false, 8:false, 9:false};
// How long each slow step took, in seconds.  Shown beside "-done" so the same
// capture can be compared across machines, and so the cost of Align and Stitch
// is in front of the user on every run rather than buried in a log.
const stepSeconds = {};
let alignStartedAt = 0;
let stitchStartedAt = 0;
let stitchActive = false;
let pendingStitchAfterMerge = false;
let stitchTimes = [];
let alignSeconds = null;
function clockTime(seconds) {
  const total = Math.max(0, Math.round(seconds));
  const minutes = Math.floor(total / 60);
  const rest = total % 60;
  return `${minutes}:${String(rest).padStart(2, "0")}`;
}
function markStep(n, done = true, seconds = undefined) {
  stepDone[n] = done;
  if (Number.isFinite(seconds)) stepSeconds[n] = seconds;
  const label = document.getElementById("done" + n);
  if (!label) return;
  label.hidden = !done;
  const elapsed = stepSeconds[n];
  if (!done) {
    label.textContent = "-done";
  } else if (Number.isFinite(elapsed)) {
    label.textContent = `-done ${clockTime(elapsed)}`;
  } else if (!label.textContent) {
    // Steps with their own wording, such as the control-point count, keep it.
    label.textContent = "-done";
  }
}
function updateStitchTimer() {
  stepDone[4] = stitchTimes.length > 0;
  delete stepSeconds[4];
  const label = document.getElementById("done4");
  if (!label) return;
  label.hidden = !stitchTimes.length;
  label.textContent = stitchTimes.length
    ? `-done ${stitchTimes.map(clockTime).join(", ")}`
    : "-done";
}
function resetSteps() {
  stitchTimes = [];
  stitchActive = false;
  Object.keys(stepDone).forEach(n => markStep(Number(n), false));
  const body = document.getElementById("setupBody");
  if (body) body.hidden = true;
}
const setupCameraButton = document.getElementById("setupCamera");
if (setupCameraButton) {
  setupCameraButton.onclick = () => {
    const body = document.getElementById("setupBody");
    body.hidden = !body.hidden;
    if (!body.hidden) markStep(2);
  };
}
function hasAlignment(data) {
  return Boolean(stepDone[3]) || Boolean(data && data.panorama)
    || (Array.isArray(reports) && reports.some(r => r.verified));
}
function applyStepGating(data) {
  updateRecoveryBar(data);
  const aligned = hasAlignment(data);
  const stitched = stepDone[4] || Boolean(data.panorama);
  $("preview").disabled = !aligned;
  $("openViewer").disabled = !stitched;
  $("controlEditorButton").disabled = !stitched;
  // Masks are painted on the source frames and only applied by the next
  // stitch, so they do not need a panorama first.  They do need solved
  // cameras, otherwise there is nothing to mask against.
  $("maskButton").disabled = !aligned;
  $("save").disabled = !stitched;
  if ($("mergeImages")) if ($("mergeImages")) $("mergeImages").disabled = !needsOptimization;
  $("editorMerge").disabled = !needsOptimization;
}
const $ = id => document.getElementById(id);
let reports = [];
let pollTimer = null;
let panoramaBase = "";
let panoramaOverlay = "";
let showPanoramaOverlay = false;
let panoramaDisplayChosen = false;
let selectedIndex = -1;
let viewMode = "points";
let manualPoints = {};
let pendingPoint = null;
let manualPointBroadcastTimer = null;
const editorParams = new URLSearchParams(window.location.search);
const editorPage = editorParams.get("control-editor") === "1";
let editorLeftIndex = Number.isInteger(Number(editorParams.get("left"))) ? Number(editorParams.get("left")) : -1;
let editorRightIndex = Number.isInteger(Number(editorParams.get("right"))) ? Number(editorParams.get("right")) : -1;
let editorZoom = 0.14;
let editorFit = false;
let lastEditorPair = "";
let editorControlPoints = [];
let draggingManual = null;
let sourceEntries = [];
let imageExposureEv = {};
let removedSources = new Set();
let draggedSourceName = "";
let folderSelected = false;
let pendingProject = null;
let recoveryApplied = false;
let needsOptimization = false;
let editorDirty = false;
let checkpointTimer = null;
let checkpointInFlight = null;
let livePreviewTimer = null;
let previewInFlight = false;
let livePreviewInFlight = false;
let livePreviewQueued = false;
let livePreviewMode = "appearance";
if (editorPage) { document.body.classList.add("editor-page"); $("controlEditor").hidden = false; }
$("path").value = __INITIAL_PATH__ || "";
function buildProjectLayout() {
  if (editorPage) return;
  const aside = document.querySelector("main > aside");
  const section = document.querySelector("main > section");
  const results = $("alignmentResults");
  const sourceHeading = section.querySelector("h3");
  const loadStep = $("loadStep");
  const setupStep = $("setupStep");
  const alignStep = $("alignStep");
  const advancedPanel = $("advancedPanel");
  const status = $("status");
  const note = Array.from(aside.querySelectorAll("p")).pop();
  const controls = document.createElement("div");
  controls.id = "inlineProjectControls";
  controls.className = "inline-project-controls";
  // All three steps belong to the same rail.  Only the load step used to be
  // moved in here, which left steps 2 and 3 in the section with different
  // spacing and their own borders.
  controls.append(loadStep, setupStep, alignStep);
  section.insertBefore(controls, sourceHeading);
  // The thumbnails belong to the upload step, so they open under its button
  // rather than after the whole column.
  if (sourceHeading) loadStep.append(sourceHeading);
  if ($("sourceStatus")) loadStep.append($("sourceStatus"));
  if ($("sourceImages")) loadStep.append($("sourceImages"));
  const details = document.createElement("details");
  details.id = "advancedDetails";
  details.className = "advanced-details";
  const detailsSummary = document.createElement("summary");
  detailsSummary.textContent = "Advanced alignment settings";
  advancedPanel.classList.add("inline-advanced");
  details.append(detailsSummary, advancedPanel);
  section.insertBefore(details, results);
  section.insertBefore(status, results);
  if (note) section.insertBefore(note, results);
  aside.remove();
}
function updateProjectSteps() {
  const hasImages = sourceEntries.some(source => !removedSources.has(source.name));
  // Every step stays on screen: a disabled button explains the sequence,
  // a hidden one leaves a gap in the numbering.
  if ($("setupCamera")) $("setupCamera").disabled = !hasImages;
  if (hasImages) markStep(1); else markStep(1, false);
  if ($("sourceHeading")) $("sourceHeading").hidden = !hasImages;
  if ($("sourceStatus")) $("sourceStatus").hidden = !hasImages;
  if ($("sourceImages")) $("sourceImages").hidden = !hasImages;
  if ($("advancedDetails")) $("advancedDetails").hidden = !hasImages;
}
buildProjectLayout();
updateProjectSteps();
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
$("loadFolder").ondragover = event => { event.preventDefault(); $("loadFolder").classList.add("dragover"); };
$("loadFolder").ondragleave = () => $("loadFolder").classList.remove("dragover");
$("loadFolder").ondrop = event => {
  event.preventDefault(); $("loadFolder").classList.remove("dragover");
  if (!setImageFolder(droppedFolderPath(event))) {
    setStatus("The browser did not provide the folder path. Paste the local path or use Choose….");
  }
};
let progressTimer = null;
let progressStartedAt = 0;
function progressTick() {
  if (!progressStartedAt) return;
  const elapsed = Math.floor((Date.now() - progressStartedAt) / 1000);
  const minutes = Math.floor(elapsed / 60);
  const seconds = String(elapsed % 60).padStart(2, "0");
  $("progressStatus").textContent = `Panostitch is working · ${minutes}:${seconds}`;
}
// The progress card can be dragged so it stops covering the controls the
// photographer wants to watch or change while an alignment runs.
let progressDrag = null;
let progressShift = { x: 0, y: 0 };
function enableProgressDrag() {
  const card = document.querySelector("#progressModal .progress-card");
  if (!card) return;
  card.style.cursor = "grab";
  card.style.touchAction = "none";
  card.addEventListener("pointerdown", event => {
    if (event.button !== 0 || event.target.closest("button")) return;
    progressDrag = { x: event.clientX - progressShift.x, y: event.clientY - progressShift.y };
    card.setPointerCapture(event.pointerId);
    card.style.cursor = "grabbing";
  });
  card.addEventListener("pointermove", event => {
    if (!progressDrag) return;
    progressShift = { x: event.clientX - progressDrag.x, y: event.clientY - progressDrag.y };
    card.style.transform = `translate(${progressShift.x}px, ${progressShift.y}px)`;
  });
  const stop = () => { progressDrag = null; card.style.cursor = "grab"; };
  card.addEventListener("pointerup", stop);
  card.addEventListener("pointercancel", stop);
  card.addEventListener("dblclick", () => {
    progressShift = { x: 0, y: 0 };
    card.style.transform = "";
  });
}

// ---- integrated 360 viewer -------------------------------------------------
// An equirectangular panorama is only useful if you can look at the poles.
// This is a pinhole projection rendered per pixel onto a canvas: no plugin,
// no external viewer, and the same code will serve the patch tool because it
// already knows how a screen point maps to a longitude and latitude.
const sphere = {
  // Look straight down at the nadir to begin with: that is the part of the
  // sphere this view exists to show, and it is where patches are placed.
  // Positive pitch is downward here: the ray's y becomes -dz after the pitch
  // rotation, and a negative latitude is the floor.
  yaw: 0, pitch: Math.PI / 2, fov: 75 * Math.PI / 180,
  source: null, w: 0, h: 0, data: null, box: null, drag: null, ready: false,
};
function sphereEnsureSource() {
  const img = $("panoImg");
  if (!img || !img.src) return false;
  if (sphere.source === img.src && sphere.data) return true;
  const off = document.createElement("canvas");
  off.width = img.naturalWidth || img.width;
  off.height = img.naturalHeight || img.height;
  if (!off.width || !off.height) return false;
  off.getContext("2d").drawImage(img, 0, 0);
  sphere.w = off.width; sphere.h = off.height;
  sphere.data = off.getContext("2d").getImageData(0, 0, off.width, off.height).data;
  sphere.box = off; sphere.source = img.src;
  return true;
}
function sphereDraw() {
  const canvas = $("sphereCanvas");
  if (!canvas || canvas.offsetParent === null) return;
  if (!sphereEnsureSource()) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const cssW = canvas.clientWidth || 800;
  const cssH = canvas.clientHeight || 420;
  if (canvas.width !== Math.round(cssW * dpr)) { canvas.width = Math.round(cssW * dpr); }
  if (canvas.height !== Math.round(cssH * dpr)) { canvas.height = Math.round(cssH * dpr); }
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  const image = ctx.createImageData(w, h);
  const out = image.data;
  const src = sphere.data, sw = sphere.w, sh = sphere.h;
  const focal = (h / 2) / Math.tan(sphere.fov / 2);
  const cy = Math.cos(sphere.yaw), sy = Math.sin(sphere.yaw);
  const cp = Math.cos(sphere.pitch), sp = Math.sin(sphere.pitch);
  for (let y = 0; y < h; y++) {
    const vy = (h / 2 - y) / focal;
    for (let x = 0; x < w; x++) {
      const vx = (x - w / 2) / focal;
      // camera space ray, then yaw/pitch
      let dx = vx, dy = vy, dz = 1.0;
      const ny = dy * cp - dz * sp, nz = dy * sp + dz * cp;
      dy = ny; dz = nz;
      const nx = dx * cy + dz * sy, nz2 = -dx * sy + dz * cy;
      dx = nx; dz = nz2;
      const len = Math.hypot(dx, dy, dz);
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
  $("sphereToggle").textContent = on ? "Equirect view" : "360 view";
  if (on) sphereDraw();
}
if ($("sphereToggle")) {
  $("sphereToggle").onclick = () => sphereSetVisible($("sphereWrap").hidden);
  const canvas = $("sphereCanvas");
  canvas.addEventListener("pointerdown", event => {
    sphere.drag = { x: event.clientX, y: event.clientY, yaw: sphere.yaw, pitch: sphere.pitch };
    canvas.setPointerCapture(event.pointerId);
    canvas.style.cursor = "grabbing";
  });
  canvas.addEventListener("pointermove", event => {
    if (!sphere.drag) return;
    const k = sphere.fov / Math.max(200, canvas.clientHeight);
    sphere.yaw = sphere.drag.yaw - (event.clientX - sphere.drag.x) * k;
    sphere.pitch = Math.max(-1.5, Math.min(1.5,
      sphere.drag.pitch - (event.clientY - sphere.drag.y) * k));
    sphereDraw();
  });
  const stopDrag = () => { sphere.drag = null; canvas.style.cursor = "grab"; };
  canvas.addEventListener("pointerup", stopDrag);
  canvas.addEventListener("pointercancel", stopDrag);
  canvas.addEventListener("wheel", event => {
    event.preventDefault();
    sphere.fov = Math.max(20 * Math.PI / 180,
      Math.min(110 * Math.PI / 180, sphere.fov * (event.deltaY > 0 ? 1.08 : 0.92)));
    sphereDraw();
  }, { passive: false });
  canvas.addEventListener("dblclick", () => {
    sphere.yaw = 0; sphere.pitch = Math.PI / 2; sphere.fov = 75 * Math.PI / 180;
    sphereDraw();
  });
  window.addEventListener("resize", () => { if (!$("sphereWrap").hidden) sphereDraw(); });
}

// ---- Nadir Patch Editor ---------------------------------------------------
// The same projection the viewer draws with, used backwards: a point on the
// canvas is a ray, and the ray is a latitude and longitude.  A drag selects a
// direction and a width; the server cuts that square out of the full-resolution
// panorama so the patch is not limited by what is on screen.
const patchState = { armed: false, drag: null, entry: null, saved: false };

function sphereRayAt(clientX, clientY) {
  const canvas = $("sphereCanvas");
  const rect = canvas.getBoundingClientRect();
  const dpr = canvas.width / Math.max(1, rect.width);
  const x = (clientX - rect.left) * dpr;
  const y = (clientY - rect.top) * dpr;
  const w = canvas.width, h = canvas.height;
  const focal = (h / 2) / Math.tan(sphere.fov / 2);
  let dx = (x - w / 2) / focal, dy = (y - h / 2) / focal, dz = 1.0;
  const cp = Math.cos(sphere.pitch), sp = Math.sin(sphere.pitch);
  const ny = dy * cp - dz * sp, nz = dy * sp + dz * cp;
  dy = ny; dz = nz;
  const cy = Math.cos(sphere.yaw), sy = Math.sin(sphere.yaw);
  const nx = dx * cy + dz * sy, nz2 = -dx * sy + dz * cy;
  dx = nx; dz = nz2;
  const len = Math.hypot(dx, dy, dz);
  return { lat: Math.asin(dy / len), lon: Math.atan2(dx, dz) };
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
  ctx.strokeStyle = "#7fd1ff";
  ctx.lineWidth = Math.max(2, w / 500);
  ctx.setLineDash([9, 7]);
  ctx.beginPath();
  corners.forEach(([x, y], index) => index ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
  ctx.closePath();
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "#7fd1ff";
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
  return { x: (event.clientX - rect.left) * dpr, y: (event.clientY - rect.top) * dpr, dpr };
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

function patchShowPreview(url) {
  const image = new Image();
  image.onload = () => {
    const canvas = $("patchCanvas");
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    const mask = patchMaskCanvas();
    mask.width = canvas.width;
    mask.height = canvas.height;
    mask.getContext("2d").clearRect(0, 0, mask.width, mask.height);
    patchCtx().drawImage(image, 0, 0);
  };
  image.src = url;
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
  const canvas = $("patchCanvas");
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
  const response = await fetch("/api/patch/paint", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ id: entry.id, mask: mask.toDataURL("image/png") }),
  });
  const result = await response.json();
  if (!response.ok) { setStatus(result.error || "The brush could not fill that."); return; }
  patchShowPreview("/artifact/" + encodeURIComponent(entry.url) + "?t=" + Date.now());
  setStatus("Filled from the surrounding floor. Apply patch when you are happy.");
}

function patchInfoUpdate() {
  const entry = patchState.entry;
  if (!entry) return;
  const pan = ((entry.lon * 180 / Math.PI) + 360) % 360;
  const tilt = entry.lat * 180 / Math.PI;
  const fov = entry.half * 2 * 180 / Math.PI;
  const file = entry.file ? entry.file.split("/").pop() : "";
  $("patchInfo").textContent =
    `Pan ${pan.toFixed(1)}°  ·  Tilt ${tilt.toFixed(1)}°  ·  FOV ${fov.toFixed(1)}°` +
    (file ? `  ·  ${file}` : "") +
    `  ·  corners resize, middle moves`;
}

async function patchReextract() {
  const entry = patchState.entry;
  if (!entry) return;
  const previous = entry.id;
  setStatus("Re-cutting the patch…");
  const response = await fetch("/api/patch/extract", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ lat: entry.lat, lon: entry.lon, half: entry.half }),
  });
  const data = await response.json();
  if (!response.ok) { setStatus(data.error || "Could not re-cut the patch."); return; }
  await fetch("/api/patch/discard", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ id: previous }),
  });
  patchState.entry = data;
  patchButtons();
  patchShowPreview("/artifact/" + encodeURIComponent(data.url) + "?t=" + Date.now());
  patchInfoUpdate();
  sphereDraw();
  setStatus("Patch updated.");
}

function patchButtons() {
  const ready = Boolean(patchState.entry);
  ["patchOpen", "patchUseFile", "patchSave", "patchDiscard", "patchUndo"]
    .forEach(id => {
      const button = $(id);
      if (button) button.disabled = !ready;
    });
  ["patchNew", "patchSavePano"].forEach(id => {
    const button = $(id);
    if (button) button.disabled = false;
  });
  const hint = $("patchHint");
  if (hint) {
    hint.textContent = ready
      ? "Drag a corner to resize, the middle to move. Paint to remove, then Save patch."
      : "Click the floor to place a patch, or drag a box to size it.";
  }
}

function patchClose() {
  // Closing without saving must leave the panorama exactly as it was: opening
  // the editor to look at it, then adding control points instead, is a normal
  // thing to do and must not leave an edit behind.
  if (patchState.entry && !patchState.saved) {
    fetch("/api/patch/discard", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ id: patchState.entry.id }),
    }).catch(() => {});
  }
  patchState.entry = null;
  patchState.saved = false;
  patchButtons();
  $("patchPanel").hidden = true;
  $("patchBox").hidden = true;
  patchState.drag = null;
  sphereDraw();
}

async function patchExtract(a, b) {
  const canvas = $("sphereCanvas");
  const rect = canvas.getBoundingClientRect();
  if (Math.abs(a.x - b.x) < 12 || Math.abs(a.y - b.y) < 12) {
    patchClose();
    setStatus("Drag a bigger box to select a patch area.");
    return;
  }
  const centre = sphereRayAt((a.x + b.x) / 2, (a.y + b.y) / 2);
  const corners = [[a.x, a.y], [b.x, a.y], [a.x, b.y], [b.x, b.y]]
    .map(([x, y]) => sphereRayAt(x, y));
  const toVector = ({ lat, lon }) => [
    Math.cos(lat) * Math.sin(lon), Math.sin(lat), Math.cos(lat) * Math.cos(lon)];
  const c = toVector(centre);
  const half = Math.max(...corners.map(corner => {
    const v = toVector(corner);
    const dot = c[0] * v[0] + c[1] * v[1] + c[2] * v[2];
    return Math.acos(Math.max(-1, Math.min(1, dot)));
  }));
  await patchCreateAt(centre.lat, centre.lon, half);
}

async function patchCreateAt(lat, lon, half) {
  setStatus("Cutting the patch out of the panorama…");
  const response = await fetch("/api/patch/extract", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ lat, lon, half }),
  });
  const data = await response.json();
  if (!response.ok) { setStatus(data.error || "Could not cut a patch."); return; }
  patchState.entry = data;
  patchState.saved = false;
  $("patchPanel").hidden = false;
  $("patchPanel").open = true;
  patchButtons();
  patchButtons();
  patchShowPreview("/artifact/" + encodeURIComponent(data.url) + "?t=" + Date.now());
  patchInfoUpdate();
  $("patchHint").textContent = "Edit it in the editor, save there, then Apply patch. " +
    "Or use Discard to remove it.";
  $("patchPanel").hidden = false;
  $("patchPanel").open = true;
  setStatus("Patch ready to edit.");
}

let panoIdle = null;
function panoResetIdle() {
  const side = document.querySelector("#panoPanel .pano-editor-sidebar");
  if (!side) return;
  side.classList.remove("idle");
  clearTimeout(panoIdle);
  panoIdle = setTimeout(() => {
    if ($("panoPanel").classList.contains("patch-fullscreen")) side.classList.add("idle");
  }, 3000);
}

if ($("panoFullscreen")) {
  $("panoFullscreen").onclick = () => {
    const panel = $("panoPanel");
    const entering = !panel.classList.contains("patch-fullscreen");
    panel.classList.toggle("patch-fullscreen", entering);
    $("panoFullscreen").textContent = entering ? "Exit fullscreen" : "Fullscreen";
    if (entering) {
      if ($("sphereWrap").hidden) sphereSetVisible(true);
      if (patchState.entry) { $("patchPanel").hidden = false; $("patchPanel").open = true; }
    }
    sphereDraw();
    panoResetIdle();
  };
  document.addEventListener("pointermove", panoResetIdle);
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && $("panoPanel").classList.contains("patch-fullscreen")) {
      $("panoFullscreen").click();
    }
  });
}

if ($("nadirPatch")) {
  $("nadirPatch").onclick = () => {
    if ($("sphereWrap").hidden) sphereSetVisible(true);
    sphere.yaw = 0; sphere.pitch = Math.PI / 2; sphereDraw();
    $("patchPanel").hidden = false;
    $("patchPanel").open = true;
    patchButtons();
    patchState.armed = true;
    setStatus("Drag a box over the floor area to edit.");
  };
  const canvas = $("sphereCanvas");
  canvas.addEventListener("pointerdown", event => {
    if (!patchState.armed) return;
    // Without this the viewer also starts its look-around, so the sphere spins
    // under the box and the drag never becomes a patch.
    event.preventDefault();
    event.stopImmediatePropagation();
    patchState.drag = { x: event.clientX, y: event.clientY };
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
    if (patchState.armed || !patchState.entry) return;
    const hit = patchHit(event);
    if (!hit) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    patchDrag = { mode: hit };
    canvas.setPointerCapture(event.pointerId);
  }, true);
  canvas.addEventListener("pointermove", event => {
    if (!patchDrag || !patchState.entry) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    const ray = sphereRayAt(event.clientX, event.clientY);
    if (patchDrag.mode === "move") {
      patchState.entry.lat = ray.lat;
      patchState.entry.lon = ray.lon;
    } else {
      const c = patchBasis(patchState.entry.lat, patchState.entry.lon).c;
      const v = [Math.cos(ray.lat) * Math.sin(ray.lon), Math.sin(ray.lat),
                 Math.cos(ray.lat) * Math.cos(ray.lon)];
      const dot = c[0] * v[0] + c[1] * v[1] + c[2] * v[2];
      patchState.entry.half = Math.max(0.14, Math.min(1.45, Math.acos(Math.max(-1, Math.min(1, dot)))));
    }
    patchInfoUpdate();
    sphereDraw();
  }, true);
  canvas.addEventListener("pointerup", async event => {
    if (!patchDrag) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    patchDrag = null;
    await patchReextract();
  }, true);

  $("patchClose").onclick = patchClose;
  $("patchDiscard").onclick = async () => {
    if (patchState.entry) {
      await fetch("/api/patch/discard", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({ id: patchState.entry.id }),
      });
    }
    patchClose();
    setStatus("Patch discarded.");
  };
  $("patchSave").onclick = async () => {
    setStatus("Putting the patch back into the panorama…");
    const response = await fetch("/api/patch/save", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({}),
    });
    const data = await response.json();
    if (!response.ok) { setStatus(data.error || "Could not apply the patch."); return; }
    patchState.saved = true;
    // A live render queued before Apply would otherwise finish afterwards and
    // rewrite the panorama; the server reapplies the patch too, but there is
    // no reason to pay for that render at all.
    if (livePreviewTimer) { clearTimeout(livePreviewTimer); livePreviewTimer = null; }
    livePreviewQueued = false;
    patchClose();
    // Redraw from the server's own state: the flat picture and the 360 view
    // each hold a decoded copy, and replacing the file behind their backs left
    // both showing the old pixels.
    // Reload the panorama itself rather than the whole page state: the 360
    // view holds a decoded copy, and only a fresh image plus a redraw after it
    // loads shows the patch.
    showPanoramaOverlay = false;
    panoramaDisplayChosen = true;
    try {
      const fresh = await (await fetch("/api/state")).json();
      const name = fresh.panorama || panoramaBase || "panorama.jpg";
      panoramaBase = name;
      panoramaOverlay = fresh.panorama_overlay || "";
      const image = $("panoImg");
      const url = "/artifact/" + encodeURIComponent(name) + "?t=" + Date.now();
      sphere.source = null;
      image.addEventListener("load", () => {
        sphere.source = null;
        if (!$("sphereWrap").hidden) sphereDraw();
      }, {once: true});
      image.src = url;
    } catch (error) {
      sphere.source = null;
      sphereDraw();
    }
    if (data.adopted) {
      setStatus(`Applied — used ${data.adopted} as the patch.`);
    } else if (data.edited === false) {
      setStatus("Applied, but the patch file was never changed, so the picture "
                + "is the same. If your editor saved a copy elsewhere, press "
                + "\"Use edited file…\" and choose it.");
    } else {
      setStatus("Patch applied to the panorama. Look at the nadir to check it.");
    }
  };
  const patchCanvasEl = $("patchCanvas");
  let brushDown = false, brushLast = null;
  const brushRadius = point => (Number($("patchBrush").value) || 34) / 2 * point.scale;
  patchCanvasEl.addEventListener("pointerdown", event => {
    if (!patchState.entry) return;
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
  $("patchUndo").onclick = () => patchReextract();

  $("patchNew").onclick = () => {
    if ($("sphereWrap").hidden) sphereSetVisible(true);
    sphere.yaw = 0; sphere.pitch = Math.PI / 2; sphereDraw();
    patchState.armed = true;
    $("sphereCanvas").style.cursor = "crosshair";
    setStatus("Click the floor to place a patch, or drag to size it.");
  };
  $("patchSavePano").onclick = () => {
    // Same path as Save Finished Panorama: the patch is already in the
    // panorama on disk, so this is the last step of the workflow, not a
    // re-render.
    const save = $("save");
    if (save && !save.disabled) {
      save.click();
      setStatus("Choose where to write the edited panorama.");
    } else {
      setStatus("Stitch a panorama before saving it.");
    }
  };
  $("patchUseFile").onclick = async () => {
    const entry = patchState.entry;
    if (!entry) return;
    setStatus("Choose the file your editor saved…");
    const chooser = await fetch("/api/choose-file", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ path: "" }),
    });
    const picked = await chooser.json();
    if (!chooser.ok) { setStatus(picked.error || "No file was chosen."); return; }
    const response = await fetch("/api/patch/replace", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ id: entry.id, path: picked.path }),
    });
    const result = await response.json();
    if (!response.ok) { setStatus(result.error || "That file could not be used."); return; }
    patchShowPreview("/artifact/" + encodeURIComponent(entry.url) + "?t=" + Date.now());
    setStatus("Edited patch loaded. Press Apply patch to put it into the panorama.");
  };
  $("patchOpen").onclick = async () => {
    const editor = $("patchEditor") ? $("patchEditor").value : "";
    const response = await fetch("/api/patch/open", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ id: patchState.entry ? patchState.entry.id : "", editor }),
    });
    const data = await response.json();
    const patchPath = patchState.entry ? patchState.entry.file : "";
    setStatus(response.ok
      ? `Opened ${patchPath}. Save back over that file, then Apply patch — or if `
        + `your editor saves a copy elsewhere, use "Use edited file…" to bring it in.`
      : (data.error || "Could not open the editor."));
  };
}

function showProgress(title, detail, percent = 0, cancellable = false) {
  $("progressTitle").textContent = title;
  $("progressDetail").textContent = detail;
  const value = Math.max(0, Math.min(100, Number(percent) || 0));
  $("progressFill").style.width = `${value}%`;
  $("progressPercent").textContent = `${Math.round(value)}%`;
  $("cancelProgress").hidden = !cancellable;
  $("cancelProgress").disabled = false;
  $("progressModal").classList.add("visible");
  if (!progressTimer) {
    progressStartedAt = Date.now();
    progressTick();
    progressTimer = setInterval(progressTick, 1000);
  }
}

let appDialogResolve = null;
function appDialogClose(result) {
  const dialog = $("appDialog");
  if (dialog) dialog.hidden = true;
  if (appDialogResolve) {
    const resolve = appDialogResolve;
    appDialogResolve = null;
    resolve(result);
  }
}
function showAppDialog(title, message) {
  const dialog = $("appDialog");
  if (!dialog) { window.alert(message); return; }
  $("appDialogTitle").textContent = title || "Panostitch";
  $("appDialogMessage").textContent = message || "";
  if ($("appDialogCancel")) $("appDialogCancel").hidden = true;
  dialog.hidden = false;
  $("appDialogOk").focus();
}
function showAppConfirm(title, message) {
  return new Promise(resolve => {
    const dialog = $("appDialog");
    if (!dialog) { resolve(window.confirm(message)); return; }
    appDialogResolve = resolve;
    $("appDialogTitle").textContent = title || "Panostitch";
    $("appDialogMessage").textContent = message || "";
    if ($("appDialogCancel")) $("appDialogCancel").hidden = false;
    dialog.hidden = false;
    $("appDialogOk").focus();
  });
}
if ($("appDialogOk")) $("appDialogOk").onclick = () => appDialogClose(true);
if ($("appDialogCancel")) $("appDialogCancel").onclick = () => appDialogClose(false);
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && $("appDialog") && !$("appDialog").hidden) appDialogClose(false);
});

function updateProgress(data) {
  if (data.status !== "running") {
    hideProgress();
    return;
  }
  if (livePreviewInFlight) {
    setStatus(data.message || "Updating the Panorama Stitch Map…");
    return;
  }
  showProgress(data.operation || "Working…", data.message || "Working…", data.progress ?? 0,
               true);
}
enableProgressDrag();
function hideProgress() {
  if (progressTimer) {
    clearInterval(progressTimer);
    progressTimer = null;
    progressStartedAt = 0;
  }
  $("progressStatus").textContent = "Panostitch is working";
  $("progressModal").classList.remove("visible");
  $("cancelProgress").hidden = true;
  $("cancelProgress").disabled = false;
}
function showAbout() {
  const dialog = $("aboutDialog");
  if (dialog && typeof dialog.showModal === "function") dialog.showModal();
}
function clearAlignmentResults() {
  if (livePreviewTimer) { clearTimeout(livePreviewTimer); livePreviewTimer = null; }
  previewInFlight = false; livePreviewInFlight = false; livePreviewQueued = false;
  reports = []; selectedIndex = -1; $("pairList").innerHTML = ""; $("pairTable").hidden = true;
  $("viewerEmpty").hidden = false; $("viewerImg").hidden = true; $("viewerImg").removeAttribute("src");
  $("controlEditor").hidden = true; $("panoEmpty").hidden = false; $("panoEmpty").textContent = "A panorama will appear here after stitching."; $("panoImg").hidden = true; $("panoImg").removeAttribute("src");
  panoramaBase = ""; panoramaOverlay = ""; showPanoramaOverlay = false; panoramaDisplayChosen = false; $("panoMapToggle").disabled = true; $("panoMapToggle").textContent = "Show stitch map";
  $("alignmentResults").hidden = false; $("panoPanel").hidden = false;
  $("postAlignActions").hidden = false;
  $("verified").textContent = "—"; $("best").textContent = "—"; $("result").textContent = "—"; $("result").className = ""; $("optimizer").textContent = "—";
  needsOptimization = false; editorDirty = false; $("preview").textContent = "Stitch Image"; $("save").disabled = true; $("openViewer").disabled = true; $("controlEditorButton").disabled = true; if ($("mergeImages")) if ($("mergeImages")) $("mergeImages").disabled = true; $("editorMerge").disabled = true;
  editorLeftIndex = -1; editorRightIndex = -1; editorControlPoints = []; pendingPoint = null; editorZoom = 0.14; editorFit = false;
}
function resetView() { sourceEntries = []; removedSources.clear(); manualPoints = {}; pendingProject = null; clearAlignmentResults(); updateProjectSteps(); $("sourceImages").innerHTML = ""; $("sourceStatus").textContent = "No images loaded."; $("images").textContent = "—"; $("preview").disabled = true; setStatus("View reset."); }
// "Reset view" used to clear only the browser.  The server kept the loaded
// project and the recovery file, so the next poll or reload brought the old
// images back.  This clears the server session first, then the browser.
async function resetEverything() {
  const response = await fetch("/api/new-project", {method:"POST", headers:{"Content-Type":"application/json"}, body:"{}"});
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    setStatus(error.error || "Could not reset. Finish or cancel the current operation first.");
    return;
  }
  resetView();
  resetSteps();
  $("preview").disabled = true; $("openViewer").disabled = true;
  $("controlEditorButton").disabled = true; $("maskButton").disabled = true;
  $("save").disabled = true; if ($("mergeImages")) if ($("mergeImages")) $("mergeImages").disabled = true;
  $("path").value = ""; folderSelected = false;
  setProjectSettings({}); $("savePath").value = DEFAULT_SAVE;
  $("recoveryBar").hidden = true;
  setStatus("View reset. Choose an image folder to begin.");
}
function projectNumber(id, fallback) {
  const value = Number.parseFloat($(id).value);
  return Number.isFinite(value) ? value : fallback;
}
function resolvedCaptureLayout() {
  const chosen = $("captureLayout").value;
  if (chosen !== "auto") return chosen;
  const count = sourceEntries.length;
  return [6, 8, 9, 10].includes(count) ? "ring6_zenith_nadir" : "custom";
}
function appearanceValue(mainId) {
  const pair = panoSettingPairs.find(([, main]) => main === mainId);
  const pano = pair ? $(pair[0]) : null;
  const main = $(mainId);
  if (pano && pano.offsetParent !== null) {
    return pano.type === "checkbox" ? pano.checked : pano.value;
  }
  return main.type === "checkbox" ? main.checked : main.value;
}
function projectSnapshot() {
  const saved = pendingProject || {};
  const selected = selectedSourceNames();
  const excluded = sourceEntries.length
    ? sourceEntries.filter(source => removedSources.has(source.name)).map(source => source.name)
    : (saved.excluded_images || []);
  return {
    ...saved,
    format: "panostitch-project",
    version: 3,
    image_folder: $("path").value.trim(),
    excluded_images: excluded,
    image_order: selected.length ? selected : (saved.image_order || []),
    settings: {
      lens_model: $("lensModel").value,
      surface: $("surface").value,
      capture_layout: resolvedCaptureLayout(),
      work_megapix: Number($("detectRes").value) || 1.5,
      cpu_threads: Number($("cpuThreads") ? $("cpuThreads").value : 0),
      output_full: $("outputRes") ? $("outputRes").value === "full" : false,
      patch_editor: $("patchEditor").value || "photocraft",
      viewer: $("viewerSelect") ? $("viewerSelect").value : "",
      ratio: projectNumber("ratio", 0.75),
      ransac_thresh_px: projectNumber("ransac", 3.0),
      min_inliers: Math.round(projectNumber("minInliers", 30)),
      exposure_compensation: appearanceValue("exposureCompensation"),
      image_exposure_ev: imageExposureEv,
      find_optimum_seams: $("findOptimumSeams").checked,
      blend_bands: Math.round(projectNumber("blendBands", 4)),
      tone_mapping: appearanceValue("toneMapping"),
      tone_brightness: projectNumber("toneBrightness", 0.20),
      tone_shadow_boost: projectNumber("toneShadows", 0.18),
      tone_highlight_reduce: projectNumber("toneHighlights", 0.12),
      tone_compression: projectNumber("toneCompression", 0.15),
      white_balance: appearanceValue("whiteBalance"),
      post_process: appearanceValue("postProcess"),
      post_exposure_ev: projectNumber("postExposure", 0.0),
      post_saturation: projectNumber("postSaturation", 1.0),
    },
    manual_points: manualPoints,
    save_path: $("savePath").value.trim(),
  };
}
async function loadEditors() {
  try {
    const response = await fetch("/api/editors");
    const data = await response.json();
    const select = $("patchEditor");
    const chosen = select.value || (pendingProject && pendingProject.settings && pendingProject.settings.patch_editor) || "";
    select.innerHTML = "";
    (data.editors || []).forEach(editor => {
      const option = document.createElement("option");
      option.value = editor.id;
      option.textContent = editor.name;
      select.appendChild(option);
    });
    if (chosen && [...select.options].some(o => o.value === chosen)) select.value = chosen;
  } catch (error) {
    $("patchEditor").innerHTML = '<option value="">Unavailable</option>';
  }
}
async function loadViewers() {
  const select = $("viewerSelect");
  if (!select) return;
  try {
    const response = await fetch("/api/viewers");
    const data = await response.json();
    const chosen = select.value
      || (pendingProject && pendingProject.settings && pendingProject.settings.viewer) || "";
    select.innerHTML = "";
    (data.viewers || []).forEach(viewer => {
      const option = document.createElement("option");
      option.value = viewer.id;
      option.textContent = viewer.name;
      select.appendChild(option);
    });
    if (chosen && [...select.options].some(o => o.value === chosen)) select.value = chosen;
  } catch (error) {
    select.innerHTML = '<option value="">Unavailable</option>';
  }
}
async function loadSystemInfo() {
  const option = $("outputRes") ? $("outputRes").querySelector('option[value="full"]') : null;
  if (!option) return;
  try {
    // Native output is composed in bands, so its working set is a strip,
    // not the whole 112 MP panorama.  The old 16 GB warning described the
    // all-in-memory path and is no longer the constraint.
    option.textContent = "Full resolution — about 112 MP, banded render (about 3.5 GB, slower)";
  } catch (error) { /* leave the plain label */ }
}
loadEditors();
loadViewers();
loadSystemInfo();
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
  $("surface").value = values.surface || "spherical";
  $("captureLayout").value = values.capture_layout || "auto";
  $("detectRes").value = String(values.work_megapix ?? 1.5);
  if ($("cpuThreads")) $("cpuThreads").value = String(values.cpu_threads ?? 0);
  if ($("outputRes")) $("outputRes").value = values.output_full ? "full" : "preview";
  if (values.patch_editor && $("patchEditor")) {
    $("patchEditor").value = values.patch_editor;
  }
  if (values.viewer && $("viewerSelect")) {
    $("viewerSelect").value = values.viewer;
  }
  $("layoutHint").hidden = $("captureLayout").value !== "custom";
  $("ratio").value = values.ratio ?? 0.75;
  $("ransac").value = values.ransac_thresh_px ?? 3.0;
  $("minInliers").value = values.min_inliers ?? 30;
  // The code default is on, so the interface must agree; defaulting it off here
  // silently disabled the gain solve for new projects.
  $("exposureCompensation").checked = values.exposure_compensation ?? true;
  $("findOptimumSeams").checked = values.find_optimum_seams ?? true;
  $("blendBands").value = values.blend_bands ?? 4;
  $("toneMapping").checked = values.tone_mapping ?? true;
  $("toneBrightness").value = values.tone_brightness ?? 0.20;
  $("toneShadows").value = values.tone_shadow_boost ?? 0.18;
  $("toneHighlights").value = values.tone_highlight_reduce ?? 0.12;
  $("toneCompression").value = values.tone_compression ?? 0.15;
  $("whiteBalance").checked = values.white_balance ?? false;
  $("postProcess").checked = values.post_process ?? true;
  $("postExposure").value = values.post_exposure_ev ?? 0.0;
  $("postSaturation").value = values.post_saturation ?? 1.0;
  imageExposureEv = {...(values.image_exposure_ev || {})};
  if ($("imageExposureList")) renderImageExposure();
  syncPanoControlsFromMain();
}
const panoSettingPairs = [
  ["panoExposureCompensation", "exposureCompensation"],
  ["panoFindOptimumSeams", "findOptimumSeams"],
  ["panoBlendBands", "blendBands"],
  ["panoToneMapping", "toneMapping"],
  ["panoToneBrightness", "toneBrightness"],
  ["panoToneShadows", "toneShadows"],
  ["panoToneHighlights", "toneHighlights"],
  ["panoToneCompression", "toneCompression"],
  ["panoWhiteBalance", "whiteBalance"],
  ["panoPostProcess", "postProcess"],
  ["panoPostExposure", "postExposure"],
  ["panoPostSaturation", "postSaturation"],
];
// A colour control should change the panorama as it moves.  With the stitched
// panorama in memory that is a half-second render, so it runs live; without it
// the only honest option is to ask for a stitch first.
function liveAppearance() {
  if (!panoramaBase) {
    setStatus("Stitch the panorama first: colour changes then apply instantly.");
    return;
  }
  scheduleLivePreview(180, "appearance");
}
function syncPanoControlsFromMain() {
  panoSettingPairs.forEach(([panoId, mainId]) => {
    const pano = $(panoId), main = $(mainId);
    if (!pano || !main) return;
    if (pano.type === "checkbox") pano.checked = main.checked;
    else pano.value = main.value;
  });
  updatePanoValueLabels();
}
function syncMainSettingsFromPano() {
  panoSettingPairs.forEach(([panoId, mainId]) => {
    const pano = $(panoId), main = $(mainId);
    if (!pano || !main) return;
    if (main.type === "checkbox") main.checked = pano.checked;
    else main.value = pano.value;
  });
  updatePanoValueLabels();
}
function updatePanoValueLabels() {
  document.querySelectorAll("output[data-value-for]").forEach(output => {
    const control = $(output.dataset.valueFor);
    if (control) output.textContent = Number.isFinite(Number(control.value))
      ? Number(control.value).toFixed(2)
      : control.value;
  });
}
function setPanoMapVisible(visible) {
  panoramaDisplayChosen = true;
  showPanoramaOverlay = Boolean(visible && panoramaOverlay);
  $("panoMapToggle").textContent = showPanoramaOverlay ? "Show panorama" : "Show stitch map";
  const stateImage = $("panoImg");
  if (stateImage && (panoramaBase || panoramaOverlay)) {
    const name = showPanoramaOverlay ? panoramaOverlay : panoramaBase;
    // The 360 view holds its own decoded copy of whichever image was showing,
    // so swapping the file is not enough: the sphere has to be told to reload
    // and redraw, or the red lines stay (or never appear) whichever way the
    // box is ticked.
    sphere.source = null;
    const redraw = () => {
      sphere.source = null;
      if (!$("sphereWrap").hidden) sphereDraw();
    };
    stateImage.addEventListener("load", redraw, {once: true});
    stateImage.src = "/artifact/" + encodeURIComponent(name) + "?t=" + Date.now();
    if (!$("sphereWrap").hidden) redraw();
  }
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
  $("savePath").value = project.save_path || DEFAULT_SAVE;
  setProjectSettings(project.settings);
  folderSelected = Boolean($("path").value.trim());
  if (!folderSelected) { setStatus("Project opened, but it has no image folder."); return; }
  setStatus(`Project opened. Loading images from ${$("path").value}…`);
  loadCurrentFolder();
}
async function paintedMaskCount() {
  try {
    const data = await (await fetch("/api/masks")).json();
    return (data.masked || []).length;
  } catch (error) { return 0; }
}
async function newProject() {
  const painted = await paintedMaskCount();
  if (painted) {
    if (!(await showAppConfirm("Start a new project", `You have painted masks on ${painted} image(s). They are only kept if you save the project first. Start a new project and lose them?`))) return;
  } else if (!(await showAppConfirm("Start a new project", "Start a new project? Unsaved project settings and alignment results will be cleared, but image files will not be deleted."))) return;
  const response = await fetch("/api/new-project", {method:"POST", headers:{"Content-Type":"application/json"}, body:"{}"});
  const data = await response.json();
  if (!response.ok) { setStatus(data.error || "Finish or cancel the current operation first."); return; }
  resetView();
  resetSteps();
  $("preview").disabled = true; $("openViewer").disabled = true;
  $("controlEditorButton").disabled = true; $("maskButton").disabled = true;
  $("save").disabled = true; if ($("mergeImages")) if ($("mergeImages")) $("mergeImages").disabled = true;
  $("path").value = ""; folderSelected = false;
  setProjectSettings({}); $("savePath").value = DEFAULT_SAVE;
  setStatus("New project ready. Choose an image folder to begin.");
}

// ---- diagnostics -----------------------------------------------------------
// I cannot see this page, so it reports its own errors and the clicks that
// matter.  Everything lands in the app's state folder and can be read back
// from /api/ui-log.
function uiLog(level, message) {
  try {
    fetch("/api/ui-log", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({level: level, message: String(message).slice(0, 2000)}),
      keepalive: true,
    }).catch(() => {});
  } catch (error) { /* never let logging break the page */ }
}
window.addEventListener("error", event => {
  uiLog("error", `${event.message} @ ${event.filename || "?"}:${event.lineno || 0}`);
});
window.addEventListener("unhandledrejection", event => {
  uiLog("promise", String((event.reason && (event.reason.stack || event.reason.message)) || event.reason));
});
uiLog("info", "page loaded " + location.href);

function setStatus(text) {
  const value = String(text || "");
  $("status").textContent = value;
  $("status").hidden = !value || value === "Ready.";
}
function renderSourceCards() {
  updateProjectSteps();
  const sources = sourceEntries.filter(source => !removedSources.has(source.name));
  $("images").textContent = sources.length || "—";
  $("sourceStatus").textContent = sourceEntries.length
    ? `${sources.length} selected of ${sourceEntries.length} loaded. Drag the thumbnails to set the capture order.`
    : "No images loaded.";
  // Number the images that are still in the project, 1..N.  Removing one
  // used to leave a gap, so deleting the first of eleven left a set labelled
  // 2..11, which then disagreed with the pair labels the server reports.
  let nextNumber = 0;
  sourceEntries.forEach(item => {
    if (!removedSources.has(item.name)) item.index = ++nextNumber;
  });
  const grid = $("sourceImages"); grid.innerHTML = "";
  if (!sources.length) {
    grid.innerHTML = '<div class="viewer empty">All loaded images have been removed from this project.</div>';
    return;
  }
  sources.forEach(source => {
    const card = document.createElement("div"); card.className = "source-card";
    card.draggable = true;
    card.ondragstart = event => {
      draggedSourceName = source.name;
      event.dataTransfer.effectAllowed = "move";
      event.dataTransfer.setData("text/plain", source.name);
      card.classList.add("dragging");
    };
    card.ondragend = () => { draggedSourceName = ""; card.classList.remove("dragging"); };
    card.ondragover = event => { event.preventDefault(); event.dataTransfer.dropEffect = "move"; };
    card.ondrop = event => {
      event.preventDefault();
      const fromName = draggedSourceName || event.dataTransfer.getData("text/plain");
      if (!fromName || fromName === source.name) return;
      const from = sourceEntries.findIndex(item => item.name === fromName);
      const to = sourceEntries.findIndex(item => item.name === source.name);
      if (from < 0 || to < 0) return;
      const reordered = [...sourceEntries];
      const [moved] = reordered.splice(from, 1);
      reordered.splice(to, 0, moved);
      reordered.forEach((item, index) => { item.index = index + 1; });
      sourceEntries = reordered;
      manualPoints = {};
      pendingPoint = null;
      clearAlignmentResults();
      renderSourceCards();
      setStatus("Image order updated. The confirmed order will be used for alignment and pair labels.");
      scheduleRecoveryCheckpoint();
    };
    const img = document.createElement("img"); img.src = "/artifact/" + encodeURIComponent(source.thumbnail) + "?t=" + Date.now(); img.alt = source.name;
    const number = document.createElement("span"); number.className = "source-number"; number.textContent = source.index;
    const remove = document.createElement("button"); remove.type = "button"; remove.className = "source-remove"; remove.textContent = "×"; remove.title = `Remove image ${source.index}`; remove.setAttribute("aria-label", `Remove image ${source.index}`);
    remove.onclick = () => { removedSources.add(source.name); manualPoints = {}; pendingPoint = null; clearAlignmentResults(); $("preview").disabled = true; renderSourceCards(); setStatus(`${source.name} removed from this project. Previous alignment results were cleared; the original file was not deleted.`); scheduleRecoveryCheckpoint(); };
    card.append(img, number, remove); grid.appendChild(card);
  });
}
function renderImageExposure() {
  const host = $("imageExposureList");
  if (!host) return;
  host.innerHTML = "";
  sourceEntries.forEach((source, index) => {
    const row = document.createElement("label");
    row.className = "image-exposure";
    const name = document.createElement("span");
    name.textContent = String(index + 1);
    const input = document.createElement("input");
    input.type = "range"; input.min = "-2"; input.max = "2"; input.step = "0.05";
    input.value = String(Number(imageExposureEv[index] ?? 0));
    const out = document.createElement("output");
    out.textContent = `${Number(input.value).toFixed(2)} EV`;
    input.oninput = () => {
      imageExposureEv[index] = Number(input.value);
      out.textContent = `${Number(input.value).toFixed(2)} EV`;
      // Exposure is a gain change, not a geometry change: reuse the solved
      // seam masks and re-blend.  A "render" re-cut the seams and took about
      // ten seconds per adjustment, which made the sliders unusable.
      scheduleLivePreview(120, "appearance_fast");
    };
    input.onchange = () => {
      // Released: replace the provisional one-band blend with the exact one.
      scheduleLivePreview(0, "appearance");
    };
    row.append(name, input, out);
    host.append(row);
  });
  const reset = $("imageExposureReset");
  if (reset) reset.onclick = () => {
    imageExposureEv = {};
    renderImageExposure();
    scheduleLivePreview(180, "appearance");
  };
}
function renderSources(data) {
  if (!recoveryApplied && data.project) {
    recoveryApplied = true;
    pendingProject = data.project;
    if (!Object.keys(manualPoints).length) manualPoints = data.project.manual_points || {};
    $("path").value = data.project.image_folder || $("path").value;
    $("savePath").value = data.project.save_path || $("savePath").value;
    setProjectSettings(data.project.settings || {});
    folderSelected = Boolean($("path").value.trim());
  }
  if (Array.isArray(data.source_images)) sourceEntries = data.source_images;
  // Do not clear removedSources here: this runs on every status poll, so it
  // used to bring an image the user had just removed straight back.  The
  // removal is reset deliberately by a folder load, a project open or Reset.
  if (pendingProject) {
    removedSources = new Set(pendingProject.excluded_images || []);
    if (!Object.keys(manualPoints).length) manualPoints = pendingProject.manual_points || {};
    const savedOrder = pendingProject.image_order || [];
    if (savedOrder.length) {
      const byName = new Map(sourceEntries.map(source => [source.name, source]));
      const ordered = savedOrder.map(name => byName.get(name)).filter(Boolean);
      sourceEntries.forEach(source => { if (!savedOrder.includes(source.name)) ordered.push(source); });
      ordered.forEach((source, index) => { source.index = index + 1; });
      sourceEntries = ordered;
    }
    pendingProject = null;
  }
  $("images").textContent = data.images ?? sourceEntries.length ?? "—";
  $("maskButton").disabled = !hasAlignment(data);
  updateMaskBadge(data.masked_images || []);
  renderSourceCards();
  renderImageExposure();
}
function selectedSourceNames() {
  return sourceEntries.filter(source => !removedSources.has(source.name)).map(source => source.name);
}
function showSelected() {
  const chosen = reports[selectedIndex];
  if (chosen && !chosen.verified) {
    // No overlay image is written for an unverified pair; a broken image icon
    // said nothing useful about why.
    $("viewerImg").hidden = true;
    $("viewerEmpty").hidden = false;
    $("viewerEmpty").textContent =
      "This pair was not verified, so it has no overlay. Add manual control points if these images should overlap.";
    $("viewHint").textContent = "not verified";
    return;
  }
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
    sourceEntries.forEach(source => {
      if (removedSources.has(source.name)) return;
      // Image numbers, not list positions.  Removing a frame leaves a gap in
      // the list, and the alignment results are keyed by image number, so the
      // two stop agreeing the moment anything is deleted.
      const imageIndex = source.index - 1;
      const button = document.createElement("button");
      button.className = "image-choice" + ((side === "left" ? editorLeftIndex : editorRightIndex) === imageIndex ? " active" : "");
      button.title = source.name;
      const image = document.createElement("img");
      image.src = "/artifact/" + encodeURIComponent(source.thumbnail) + "?t=" + Date.now();
      image.alt = source.name;
      const number = document.createElement("span");
      number.textContent = source.index;
      button.append(image, number);
      button.onclick = () => {
        if (side === "left") editorLeftIndex = imageIndex;
        else editorRightIndex = imageIndex;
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
  return editorPointFromClient(image, event.clientX, event.clientY);
}
function editorPointFromClient(image, clientX, clientY) {
  const rect = image.getBoundingClientRect();
  return [
    Math.max(0, Math.min(image.naturalWidth,
      (clientX - rect.left) * image.naturalWidth / rect.width)),
    Math.max(0, Math.min(image.naturalHeight,
      (clientY - rect.top) * image.naturalHeight / rect.height)),
  ];
}
function editorPairKey() {
  return `${Math.min(editorLeftIndex, editorRightIndex)}-${Math.max(editorLeftIndex, editorRightIndex)}`;
}
function editorPointForSide(point, side) {
  if (editorLeftIndex < editorRightIndex) return side === "left" ? point.left : point.right;
  return side === "left" ? point.right : point.left;
}
function scheduleRecoveryCheckpoint(markRecoveryPending = true) {
  clearTimeout(checkpointTimer);
  checkpointTimer = setTimeout(() => { persistRecoveryCheckpoint(false, markRecoveryPending); }, 250);
}
async function persistRecoveryCheckpoint(waitForCompletion = false, markRecoveryPending = true) {
  const request = fetch("/api/checkpoint", {
    method:"POST", headers:{"Content-Type":"application/json"},
    body:JSON.stringify({manual_points: manualPoints, project: projectSnapshot(), recovery_pending: Boolean(markRecoveryPending || editorDirty)}),
  }).then(async response => {
    if (!response.ok) throw new Error((await response.json()).error || "Checkpoint failed");
    return true;
  }).catch(error => {
    if (waitForCompletion) setStatus(`Local recovery checkpoint failed: ${error.message}`);
    return false;
  });
  checkpointInFlight = request;
  const result = await request;
  if (checkpointInFlight === request) checkpointInFlight = null;
  return result;
}
function markEditorNeedsOptimization(message) {
  editorDirty = true;
  needsOptimization = true;
  $("preview").disabled = true;
  $("preview").textContent = "Stitch Image";
  if ($("mergeImages")) if ($("mergeImages")) $("mergeImages").disabled = false;
  $("editorMerge").disabled = false;
  $("save").disabled = true;
  $("openViewer").disabled = true;
  if (message) $("editorStatus").textContent = message;
  scheduleRecoveryCheckpoint();
  clearTimeout(manualPointBroadcastTimer);
  manualPointBroadcastTimer = setTimeout(() => {
    broadcastSession({type: "manual-points", manualPoints});
  }, 120);
}
function updateManualPoint(side, manualNumber, point) {
  const key = editorPairKey();
  const values = manualPoints[key] && manualPoints[key][manualNumber - 1];
  if (!values) return;
  const canonicalSide = editorLeftIndex < editorRightIndex
    ? side
    : (side === "left" ? "right" : "left");
  if (canonicalSide === "left") {
    values[0] = point[0]; values[1] = point[1];
  } else {
    values[2] = point[0]; values[3] = point[1];
  }
  const marker = editorControlPoints.find(candidate => candidate.manual === manualNumber);
  if (marker) {
    if (canonicalSide === "left") marker.left = [point[0], point[1]];
    else marker.right = [point[0], point[1]];
  }
  markStep(6); markEditorNeedsOptimization(`Moved M${manualNumber}. Click Refine Image when all control points are ready.`);
  renderEditorPoints();
}
const EDITOR_DRAG_THRESHOLD_PX = 5;
function editorPointerMoved(startX, startY, event) {
  return Math.hypot(event.clientX - startX, event.clientY - startY) >= EDITOR_DRAG_THRESHOLD_PX;
}
function setPendingEditorPoint(point) {
  pendingPoint = {index: editorLeftIndex, point};
  renderEditorPoints();
  $("editorStatus").textContent = "Left point marked M?. Click the exact matching feature in the right image to save the pair.";
}
function startManualDrag(side, manualNumber, event) {
  event.preventDefault();
  event.stopPropagation();
  const image = $(side === "left" ? "editorLeftImg" : "editorRightImg");
  if (!image || !image.naturalWidth) return;
  const startX = event.clientX;
  const startY = event.clientY;
  let moved = false;
  const move = moveEvent => {
    if (!draggingManual) return;
    if (!moved && !editorPointerMoved(startX, startY, moveEvent)) return;
    const point = editorPointFromClient(image, moveEvent.clientX, moveEvent.clientY);
    moved = true;
    updateManualPoint(side, manualNumber, point);
  };
  const end = endEvent => {
    window.removeEventListener("pointermove", move);
    window.removeEventListener("pointerup", end);
    draggingManual = null;
    if (!moved && pendingPoint && side === "right") {
      commitPendingEditorPoint(editorPointFromClient(image, endEvent.clientX, endEvent.clientY));
    } else if (!moved && !pendingPoint && side === "left") {
      // Clicking an existing manual marker must start a new pair just as
      // clicking an automatic marker does; otherwise, once a few points are
      // placed over the same features, the next left click silently does
      // nothing and the right click never produces its pin.
      setPendingEditorPoint(editorPointFromClient(image, endEvent.clientX, endEvent.clientY));
    } else if (!moved) {
      renderEditorPoints();
    }
  };
  draggingManual = {side, manualNumber};
  window.addEventListener("pointermove", move);
  window.addEventListener("pointerup", end, {once:true});
}
function saveAutomaticEdit(point) {
  if (!point || point.manual) return;
  const key = editorPairKey();
  manualPoints[key] = manualPoints[key] || [];
  const values = [point.left[0], point.left[1], point.right[0], point.right[1]];
  manualPoints[key].push(values);
  const manualNumber = manualPoints[key].length;
  point.manual = manualNumber;
  point.autoEdited = true;
  markStep(6); markEditorNeedsOptimization(`Saved edited automatic point ${manualNumber}. Click Refine Image when all control points are ready.`);
  renderEditorPoints();
}
function startAutomaticDrag(side, point, event) {
  event.preventDefault();
  event.stopPropagation();
  const image = $(side === "left" ? "editorLeftImg" : "editorRightImg");
  if (!image || !image.naturalWidth) return;
  const startX = event.clientX;
  const startY = event.clientY;
  let moved = false;
  const move = moveEvent => {
    if (!moved && !editorPointerMoved(startX, startY, moveEvent)) return;
    const next = editorPointFromClient(image, moveEvent.clientX, moveEvent.clientY);
    moved = true;
    const canonicalSide = editorLeftIndex < editorRightIndex
      ? side
      : (side === "left" ? "right" : "left");
    point[canonicalSide] = next;
    renderEditorPoints();
  };
  const end = endEvent => {
    window.removeEventListener("pointermove", move);
    window.removeEventListener("pointerup", end);
    if (moved) saveAutomaticEdit(point);
    else if (pendingPoint && side === "right") {
      commitPendingEditorPoint(editorPointFromClient(image, endEvent.clientX, endEvent.clientY));
    } else if (!moved && !pendingPoint && side === "left") {
      setPendingEditorPoint(editorPointFromClient(image, endEvent.clientX, endEvent.clientY));
    } else {
      renderEditorPoints();
    }
  };
  window.addEventListener("pointermove", move);
  window.addEventListener("pointerup", end, {once:true});
}
function commitPendingEditorPoint(rightPoint) {
  if (!pendingPoint || !rightPoint) return false;
  const leftPoint = pendingPoint.point;
  const a = Math.min(editorLeftIndex, editorRightIndex);
  const b = Math.max(editorLeftIndex, editorRightIndex);
  const values = editorLeftIndex < editorRightIndex
    ? [leftPoint[0], leftPoint[1], rightPoint[0], rightPoint[1]]
    : [rightPoint[0], rightPoint[1], leftPoint[0], leftPoint[1]];
  const key = `${a}-${b}`;
  manualPoints[key] = manualPoints[key] || [];
  manualPoints[key].push(values);
  const manualNumber = manualPoints[key].length;
  pendingPoint = null;
  markStep(6); markEditorNeedsOptimization(`Saved M${manualNumber}. Click Refine Image when all control points are ready.`);
  editorControlPoints.push({
    left: editorLeftIndex < editorRightIndex ? [values[0], values[1]] : [values[2], values[3]],
    right: editorLeftIndex < editorRightIndex ? [values[2], values[3]] : [values[0], values[1]],
    manual: manualNumber,
  });
  renderEditorPoints();
  setStatus("Manual control point added. Click Refine Image after finishing your edits."); markStep(6);
  const total = Object.values(manualPoints).reduce(
    (count, list) => count + (list ? list.length : 0), 0);
  $("editorStatus").textContent = `${total} control point${total === 1 ? "" : "s"} added — M${manualNumber} on pair ${a + 1}–${b + 1} (${manualPoints[key].length} on this pair). Click Refine Image when you have enough, or click another feature to add more.`;
  return true;
}
function startPendingDrag(side, event) {
  if (!pendingPoint || side !== "left") return;
  event.preventDefault();
  event.stopPropagation();
  const image = $(side === "left" ? "editorLeftImg" : "editorRightImg");
  if (!image || !image.naturalWidth) return;
  let moved = false;
  const move = moveEvent => {
    if (!pendingPoint) return;
    const point = editorPointFromClient(image, moveEvent.clientX, moveEvent.clientY);
    moved = true;
    pendingPoint.point = point;
    renderEditorPoints();
  };
  const end = () => {
    window.removeEventListener("pointermove", move);
    window.removeEventListener("pointerup", end);
  };
  window.addEventListener("pointermove", move);
  window.addEventListener("pointerup", end, {once:true});
}
function renderPointLayer(side) {
  const overlay = $(side === "left" ? "editorLeftOverlay" : "editorRightOverlay");
  if (!overlay) return;
  overlay.querySelectorAll(".editor-point").forEach(node => node.remove());
  const automatic = editorControlPoints.filter(point => !point.manual);
  const manual = editorControlPoints.filter(point => point.manual);
  const visibleAutomatic = automatic.length <= 36
    ? automatic
    : Array.from({length:36}, (_, index) => automatic[Math.round(index * (automatic.length - 1) / 35)]);
  const visiblePoints = [...visibleAutomatic, ...manual];
  const addPoint = (point, label, className) => {
    const [x, y] = editorPointForSide(point, side);
    const marker = document.createElement("span");
    marker.className = `editor-point ${className}`;
    marker.style.left = `${x * editorZoom}px`;
    marker.style.top = `${y * editorZoom}px`;
    const labelNode = document.createElement("span");
    labelNode.className = "editor-point-label";
    labelNode.textContent = label;
    if (point.manual) {
      // Keep the label attached to its own crosshair. The label may move to
      // the other side only when the point is close to the image edge; it
      // must never use a numbered spacing slot that separates M5/M6 from
      // the actual point.
      const image = $(side === "left" ? "editorLeftImg" : "editorRightImg");
      const x = editorPointForSide(point, side)[0] * editorZoom;
      const imageWidth = image ? image.naturalWidth * editorZoom : 0;
      if (imageWidth && x > imageWidth - 52) {
        labelNode.style.left = "-7px";
        labelNode.style.transform = "translate(-100%, -50%)";
      } else {
        labelNode.style.left = "10px";
        labelNode.style.transform = "translate(0, -50%)";
      }
      marker.title = `Manual point M${point.manual}`;
    }
    marker.appendChild(labelNode);
    const image = $(side === "left" ? "editorLeftImg" : "editorRightImg");
    marker.onpointermove = event => moveEditorSight(side, {
      currentTarget:image, clientX:event.clientX, clientY:event.clientY,
    });
    if (point.manual) {
      marker.dataset.manual = point.manual;
      marker.onpointerdown = event => startManualDrag(side, point.manual, event);
    } else {
      marker.dataset.automatic = "true";
      marker.onpointerdown = event => startAutomaticDrag(side, point, event);
    }
    overlay.appendChild(marker);
  };
  let number = 1;
  visiblePoints.forEach(point => {
    addPoint(point, point.manual ? `M${point.manual}` : number++, point.manual ? "manual" : "auto");
  });
  if (pendingPoint && side === "left") {
    const [x, y] = pendingPoint.point;
    const marker = document.createElement("span");
    marker.className = "editor-point pending";
    marker.title = "Pending left point. Drag it if needed, then click the exact match in the right image.";
    marker.style.left = `${x * editorZoom}px`;
    marker.style.top = `${y * editorZoom}px`;
    const labelNode = document.createElement("span");
    labelNode.className = "editor-point-label";
    labelNode.textContent = "M?";
    marker.appendChild(labelNode);
    marker.onpointerdown = event => startPendingDrag(side, event);
    const image = $(side === "left" ? "editorLeftImg" : "editorRightImg");
    marker.onpointermove = event => moveEditorSight(side, {
      currentTarget:image, clientX:event.clientX, clientY:event.clientY,
    });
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
function updateEditorMagnifier(side, event) {
  const image = event.currentTarget;
  const magnifier = $(side === "left" ? "editorLeftMagnifier" : "editorRightMagnifier");
  const canvas = magnifier ? magnifier.querySelector("canvas") : null;
  if (!image || !image.naturalWidth || !magnifier || !canvas) return;
  const point = editorPointFromEvent(image, event);
  const ctx = canvas.getContext("2d");
  const zoom = 2.4;
  const sourceWidth = Math.min(image.naturalWidth, canvas.width / Math.max(editorZoom * zoom, 0.01));
  const sourceHeight = Math.min(image.naturalHeight, canvas.height / Math.max(editorZoom * zoom, 0.01));
  const sx = Math.max(0, Math.min(image.naturalWidth - sourceWidth, point[0] - sourceWidth / 2));
  const sy = Math.max(0, Math.min(image.naturalHeight - sourceHeight, point[1] - sourceHeight / 2));
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(image, sx, sy, sourceWidth, sourceHeight, 0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = "rgba(255,255,255,.9)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(canvas.width / 2, 0); ctx.lineTo(canvas.width / 2, canvas.height);
  ctx.moveTo(0, canvas.height / 2); ctx.lineTo(canvas.width, canvas.height / 2);
  ctx.stroke();
  const x = point[0] * editorZoom;
  const y = point[1] * editorZoom;
  const imageWidth = image.naturalWidth * editorZoom;
  const imageHeight = image.naturalHeight * editorZoom;
  const boxWidth = canvas.width;
  const boxHeight = canvas.height;
  const candidates = [
    [x + 18, y - boxHeight - 18],
    [x + 18, y + 18],
    [x - boxWidth - 18, y - boxHeight - 18],
    [x - boxWidth - 18, y + 18],
  ];
  const clamped = candidates.map(([left, top]) => [
    Math.max(0, Math.min(Math.max(0, imageWidth - boxWidth), left)),
    Math.max(0, Math.min(Math.max(0, imageHeight - boxHeight), top)),
  ]);
  const best = clamped.reduce((chosen, candidate) => {
    const chosenDistance = Math.hypot(chosen[0] + boxWidth / 2 - x,
                                      chosen[1] + boxHeight / 2 - y);
    const candidateDistance = Math.hypot(candidate[0] + boxWidth / 2 - x,
                                         candidate[1] + boxHeight / 2 - y);
    return candidateDistance > chosenDistance ? candidate : chosen;
  });
  magnifier.style.left = `${best[0]}px`;
  magnifier.style.top = `${best[1]}px`;
  magnifier.style.display = "block";
}
function moveEditorSight(side, event) {
  const point = editorPointFromEvent(event.currentTarget, event);
  const sight = $(side === "left" ? "editorLeftSight" : "editorRightSight");
  sight.style.left = `${point[0] * editorZoom}px`;
  sight.style.top = `${point[1] * editorZoom}px`;
  sight.style.display = "block";
  updateEditorMagnifier(side, event);
}
function hideEditorSight(side) {
  $(side === "left" ? "editorLeftSight" : "editorRightSight").style.display = "none";
  $(side === "left" ? "editorLeftMagnifier" : "editorRightMagnifier").style.display = "none";
}
function showEditor() {
  $("controlEditor").hidden = false;
  renderPairSelectors();
  if (!reports.length) {
    $("editorStatus").textContent = "No alignment data is loaded. Return to Project and click Align images first.";
    return;
  }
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
  const sourceByImageIndex = index => sourceEntries.find(
    source => !removedSources.has(source.name) && source.index - 1 === index);
  const leftSource = sourceByImageIndex(editorLeftIndex);
  const rightSource = sourceByImageIndex(editorRightIndex);
  if (!r || !leftSource || !rightSource) return;
  const pairKey = `${editorLeftIndex}-${editorRightIndex}`;
  if (pairKey !== lastEditorPair) {
    lastEditorPair = pairKey;
    editorZoom = 0.14;
    editorFit = false;
    pendingPoint = null;
  }
  $("editorLeftLabel").textContent = `Image ${leftSource.index}: ${leftSource.name}`;
  $("editorRightLabel").textContent = `Image ${rightSource.index}: ${rightSource.name}`;
  const leftName = leftSource.editor || leftSource.thumbnail;
  const rightName = rightSource.editor || rightSource.thumbnail;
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
    const matchingPoint = editorControlPoints.find(point =>
      pointDistance(point.left, [value[0], value[1]]) < 1.0 &&
      pointDistance(point.right, [value[2], value[3]]) < 1.0);
    if (matchingPoint) {
      matchingPoint.manual = index + 1;
      return;
    }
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
  if (!editorPage) {
    const selected = reports[selectedIndex] || reports[0];
    const url = `${location.pathname}?control-editor=1&left=${selected.i}&right=${selected.j}`;
    const editorWindow = window.open(url, "_blank");
    if (!editorWindow) setStatus("The browser blocked the control-points tab. Allow pop-ups for this local page and try again.");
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
  const r = reports[index];
  if (!r) {
    // Nothing to show: say so rather than leaving the previous pair on screen.
    $("viewerImg").hidden = true;
    $("viewerEmpty").hidden = false;
    $("viewerEmpty").textContent = "No pairs were matched for this set.";
    $("pairTable").hidden = true;
    return;
  }
  showSelected();
  const rows = [["Pair", `${r.i + 1}–${r.j + 1}`], ["Status", r.status], ["Keypoints", `${r.keypoints_i} / ${r.keypoints_j}`], ["Raw knn", `${r.raw_i} / ${r.raw_j}`], ["After Lowe", `${r.lowe_i} / ${r.lowe_j}`], ["Mutual", r.mutual], ["RANSAC inliers", r.inliers], ["Confidence", r.confidence.toFixed(2)]];
  $("pairTable").hidden = false; $("pairTable").innerHTML = rows.map(x => `<tr><td>${x[0]}</td><td>${x[1]}</td></tr>`).join("");
  if (!$("controlEditor").hidden) showEditor();
}
const sessionChannel = ("BroadcastChannel" in window)
  ? new BroadcastChannel("panostitch-session") : null;
function broadcastSession(message) {
  if (sessionChannel) sessionChannel.postMessage(message);
  if (window.opener && !window.opener.closed) {
    try { window.opener.postMessage(message, location.origin); } catch (error) {}
  }
}
function adoptIncomingManualPoints(points) {
  mergeManualPoints(points || {});
  updateControlPointBadge();
  if (editorPage) return;
  markStep(6);
  editorDirty = true;
  needsOptimization = true;
  if ($("mergeImages")) if ($("mergeImages")) $("mergeImages").disabled = false;
  $("editorMerge").disabled = false;
  $("preview").disabled = false;
  setStatus("Control points received. Stitch Image will merge them first.");
}
if (sessionChannel) {
  sessionChannel.onmessage = event => {
    const message = event.data || {};
    if (message.type === "manual-points") adoptIncomingManualPoints(message.manualPoints);
    if (message.type === "merged" && !editorPage) {
      editorDirty = false;
      needsOptimization = false;
    }
  };
}
window.addEventListener("message", event => {
  if (event.origin !== location.origin) return;
  const message = event.data || {};
  if (message.type === "manual-points") adoptIncomingManualPoints(message.manualPoints);
  if (message.type === "merged" && !editorPage) {
    editorDirty = false;
    needsOptimization = false;
  }
});
function mergeManualPoints(incoming) {
  // The editor runs in its own window and writes through the checkpoint
  // endpoint.  Its points arrive here on the state poll; merge them into the
  // local set instead of replacing it, so a point made a moment ago (whose
  // checkpoint has not arrived yet) is never lost on the next poll.
  if (!incoming || typeof incoming !== "object") return;
  Object.keys(incoming).forEach(key => {
    const values = incoming[key];
    if (!Array.isArray(values)) return;
    manualPoints[key] = manualPoints[key] || [];
    values.forEach(value => {
      if (!Array.isArray(value) || value.length < 4) return;
      const point = [Number(value[0]), Number(value[1]), Number(value[2]), Number(value[3])];
      if (point.some(number => !Number.isFinite(number))) return;
      const duplicate = manualPoints[key].some(existing =>
        Math.hypot(existing[0] - point[0], existing[1] - point[1]) < 1.0 &&
        Math.hypot(existing[2] - point[2], existing[3] - point[3]) < 1.0);
      if (!duplicate) manualPoints[key].push(point);
    });
  });
}
function controlPointSummary() {
  const entries = [];
  Object.keys(manualPoints).sort((a, b) => {
    const [a1, a2] = a.split("-").map(Number);
    const [b1, b2] = b.split("-").map(Number);
    return (a1 - b1) || (a2 - b2);
  }).forEach(key => {
    (manualPoints[key] || []).forEach((value, index) => {
      entries.push({key, number: index + 1});
    });
  });
  if (!entries.length) return "";
  const counts = {};
  entries.forEach(entry => { counts[entry.key] = (counts[entry.key] || 0) + 1; });
  const keys = Object.keys(counts);
  const total = entries.length;
  if (keys.length === 1) {
    const [a, b] = keys[0].split("-").map(Number);
    const marks = Array.from({length: counts[keys[0]]}, (_, index) => `M${index + 1}`).join(", ");
    return `${total} control point${total === 1 ? "" : "s"} added (${marks} on pair ${a + 1}–${b + 1})`;
  }
  const detail = keys.map(key => {
    const [a, b] = key.split("-").map(Number);
    return `${a + 1}–${b + 1}: M1–M${counts[key]}`;
  }).join("; ");
  return `${total} control points added (${detail})`;
}
function updateControlPointBadge() {
  const badge = document.getElementById("done6");
  if (!badge) return;
  const text = controlPointSummary();
  if (!text) { badge.hidden = true; badge.textContent = "-done"; return; }
  markStep(6);
  badge.hidden = false;
  badge.textContent = `- ${text}`;
}
function updateMaskBadge(masked) {
  const badge = document.getElementById("done7");
  if (!badge) return;
  const list = [...new Set((masked || []).map(Number))].sort((a, b) => a - b);
  if (!list.length) { badge.hidden = true; badge.textContent = "-done"; return; }
  badge.hidden = false;
  badge.textContent = `- ${list.length} image${list.length === 1 ? "" : "s"} with mask${list.length === 1 ? "" : "s"} (${list.map(index => index + 1).join(", ")})`;
}
function render(data) {
  // The control-point editor is a separate window.  Adopt its points from the
  // server and keep the local set current; otherwise Stitch Image and Save
  // Project send the old set and discard what the user just added.
  mergeManualPoints(data.manual_points || {});
  updateControlPointBadge();
  updateMaskBadge(data.masked_images || []);
  const previousReports = reports;
  if (Array.isArray(data.pairs)) reports = data.pairs;
  // A new run replaces the pair list.  Keep the selection inside it and
  // prefer a verified pair, otherwise the viewer shows a pair from the
  // previous run -- or an empty one, labelled "not verified".

  renderSources(data);
  needsOptimization = editorDirty || Boolean(data.recovery_pending);
  const previewReady = Boolean(data.can_preview);
  const viewerReady = Boolean(data.panorama) && ["initial", "optimized"].includes(data.panorama_stage) && !needsOptimization;
  // A preview is an inspectable artifact even when the optimizer reports a
  // residual warning.  Keep Save available so the user can export a draft
  // for comparison; the warning remains visible in the status text and the
  // saved file is not presented as a validated final alignment.
  //
  // This used to require panorama_stage === "optimized", which greyed out
  // Save after Align produced an initial panorama and after opening it in
  // SphereView -- exactly when a draft is most useful.  Any panorama the
  // viewer can open can be saved.
  const panoramaReady = viewerReady;
  $("controlEditorButton").disabled = !reports.length;
  if ($("mergeImages")) if ($("mergeImages")) $("mergeImages").disabled = !needsOptimization;
  $("editorMerge").disabled = !needsOptimization;
  $("preview").textContent = "Stitch Image";
  $("preview").disabled = !previewReady;
  const busy = data.status === "running";
  // A live colour preview must not lock the last completed panorama out of
  // saving.  The image on disk is only replaced atomically when the new render
  // finishes, so the previous complete panorama is always saveable.
  $("save").disabled = !data.panorama;
  if ($("panoSave")) $("panoSave").disabled = !data.panorama;
  if ($("saveState")) {
    const chip = $("saveState");
    if (busy) { chip.textContent = "Updating…"; chip.className = "save-state"; }
    else if (data.panorama && data.unsaved) { chip.textContent = "Edited — not saved"; chip.className = "save-state dirty"; }
    else if (data.panorama) { chip.textContent = "Saved"; chip.className = "save-state"; }
    else { chip.textContent = ""; chip.className = "save-state"; }
  }
  $("openViewer").disabled = !viewerReady;
  $("images").textContent = data.images ?? "—";
  $("verified").textContent = `${data.verified ?? 0}/${reports.length}`;
  $("best").textContent = data.best_inliers ?? "—";
  $("lensProfile").textContent = data.lens
    ? `${data.lens.model === "circular_fisheye" ? "Circular fisheye" : data.lens.model} · ${Number(data.lens.field_of_view_deg).toFixed(2)}° · k ${Number(data.lens.projection_factor).toFixed(2)}`
    : "—";
  $("optimizer").textContent = data.optimizer ? `${data.optimizer.rms_before.toFixed(2)} → ${data.optimizer.rms_after.toFixed(2)} px` : "—";
  const aligned = data.status === "aligned" || data.can_preview;
  $("result").textContent = data.panorama_stage === "stale" ? "REALIGNMENT READY" : data.panorama ? (data.panorama_stage === "initial" ? "INITIAL" : "OK") : aligned ? "ALIGNED" : "FAILED";
  $("result").className = data.panorama || aligned ? "ok" : "fail";
  const list = $("pairList"); list.innerHTML = "";
  // Older checkpoints and earlier runs carry rows for pairs that never
  // matched.  Filter at render time so the UI is honest regardless of where
  // the reports came from.
  const visibleReports = reports.filter(r => r.verified || (r.manual_points || 0) > 0);
  reports.forEach((r, i) => {
    if (!r.verified && !((r.manual_points || 0) > 0)) return;
    const b = document.createElement("button");
    b.id = "pair-" + i;
    b.className = "pair " + (r.verified ? "good" : "bad");
    b.textContent = `${r.i + 1}–${r.j + 1}: ${r.inliers}`;
    b.onclick = () => selectPair(i);
    list.appendChild(b);
  });
  $("alignmentResults").hidden = false;
  $("postAlignActions").hidden = false;
  $("panoPanel").hidden = false;
  panoramaBase = data.panorama || "";
  panoramaOverlay = data.panorama_overlay || "";
  if (panoramaOverlay && !panoramaDisplayChosen) showPanoramaOverlay = false;
  $("panoMapToggle").disabled = !panoramaOverlay;
  if ($("sphereToggle")) $("sphereToggle").disabled = !data.panorama || needsOptimization || editorDirty;
  if ($("nadirPatch")) $("nadirPatch").disabled = !data.panorama;
  if ($("panoFullscreen")) $("panoFullscreen").disabled = !data.panorama;
  syncPanoControlsFromMain();
  if (data.panorama_stage === "stale") {
    $("panoEmpty").hidden = false;
    $("panoEmpty").textContent = "Alignment updated. Click Stitch Image to rebuild the panorama.";
    $("panoImg").hidden = true;
  } else if (data.panorama) {
    $("panoEmpty").hidden = true;
    // The state poll re-asserts the flat image; if the 360 view is open the
    // two were both visible and the panel split in half.
    $("panoImg").hidden = !$("sphereWrap").hidden;
    const panoName = showPanoramaOverlay && panoramaOverlay ? panoramaOverlay : data.panorama;
    $("panoMapToggle").textContent = showPanoramaOverlay ? "Show panorama" : "Show stitch map";
    $("panoImg").src = "/artifact/" + encodeURIComponent(panoName) + "?t=" + Date.now();
    // A new panorama invalidates the decoded pixels the 360 view is holding.
    if (typeof sphere !== "undefined" && sphere) sphere.source = null;
    if ($("sphereWrap") && !$("sphereWrap").hidden) {
      const img = $("panoImg");
      const once = () => { sphere.source = null; sphereDraw(); img.removeEventListener("load", once); };
      img.addEventListener("load", once);
    }
  }
  if (editorPage && (editorLeftIndex < 0 || editorRightIndex < 0)) { editorLeftIndex = reports[0].i; editorRightIndex = reports[0].j; }
  // Only verified pairs get a button, so the selection must come from that
  // same set.  Selecting index 0 of the full list chose a pair the user cannot
  // see, which showed as "not verified" with no overlay.
  if (data.panorama) markStep(3);
  if (data.panorama) markStep(4);
  applyStepGating(data);
  const firstVisible = reports.findIndex(report => report.verified || (report.manual_points || 0) > 0);
  if (firstVisible >= 0) {
    selectPair(firstVisible);
  } else {
    selectedIndex = -1;
    $("viewerImg").hidden = true;
    $("viewerEmpty").hidden = false;
    $("viewerEmpty").textContent = reports.length
      ? "No pair was verified for this set. Add manual control points to the pair that failed."
      : "No pairs were matched for this set.";
    $("pairTable").hidden = true;
  }
}
$("panoMapToggle").onclick = () => {
  if (!panoramaOverlay) return;
  setPanoMapVisible(!showPanoramaOverlay);
};
$("matchesMode").onclick = () => { viewMode = "matches"; $("controlEditor").hidden = true; showSelected(); };
$("warpMode").onclick = () => { viewMode = "warp"; $("controlEditor").hidden = true; showSelected(); };
$("controlMode").onclick = openControlEditor;
$("controlEditorButton").onclick = openControlEditor;
function addEditorPoint(side, event) {
  const pairIndex = pairForEditor();
  if (pairIndex < 0) { $("editorStatus").textContent = "Choose two different image numbers."; return; }
  const image = event.currentTarget;
  if (!image || !image.naturalWidth) {
    $("editorStatus").textContent = "The image is still loading. Try the click again in a moment.";
    return;
  }
  const point = editorPointFromEvent(image, event);
  if (side === "left") {
    setPendingEditorPoint(point);
    return;
  }
  if (!pendingPoint) {
    $("editorStatus").textContent = "Click the left-image point first, then its right-image match.";
    return;
  }
  commitPendingEditorPoint(point);
}
function installEditorStageClick(stageId, imageId, side) {
  const stage = $(stageId);
  if (!stage) return;
  stage.addEventListener("click", event => {
    // Point markers own their clicks because they may be dragged. Empty
    // image areas, however, must still create a manual point even though the
    // overlay is positioned above the image.
    if (event.target instanceof Element && event.target.closest(".editor-point")) return;
    const image = $(imageId);
    addEditorPoint(side, {
      currentTarget: image,
      clientX: event.clientX,
      clientY: event.clientY,
    });
  });
}
installEditorStageClick("editorLeftStage", "editorLeftImg", "left");
installEditorStageClick("editorRightStage", "editorRightImg", "right");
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
if ($("chooseFolder")) $("chooseFolder").onclick = async () => {
  $("chooseFolder").disabled = true;
  setStatus("Opening the native folder chooser…");
  const path = await requestFolder();
  $("chooseFolder").disabled = false;
  if (path) setImageFolder(path);
};
async function loadCurrentFolder() {
  const restoringProject = pendingProject;
  const selectedPath = $("path").value.trim();
  if (!selectedPath) {
    setStatus("Choose an image folder first.");
    return;
  }
  sourceEntries = []; updateProjectSteps(); $("loadFolder").disabled = true; clearAlignmentResults();
  $("preview").disabled = true; manualPoints = restoringProject ? (restoringProject.manual_points || {}) : {}; pendingPoint = null; removedSources = new Set(restoringProject ? (restoringProject.excluded_images || []) : []);
  $("sourceStatus").textContent = "Loading images…"; $("sourceImages").innerHTML = '<div class="viewer empty">Reading the image folder…</div>';
  showProgress("Loading images", `Opening ${selectedPath}…`, 0, true); setStatus(`Loading images from ${selectedPath}…`);
  const response = await fetch("/api/load", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({path: selectedPath, project: projectSnapshot()})});
  if (!response.ok) { const error = await response.json(); hideProgress(); setStatus(error.error || "Could not load images."); $("loadFolder").disabled = false; return; }
  poll();
};
if ($("loadPathButton")) {
  $("loadPathButton").onclick = () => {
    uiLog("click", "loadPathButton clicked, path=" + $("path").value);
    loadCurrentFolder();
  };
}
$("loadFolder").onclick = async () => {
  uiLog("click", "loadFolder clicked");
  if (!folderSelected) {
    $("loadFolder").disabled = true;
    setStatus("Opening the folder chooser…");
    const path = await requestFolder();
    if (!path) { $("loadFolder").disabled = false; return; }
    setImageFolder(path);
  }
  loadCurrentFolder();
};
if ($("assistantTab") && $("advancedTab")) {
  $("assistantTab").onclick = () => { $("assistantTab").classList.add("active"); $("advancedTab").classList.remove("active"); $("assistantPanel").classList.remove("hidden"); $("advancedPanel").classList.remove("visible"); };
  $("advancedTab").onclick = () => { $("advancedTab").classList.add("active"); $("assistantTab").classList.remove("active"); $("assistantPanel").classList.add("hidden"); $("advancedPanel").classList.add("visible"); };
}

// ---- mask editor -------------------------------------------------------
const maskLayer = document.createElement("canvas");
const maskBase = document.createElement("canvas");
const maskTint = document.createElement("canvas");
const maskState = { index: -1, mode: "red", painting: false, last: null,
                    scale: 1, ready: false, dirty: false };

function maskContexts() {
  return {
    view: $("maskCanvas").getContext("2d"),
    layer: maskLayer.getContext("2d"),
    base: maskBase.getContext("2d"),
    tint: maskTint.getContext("2d"),
  };
}
function renderMask() {
  const canvas = $("maskCanvas");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(maskBase, 0, 0);
  if (!$("maskShow").checked) return;
  maskTint.width = canvas.width; maskTint.height = canvas.height;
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
  if (maskState.index >= 0 && maskState.index !== index && maskState.dirty) {
    await saveMask(false);
  }
  maskState.index = index;
  maskState.ready = false;
  maskState.dirty = false;
  const source = sourceEntries[index];
  if (!source) return;
  [...$("maskStrip").children].forEach((b, i) => b.classList.toggle("active", i === index));
  const image = new Image();
  image.onload = () => {
    // A second selection can complete before this one; drawing the old frame
    // into the new canvas size is what produced stretched images.
    if (maskState.index !== index) return;
    const canvas = $("maskCanvas");
    const scale = Math.min(1, 1400 / image.naturalWidth);
    canvas.width = Math.round(image.naturalWidth * scale);
    canvas.height = Math.round(image.naturalHeight * scale);
    maskBase.width = canvas.width; maskBase.height = canvas.height;
    maskLayer.width = canvas.width; maskLayer.height = canvas.height;
    maskBase.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
    const lctx = maskLayer.getContext("2d");
    lctx.clearRect(0, 0, canvas.width, canvas.height);
    const existing = new Image();
    existing.onload = () => {
      if (maskState.index !== index) return;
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
      if (maskState.index !== index) return;
      maskState.ready = true; $("maskZoom").value = 100; applyMaskZoom(); updateMaskReadout(); renderMask();
    };
    existing.src = "/api/mask/mask_" + index + ".png?t=" + Date.now();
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
  maskState.dirty = true;
  updateMaskReadout();
  renderMask();
}
async function postMaskCanvas() {
  // Serialise exactly what is on the layer right now.  Inverting rewrites the
  // whole canvas, and going through the ordinary save path afterwards could
  // run after the next frame had already cleared the layer -- which wrote an
  // empty mask over a real one.
  if (maskState.index < 0) return;
  const flat = document.createElement("canvas");
  flat.width = maskLayer.width; flat.height = maskLayer.height;
  const fctx = flat.getContext("2d");
  fctx.fillStyle = "#000";
  fctx.fillRect(0, 0, flat.width, flat.height);
  fctx.drawImage(maskLayer, 0, 0);
  const pixels = fctx.getImageData(0, 0, flat.width, flat.height).data;
  let count = 0;
  for (let i = 0; i < pixels.length; i += 4) if (pixels[i] > 127) count += 1;
  const hidden = (100 * count) / (flat.width * flat.height);
  const data = flat.toDataURL("image/png");
  try {
    await fetch("/api/mask", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({index: maskState.index, png: data}),
    });
    setStatus(`Mask saved for image ${maskState.index + 1} (${hidden.toFixed(1)}% hidden). `
              + "Masks are applied when the panorama is stitched: press Stitch Image to see the change.");
    markStep(7);
    // The stitched panorama is now out of date, so its step is pending again;
    // otherwise the tick beside it implies the mask has already been applied.
    markStep(4, false);
    $("preview").disabled = false;
    refreshMaskBadges();
    return hidden;
  } catch (error) {
    setStatus("Could not save the mask: " + error.message);
    return null;
  }
}
async function saveMask(notify = true) {
  // Never write while the frame is still loading: the arriving image clears
  // the layer, so a save in that window would persist an empty mask over a
  // real one (this is what made masks appear to jump between images).
  if (maskState.index < 0 || !maskState.ready) return;
  maskState.dirty = false;
  if (!maskHasContent()) {
    // An empty mask is the absence of a mask: delete the file so a stale mask
    // cannot keep hiding pixels after the user cleared it.
    await fetch("/api/mask", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({index: maskState.index}),
    });
    if (notify) setStatus("Mask cleared for image " + (maskState.index + 1) + ".");
    refreshMaskBadges();
    return;
  }
  const flat = document.createElement("canvas");
  flat.width = maskLayer.width; flat.height = maskLayer.height;
  const fctx = flat.getContext("2d");
  fctx.fillStyle = "#000";
  fctx.fillRect(0, 0, flat.width, flat.height);
  fctx.drawImage(maskLayer, 0, 0);
  const data = flat.toDataURL("image/png");
  try {
    await fetch("/api/mask", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({index: maskState.index, png: data}),
    });
    const hidden = (() => {
      const pixels = flat.getContext("2d").getImageData(0, 0, flat.width, flat.height).data;
      let count = 0;
      for (let i = 0; i < pixels.length; i += 4) if (pixels[i] > 127) count += 1;
      return (100 * count) / (flat.width * flat.height);
    })();
    if (notify) setStatus(`Mask saved for image ${maskState.index + 1} (${hidden.toFixed(1)}% hidden).`);
    refreshMaskBadges();
  } catch (error) {
    setStatus("Could not save the mask: " + error.message);
  }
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
$("captureLayout").addEventListener("change", () => {
  $("layoutHint").hidden = $("captureLayout").value !== "custom";
});
function buildMaskStrip() {
  const strip = $("maskStrip");
  strip.innerHTML = "";
  sourceEntries.forEach((source, i) => {
    const button = document.createElement("button");
    const img = document.createElement("img");
    img.src = "/artifact/" + encodeURIComponent(source.thumbnail);
    button.appendChild(img);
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
  updateMaskBadge(masked);
  [...$("maskStrip").children].forEach((button, i) => {
    button.classList.toggle("masked", set.has(i));
  });
  document.querySelectorAll("#sourceImages .source-card").forEach((card, i) => {
    card.classList.toggle("has-mask", set.has(i));
  });
}
function openMaskEditor() {
  if (!sourceEntries.length) { setStatus("Load images before masking."); return; }
  $("maskEditor").hidden = false;
  buildMaskStrip();
  selectMaskImage(0);
  refreshMaskBadges();
}
$("maskButton").onclick = openMaskEditor;
$("maskClose").onclick = async () => { if (maskState.dirty) await saveMask(false); $("maskEditor").hidden = true; };
$("maskRed").onclick = () => { maskState.mode = "red"; ["maskRed", "maskErase", "maskFill"].forEach(id => $(id).classList.remove("active")); $("maskRed").classList.add("active"); };
$("maskErase").onclick = () => { maskState.mode = "erase"; ["maskRed", "maskErase", "maskFill"].forEach(id => $(id).classList.remove("active")); $("maskErase").classList.add("active"); };
$("maskShow").onchange = renderMask;
$("maskInvert").onclick = async () => {
  // The most useful masking trick is to hide everything *except* the
  // small area that matters.  Painting that area and inverting is a click,
  // instead of painting 90% of the frame by hand.
  const ctx = maskLayer.getContext("2d");
  const data = ctx.getImageData(0, 0, maskLayer.width, maskLayer.height);
  const pixels = data.data;
  for (let i = 0; i < pixels.length; i += 4) {
    const hidden = pixels[i + 3] > 0;
    pixels[i] = 255; pixels[i + 1] = 0; pixels[i + 2] = 0;
    pixels[i + 3] = hidden ? 0 : 255;
  }
  ctx.putImageData(data, 0, 0);
  maskState.dirty = false;
  updateMaskReadout();
  renderMask();
  await postMaskCanvas();
};
$("maskClear").onclick = async () => {
  maskLayer.getContext("2d").clearRect(0, 0, maskLayer.width, maskLayer.height);
  maskState.dirty = false;
  updateMaskReadout();
  renderMask();
  await saveMask();
};
const maskCanvasEl = $("maskCanvas");
maskCanvasEl.addEventListener("pointerdown", (event) => {
  if (!maskState.ready) return;
  if (maskState.mode === "fill") { bucketFill(event); return; }
  maskState.painting = true; maskState.last = null;
  maskCanvasEl.setPointerCapture(event.pointerId); paintMask(event);
});
maskCanvasEl.addEventListener("pointermove", (event) => { if (maskState.painting) paintMask(event); });
maskCanvasEl.addEventListener("pointerup", () => { if (!maskState.painting) return; maskState.painting = false; maskState.last = null; saveMask(); });
maskCanvasEl.addEventListener("pointerleave", () => { if (!maskState.painting) return; maskState.painting = false; maskState.last = null; saveMask(); });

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
$("maskSize").addEventListener("input", (event) => { if (event.isTrusted) moveMaskCursor(event); });

// zoom
function applyMaskZoom() {
  // 100% means "fit the frame in the window", not "pixel for pixel".  The
  // previous absolute scale could open an image already zoomed in from the
  // last one, hiding the edges where masks are most often needed.
  const canvas = $("maskCanvas");
  const zoom = Number($("maskZoom").value) / 100;
  const available = Math.max(160, maskWrapEl.clientWidth - 28);
  const fit = Math.min(1, available / Math.max(canvas.width, 1));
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
  maskState.dirty = true;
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
  await saveMask(false);
  $("maskEditor").hidden = true;
  // Stitching is what applies a mask: it reads the mask files when it warps,
  // finds seams and blends.  Re-aligning first would be slower and would not
  // change the result, so this goes straight to the stitch.  If there is no
  // panorama yet, aligning is the only sensible action.
  markStep(4, false);
  if ($("preview").disabled) {
    setStatus("Masks saved. Aligning again, because there is no panorama to re-stitch yet…");
    $("run").click();
    return;
  }
  setStatus("Masks saved. Re-stitching the panorama…");
  $("preview").click();
};


window.addEventListener("error", (event) => {
  // A silent exception used to freeze the page on the last progress
  // message; surface it instead of leaving a stuck 100%.
  const box = document.getElementById("status");
  if (box) { box.hidden = false; box.textContent = "UI error: " + event.message; }
});
poll();
function updateRecoveryBar(data) {
  const bar = document.getElementById("recoveryBar");
  if (bar) bar.hidden = !data.recovery_available;
}
async function poll() {
  const r = await fetch("/api/state"); const data = await r.json();
  updateProgress(data);
  updateRecoveryBar(data);
  if (data.status === "running") { if (!livePreviewInFlight) setStatus(data.message); pollTimer = setTimeout(poll, 800); return; }
  if (data.status === "loaded") { renderSources(data); setStatus(data.message); $("loadFolder").disabled = false; return; }
  if (data.status === "recovered") { render(data); setStatus(data.message); $("run").disabled = false; $("loadFolder").disabled = false; return; }
  if (data.status === "aligned") { render(data); alignSeconds = alignStartedAt ? (Date.now() - alignStartedAt) / 1000 : null; markStep(3, true, alignSeconds ?? undefined); applyStepGating(data); setStatus(data.message); $("run").disabled = false; return; }
  if (data.status === "optimized") { finishPreviewCycle(); editorDirty = false; needsOptimization = false; render(data); setStatus(data.message); $("run").disabled = false; return; }
  if (data.status === "merged") {
    // A live preview may have been in flight when the merge started.  Without
    // clearing this flag the next Stitch click returns immediately, which is
    // why the second stitch appeared to do nothing.
    finishPreviewCycle();
    editorDirty = false;
    needsOptimization = false;
    render(data);
    hideProgress();
    setStatus(data.message);
    $("run").disabled = false;
    broadcastSession({type: "merged"});
    if (pendingStitchAfterMerge) {
      pendingStitchAfterMerge = false;
      stitchStartedAt = Date.now(); stitchActive = true;
      buildPreview(false);
      return;
    }
    showAppDialog("Refine complete", "Your manual control points have been added and the panorama images have been recalibrated and realigned accordingly. Click Stitch Image to inspect the result.");
    return;
  }
  if (data.status === "done") {
    finishPreviewCycle(); render(data);
    markStep(3, true, Number.isFinite(alignSeconds) ? alignSeconds : undefined);
    // Only an explicit Stitch starts a new time.  A live map/colour render
    // also ends in "done"; it used to recompute the timer from the original
    // stitch start, so editing counted as stitching.
    if (stitchActive) {
      const seconds = stitchStartedAt ? (Date.now() - stitchStartedAt) / 1000 : null;
      if (Number.isFinite(seconds)) stitchTimes.push(seconds);
      stitchActive = false;
    }
    updateStitchTimer();
    applyStepGating(data); setStatus(data.message); $("run").disabled = false; return;
  }
  if (data.status === "cancelled") { finishPreviewCycle(); stitchActive = false; setStatus(data.message); $("loadFolder").disabled = false; $("run").disabled = false; $("preview").disabled = !data.can_preview; $("save").disabled = !data.panorama; $("openViewer").disabled = !data.panorama; return; }
  if (data.status === "error") { finishPreviewCycle(); stitchActive = false; render(data); hideProgress(); setStatus(data.message); $("loadFolder").disabled = false; $("run").disabled = false; return; }
  setStatus(data.message || "Ready.");
}
$("run").onclick = async () => {
  const selected = selectedSourceNames();
  if (selected.length < 2) { setStatus("Select at least two images before alignment."); return; }
  $("run").disabled = true; $("preview").disabled = true; reports = []; resetSteps(); alignStartedAt = Date.now(); alignSeconds = null; markStep(3, false); $("pairList").innerHTML = ""; showProgress("Aligning images", "Starting alignment…", 0, true); setStatus("Starting alignment…");
  const snapshot = projectSnapshot();
  const response = await fetch("/api/run", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({path: $("path").value, image_order: selectedSourceNames(), excluded_images: sourceEntries.filter(source => removedSources.has(source.name)).map(source => source.name), settings: snapshot.settings, manual_points: manualPoints, project: snapshot})});
  if (!response.ok) { const error = await response.json(); hideProgress(); setStatus(error.error || "Could not start alignment."); $("run").disabled = false; return; }
  poll();
};
async function mergeImages() {
  if (!needsOptimization) {
    setStatus("No new control points need merging.");
    return;
  }
  if (!(await showAppConfirm("Merge control points", "Merge the manual control points into all panorama images and realign them now?"))) {
    pendingStitchAfterMerge = false;
    return;
  }
  if (!(await persistRecoveryCheckpoint(true))) {
    pendingStitchAfterMerge = false;
    return;
  }
  if ($("mergeImages")) if ($("mergeImages")) $("mergeImages").disabled = true; $("editorMerge").disabled = true; $("preview").disabled = true;
  showProgress("Merging images", "Saving points and recalculating all image positions…", 0, true);
  setStatus("Merging the control points into the full panorama alignment…");
  const response = await fetch("/api/merge", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({manual_points: manualPoints})});
  if (!response.ok) {
    const error = await response.json();
    hideProgress();
    pendingStitchAfterMerge = false;
    setStatus(error.error || "Could not merge the panorama images.");
    if ($("mergeImages")) if ($("mergeImages")) $("mergeImages").disabled = false; $("editorMerge").disabled = false;
    return;
  }
  poll();
}
function scheduleLivePreview(delay = 350, mode = "appearance") {
  if (!panoramaBase || needsOptimization) {
    livePreviewQueued = false;
    return;
  }
  // If a structural setting and a colour setting are changed while a
  // preview is running, retain the more expensive render request.  A later
  // colour-only update must not accidentally reuse an outdated blend.
  if (mode === "render" || livePreviewMode !== "render") {
    livePreviewMode = mode;
  }
  livePreviewQueued = true;
  if (livePreviewTimer) clearTimeout(livePreviewTimer);
  livePreviewTimer = setTimeout(() => {
    livePreviewTimer = null;
    const requestedMode = livePreviewMode;
    livePreviewMode = "appearance";
    buildPreview(true, requestedMode);
  }, delay);
}
function finishPreviewCycle() {
  const rerun = livePreviewQueued;
  const requestedMode = livePreviewMode;
  previewInFlight = false;
  livePreviewInFlight = false;
  if (rerun) {
    livePreviewQueued = false;
    livePreviewMode = "appearance";
    scheduleLivePreview(250, requestedMode);
  } else {
    livePreviewMode = "appearance";
  }
}
async function buildPreview(live = false, liveMode = "render") {
  if (needsOptimization) {
    setStatus("Merge the manual points before changing the live stitch map.");
    return;
  }
  if (previewInFlight) {
    if (live) livePreviewQueued = true;
    return;
  }
  if (!live) {
    if (livePreviewTimer) { clearTimeout(livePreviewTimer); livePreviewTimer = null; }
    livePreviewQueued = false;
  }
  previewInFlight = true;
  livePreviewInFlight = live;
  $("preview").disabled = true;
  if (live) setStatus("Updating the Panorama Stitch Map…");
  else showProgress("Building panorama preview", "Rebuilding the panorama with the current alignment…", 0, true);
  const response = await fetch("/api/preview", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({manual_points: manualPoints, settings: projectSnapshot().settings, live, live_mode: liveMode})});
  if (!response.ok) {
    const error = await response.json();
    finishPreviewCycle();
    hideProgress();
    setStatus(error.error || "Could not create the panorama preview.");
    $("preview").disabled = false;
    return;
  }
  poll();
}
  [
  "exposureCompensation", "findOptimumSeams", "blendBands", "toneMapping",
  "toneBrightness", "toneShadows", "toneHighlights", "toneCompression",
  "whiteBalance", "postProcess", "postExposure", "postSaturation"
].forEach(id => {
  const control = $(id);
  if (control) control.addEventListener("input", () => {
    syncPanoControlsFromMain();
    if (id === "exposureCompensation") {
      const balance = $("whiteBalance");
      if (balance) balance.checked = control.checked;
    }
    scheduleRecoveryCheckpoint(false);
    const appearanceOnly = new Set([
      "toneMapping", "toneBrightness", "toneShadows", "toneHighlights",
      "toneCompression", "exposureCompensation", "whiteBalance",
      "postProcess", "postExposure", "postSaturation"
    ]);
    if (appearanceOnly.has(id)) {
      liveAppearance();
    } else {
      scheduleLivePreview(350, "render");
    }
  });
});
panoSettingPairs.forEach(([panoId, mainId]) => {
  const control = $(panoId);
  if (control) control.addEventListener("input", () => {
    syncMainSettingsFromPano();
    if (mainId === "exposureCompensation") {
      const balance = $("whiteBalance");
      if (balance) balance.checked = control.checked;
    }
    scheduleRecoveryCheckpoint(false);
    const appearanceOnly = new Set([
      "toneMapping", "toneBrightness", "toneShadows", "toneHighlights",
      "toneCompression", "exposureCompensation", "whiteBalance",
      "postProcess", "postExposure", "postSaturation"
    ]);
    if (appearanceOnly.has(mainId)) {
      liveAppearance();
    } else {
      scheduleLivePreview(350, "render");
    }
  });
});
if ($("resumeRecovery")) {
  $("resumeRecovery").onclick = async () => {
    $("resumeRecovery").disabled = true;
    const response = await fetch("/api/resume-recovery");
    $("resumeRecovery").disabled = false;
    if (!response.ok) { setStatus("There is no session to resume."); return; }
    $("recoveryBar").hidden = true;
    poll();
  };
}
if ($("dismissRecovery")) {
  $("dismissRecovery").onclick = async () => {
    $("recoveryBar").hidden = true;
    await resetEverything();
    setStatus("Starting fresh. Choose an image folder to begin.");
  };
}
if ($("mergeImages")) if ($("mergeImages")) $("mergeImages").onclick = mergeImages;
$("editorMerge").onclick = mergeImages;
$("preview").onclick = () => {
  if (needsOptimization) {
    // A user who adds control points and presses Stitch expects the points to
    // take effect.  Merge them first, then stitch automatically.
    pendingStitchAfterMerge = true;
    mergeImages();
    return;
  }
  stitchStartedAt = Date.now(); stitchActive = true; buildPreview(false);
};
// ---- update check ---------------------------------------------------------
const UPDATE_FOLDER_KEY = "panostitch.updateFolder";
function rememberedUpdateFolder() {
  try { return localStorage.getItem(UPDATE_FOLDER_KEY) || ""; }
  catch (error) { return ""; }
}
function rememberUpdateFolder(folder) {
  try { localStorage.setItem(UPDATE_FOLDER_KEY, folder); } catch (error) { /* private mode */ }
}
async function chooseBuildFolder(start) {
  const response = await fetch("/api/choose-folder", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({path: start || ""})});
  const data = await response.json().catch(() => ({}));
  if (!response.ok || !data.path) throw new Error(data.error || "No folder was selected.");
  return data.path;
}
let updateLatest = null;
function setUpdateResult(summary, command, latest) {
  updateLatest = latest || null;
  $("updateSummary").textContent = summary;
  $("updateCommand").textContent = command || "";
  $("updateCommand").hidden = !command;
  $("updateCopy").hidden = !command;
  if ($("updateInstall")) $("updateInstall").hidden = !updateLatest;
}
async function installUpdate() {
  if (!updateLatest) return;
  $("updateInstall").disabled = true;
  setUpdateResult(`Installing ${updateLatest.version}… a password dialog may appear.`, "");
  try {
    const response = await fetch("/api/update-install", {method:"POST", headers:{"Content-Type":"application/json"}, body:"{}"});
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const failure = new Error(data.error || "The update could not be installed.");
      failure.command = data.command || "";
      throw failure;
    }
    setUpdateResult(data.message || "Installed. Quit and reopen Panostitch to use it.", "");
  } catch (error) {
    // Keep the exact terminal command visible and copyable when the
    // graphical installer cannot complete.
    setUpdateResult(error.message || "The update could not be installed.",
                    error.command || "", updateLatest);
  } finally {
    $("updateInstall").disabled = false;
  }
}
async function fetchUpdateCheck(folder) {
  const response = await fetch("/api/update-check?folder=" + encodeURIComponent(folder || ""));
  const data = await response.json().catch(() => ({}));
  if (!response.ok || (data.error && !data.needs_folder)) {
    throw new Error(data.error || "Could not check for updates.");
  }
  return data;
}
async function checkForUpdates(pickFolder = false) {
  $("checkUpdates").disabled = true;
  $("updatePanel").hidden = false;
  setUpdateResult("Checking the build folder…", "");
  try {
    let folder = rememberedUpdateFolder();
    let data = null;
    if (!pickFolder) {
      // The server remembers the folder from an earlier run, so the dialog is
      // only needed the first time.
      data = await fetchUpdateCheck(folder);
    }
    if (pickFolder || !data || data.needs_folder || data.error) {
      const start = (data && data.folder) || folder;
      folder = await chooseBuildFolder(start);
      rememberUpdateFolder(folder);
      data = await fetchUpdateCheck(folder);
    }
    if (data.folder) rememberUpdateFolder(data.folder);
    if (data.newer && data.latest) {
      setUpdateResult(`Panostitch ${data.latest.version} is ready in ${data.folder}. You are running ${data.current}.`, data.command, data.latest);
    } else if (data.latest) {
      setUpdateResult(`Up to date: ${data.current}. The newest package in ${data.folder} is ${data.latest.version}.`, "");
    } else {
      setUpdateResult(`No panostitch_*.deb package was found in ${data.folder}.`, "");
    }
  } catch (error) {
    setUpdateResult(error.message || "Could not check for updates.", "");
  } finally {
    $("checkUpdates").disabled = false;
  }
}
if ($("updateInstall")) {
  $("updateInstall").onclick = installUpdate;
}
if ($("checkUpdates")) {
  $("checkUpdates").onclick = () => checkForUpdates(false);
  $("updateFolder").onclick = () => checkForUpdates(true);
  $("updateClose").onclick = () => { $("updatePanel").hidden = true; };
  $("updateCopy").onclick = async () => {
    const command = $("updateCommand").textContent;
    try {
      await navigator.clipboard.writeText(command);
      $("updateCopy").textContent = "Copied";
      setTimeout(() => { $("updateCopy").textContent = "Copy install command"; }, 1500);
    } catch (error) {
      $("updateSummary").textContent = "Select the command above and copy it by hand.";
    }
  };
}
$("editorBack").onclick = async () => {
  // If points have been added since the last merge, tell the user the
  // panorama on screen is still the old stitch before closing.
  if (needsOptimization) {
    await showAppConfirm("Restitch needed",
      "The image needs to be restitched to reflect the new control points. Click Stitch Image on the main screen after this window closes.");
  }
  // The browser and the desktop both allow the editor to close itself.
  // If a policy keeps the window open, load the main page in it instead.
  if (window.opener && !window.opener.closed) {
    try { window.opener.focus(); } catch (error) {}
  }
  window.close();
  setTimeout(() => { if (window.opener && !window.opener.closed) window.location.href = location.pathname; }, 200);
};
$("openViewer").onclick = async () => {
  markStep(5);
  $("openViewer").disabled = true; showProgress("Opening panorama viewer", "Starting the 360 viewer…", 10); setStatus("Opening the panorama in the 360 viewer…");
  const response = await fetch("/api/open-viewer", {method:"POST", headers:{"Content-Type":"application/json"}, body:"{}"});
  const data = await response.json();
  hideProgress();
  setStatus(data.message || data.error || "The 360 viewer could not be opened.");
  $("openViewer").disabled = !response.ok;
};
$("cancelProgress").onclick = async () => {
  $("cancelProgress").disabled = true;
  $("progressDetail").textContent = "Cancelling…";
  setStatus("Cancelling the current operation…");
  await fetch("/api/cancel", {method:"POST", headers:{"Content-Type":"application/json"}, body:"{}"});
};
async function saveFinished() {
  const buttons = [$("save"), $("panoSave")].filter(Boolean);
  buttons.forEach(button => button.disabled = true);
  setStatus("Opening the save dialog…");
  const chooser = await fetch("/api/choose-save-path", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({path: $("savePath").value})});
  const choice = await chooser.json();
  if (!chooser.ok || !choice.path) {
    setStatus(choice.error || "No save location was selected.");
    buttons.forEach(button => button.disabled = false);
    return;
  }
  $("savePath").value = choice.path;
  showProgress("Saving panorama", "Writing the equirectangular image…", 0, true);
  setStatus("Saving the panorama as it looks now…");
  const response = await fetch("/api/save", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({path: $("savePath").value})});
  const data = await response.json();
  if (!response.ok) {
    hideProgress();
    setStatus(data.error || "Could not save the panorama.");
    buttons.forEach(button => button.disabled = false);
    return;
  }
  markStep(8);
  poll();
}
$("save").onclick = saveFinished;
if ($("panoSave")) $("panoSave").onclick = saveFinished;
</script>
</body>
</html>"""


def _state_root() -> Path:
    """Where masks, sessions and timings live.

    The program used to write under a differently named directory.  On the
    first run after the rename that directory is adopted as-is, so masks,
    saved projects and session artifacts are not orphaned.  If the rename
    fails the old path keeps being used, which is better than starting empty.
    """
    base = Path.home() / ".local" / "state"
    current = base / "panostitch"
    previous = base / "panostitch2"
    if not current.exists() and previous.exists():
        try:
            previous.rename(current)
        except OSError:
            return previous
    return current


def _session_root() -> Path:
    return _state_root() / "sessions"


def _instance_file() -> Path:
    root = _session_root().parent
    root.mkdir(parents=True, exist_ok=True)
    return root / "instance.json"


def _port_answers(host: str, port: int) -> bool:
    import socket
    try:
        with socket.create_connection((host or "127.0.0.1", port), timeout=0.4):
            return True
    except OSError:
        return False


def _running_instance() -> Dict[str, Any] | None:
    """The app that is already serving, if any.

    Clicking the icon twice, or opening the installed copy while a development
    copy runs, used to start a second server on the next free port.  From the
    user's side that is two tabs, two versions and no way to tell which one the
    change applied to.  One instance is enough.
    """
    try:
        data = json.loads(_instance_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    port = data.get("port")
    if not isinstance(port, int) or not _port_answers(str(data.get("host") or "127.0.0.1"), port):
        return None
    return data


def _prune_sessions(keep: int = 2) -> None:
    """Delete old per-run artifact folders.

    Every Align writes source previews, pair overlays and a panorama into a
    new session folder; a ten-frame run is ~300-800 MB and nothing used to
    remove them.  Left alone that fills the disk, and a full disk shows up as
    unrelated failures (a control-point view that 'could not be written').
    The two most recent folders are kept, plus whichever one the recovery
    checkpoint still points at.
    """
    root = _session_root()
    if not root.is_dir():
        return
    try:
        folders = sorted((path for path in root.iterdir() if path.is_dir()),
                         key=lambda path: path.stat().st_mtime, reverse=True)
    except OSError:
        return
    keep_paths = {str(path) for path in folders[:keep]}
    try:
        recovered = _read_recovery() or {}
        if recovered.get("artifact_dir"):
            keep_paths.add(str(recovered["artifact_dir"]))
    except (OSError, ValueError):
        pass
    for folder in folders[keep:]:
        if str(folder) in keep_paths:
            continue
        shutil.rmtree(folder, ignore_errors=True)


def _free_gigabytes(path: Path) -> float:
    try:
        usage = shutil.disk_usage(path)
    except OSError:
        return 0.0
    return usage.free / (1024 ** 3)


def _new_session_dir(prefix: str) -> Path:
    root = _session_root()
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}-{time.time_ns()}"
    target.mkdir(parents=True, exist_ok=True)
    return target


def _project_patches_payload(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every saved patch, with its geometry, for a project file."""
    payload: List[Dict[str, Any]] = []
    for entry in state.get("patch_list") or []:
        try:
            data = Path(entry["file"]).read_bytes()
        except (OSError, KeyError):
            continue
        payload.append({
            "lat": float(entry["lat"]),
            "lon": float(entry["lon"]),
            "half": float(entry["half"]),
            "png": base64.b64encode(data).decode(),
        })
    return payload


def _read_picture(path: Path) -> "np.ndarray | None":
    """Load a picture, including formats only an editor can produce.

    PhotoCraft saves Photoshop files by default, and OpenCV cannot read those.
    ImageMagick can flatten the visible layers, so the composite the user sees
    is what gets used.
    """
    try:
        picture = cv2.imread(str(path))
    except Exception:
        picture = None
    if picture is not None:
        return picture
    if path.suffix.lower() in (".psd", ".psb", ".xcf", ".tga", ".exr"):
        for tool in ("magick", "convert"):
            executable = shutil.which(tool)
            if not executable:
                continue
            try:
                result = subprocess.run(
                    [executable, f"{path}[0]", "-flatten", "png:-"],
                    check=False, capture_output=True, timeout=120)
            except (OSError, subprocess.SubprocessError):
                continue
            if result.returncode == 0 and result.stdout:
                data = np.frombuffer(result.stdout, np.uint8)
                flattened = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if flattened is not None:
                    return flattened
    return None


def _newest_edited_picture(patch_path: Path, since: float) -> Path | None:
    """The newest picture an editor wrote near the patch, if any.

    Editors save where they please: the patches folder, the session folder it
    was opened from, or the state directory.  The patch is the oldest thing
    here, so the newest picture after it is the one that was just saved.
    """
    suffixes = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp",
                ".psd", ".psb", ".xcf", ".tga")
    skip = ("source_", "panorama", "initial_panorama")
    roots = [patch_path.parent, patch_path.parent.parent,
             patch_path.parent.parent.parent]
    best: Path | None = None
    best_time = since
    for root in roots:
        if not root or not root.is_dir():
            continue
        try:
            candidates = list(root.iterdir())
        except OSError:
            continue
        for item in candidates:
            try:
                if not item.is_file() or item == patch_path:
                    continue
                if item.suffix.lower() not in suffixes:
                    continue
                if item.name.startswith(skip):
                    continue
                stamped = item.stat().st_mtime
                if stamped > best_time:
                    best, best_time = item, stamped
            except OSError:
                continue
    return best


_PATCH_LOCK = threading.Lock()


def _apply_patch_entries(image: np.ndarray, entries: List[Dict[str, Any]]):
    """Apply saved patches in order; return the result and the ones applied."""
    result = image
    applied: List[Dict[str, Any]] = []
    for entry in entries:
        try:
            picture = cv2.imread(str(entry.get("file") or ""))
        except (OSError, TypeError, ValueError):
            picture = None
        if picture is None:
            continue
        try:
            result = patch_tools.apply(
                result, picture, float(entry["lat"]),
                float(entry["lon"]), float(entry["half"]))
        except (KeyError, TypeError, ValueError):
            continue
        applied.append(entry)
    return result, applied


def _apply_patches_to_overlay(out_dir: Path, overlay: str,
                              entries: List[Dict[str, Any]]) -> None:
    if not entries:
        return
    path = out_dir / overlay
    if not path.exists():
        return
    with _PATCH_LOCK:
        image = cv2.imread(str(path))
        if image is None:
            return
        patched, _ = _apply_patch_entries(image, entries)
        cv2.imwrite(str(path), patched, [cv2.IMWRITE_JPEG_QUALITY, 95])


def _reapply_saved_patches(out_dir: Path, panorama: str,
                           state: Dict[str, Any], lock: threading.Lock,
                           overlay: str) -> int:
    """Put the photographer's saved patches back onto a fresh render.

    A preview is a new render of the same capture, not a reason to throw away
    an edit.  ``panorama_base.jpg`` is always the unpatched render, so the
    patches stay stackable and the patch tool can keep using it.
    """
    with lock:
        entries = list(state.get("patch_list") or [])
    if not entries:
        return 0
    pano_path = out_dir / panorama
    with _PATCH_LOCK:
        image = cv2.imread(str(pano_path))
        if image is None:
            return 0
        shutil.copy2(pano_path, out_dir / "panorama_base.jpg")
        patched, applied = _apply_patch_entries(image, entries)
        cv2.imwrite(str(pano_path), patched, [cv2.IMWRITE_JPEG_QUALITY, 100])
        # The stitch map is a diagnostic of ownership, not the photograph.
        # Painting the patch over it erased the red lines and numbers around
        # the edited area, which is why the map looked "unsure" after a patch.
        # Leave the map alone; the edit belongs in the panorama and the 360
        # view, not in the ownership diagram.
        with lock:
            state["patch_list"] = applied
    return len(applied)


def _apply_pending_patches(out_dir: Path, panorama: str,
                           state: Dict[str, Any],
                           lock: threading.Lock) -> int:
    """Put a project's patches back after its panorama has been built."""
    pending = list(state.get("pending_patches") or [])
    if not pending:
        return 0
    state["pending_patches"] = []
    pano_path = out_dir / panorama
    image = cv2.imread(str(pano_path))
    if image is None:
        return 0
    # The panorama just written is the unpatched one, so keep it as the base and
    # apply every restored patch to it in turn.
    shutil.copy2(pano_path, out_dir / "panorama_base.jpg")
    entries: List[Dict[str, Any]] = []
    for index, item in enumerate(pending):
        try:
            raw = base64.b64decode(str(item.get("png") or ""))
            picture = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            picture = None
        if picture is None:
            continue
        name = f"patch_restored_{index}.png"
        cv2.imwrite(str(out_dir / name), picture)
        entry = {"id": f"restored-{index}", "lat": float(item["lat"]),
                 "lon": float(item["lon"]), "half": float(item["half"]),
                 "file": str(out_dir / name), "url": name}
        entries.append(entry)
        image = patch_tools.apply(image, picture, entry["lat"], entry["lon"],
                                  entry["half"])
    if entries:
        cv2.imwrite(str(pano_path), image, [cv2.IMWRITE_JPEG_QUALITY, 100])
        with lock:
            state["patch_list"] = entries
    return len(entries)


def _adopt_project_masks(project: Dict[str, Any]) -> bool:
    """Put a project's masks where this source folder will look for them.

    The mask directory is keyed by source folder, and before any images are
    loaded that key is still "default".  Restoring first meant the masks landed
    in a directory the folder would never consult, so a project opened with its
    masking intact on paper and missing on screen.
    """
    masks = project.pop("masks", None)
    if not isinstance(masks, dict):
        return False
    folder = str(project.get("image_folder") or "")
    if folder:
        _mask_folder["key"] = _mask_key(folder)
    _restore_project_masks(masks)
    return True


def _project_masks_payload() -> Dict[str, str]:
    """Every painted mask, encoded for a project file."""
    masks: Dict[str, str] = {}
    for path in sorted(_mask_dir().glob("mask_*.png")):
        try:
            index = int(path.stem.split("_")[1])
        except (IndexError, ValueError):
            continue
        try:
            masks[str(index)] = base64.b64encode(path.read_bytes()).decode()
        except OSError:
            continue
    return masks


def _restore_project_masks(masks: Dict[str, str]) -> None:
    """Replace the working masks with the ones a project carries."""
    root = _mask_dir()
    root.mkdir(parents=True, exist_ok=True)
    for name in root.glob("mask_*.png"):
        try:
            name.unlink()
        except OSError:
            pass
    for key, data in masks.items():
        try:
            index = int(key)
            (root / f"mask_{index}.png").write_bytes(base64.b64decode(data))
        except (OSError, ValueError, TypeError):
            continue


_mask_folder: Dict[str, str] = {"key": "default"}


def _mask_key(image_dir: str | None) -> str:
    """A stable, filesystem-safe key for one source folder."""
    if not image_dir:
        return "default"
    digest = hashlib.sha1(os.path.abspath(image_dir).encode("utf-8")).hexdigest()
    return digest[:16]


def _mask_dir() -> Path:
    """Where painted masks live for the current project.

    Masks are keyed by source folder.  A single global directory meant that
    loading any other folder either applied the wrong masks or wiped the ones
    the photographer had just painted, which is exactly what happened when a
    set was reloaded after masking.
    """
    root = _session_root().parent / "masks" / _mask_folder["key"]
    root.mkdir(parents=True, exist_ok=True)
    return root


def _masked_image_indices() -> List[int]:
    """Which images currently have a painted mask (white pixels)."""
    masked: List[int] = []
    for path in sorted(_mask_dir().glob("mask_*.png")):
        try:
            index = int(path.stem.split("_")[1])
        except (IndexError, ValueError):
            continue
        data = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if data is not None and bool((data > 127).any()):
            masked.append(index)
    return masked


def _clear_masks() -> None:
    root = _mask_dir()
    for path in root.glob("mask_*.png"):
        try:
            path.unlink()
        except OSError:
            pass


def _recovery_path() -> Path:
    root = _session_root()
    root.mkdir(parents=True, exist_ok=True)
    return root.parent / "recovery.json"


def _project_from_spec(spec: Dict[str, Any],
                       manual_points: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Build the reopenable project description from an alignment spec."""
    points = manual_points if manual_points is not None else spec.get("manual_points") or {}
    return {
        "format": "panostitch-project",
        "version": 2,
        "image_folder": str(spec.get("image_dir") or ""),
        "excluded_images": list(spec.get("excluded_images") or []),
        "image_order": list(spec.get("image_order") or []),
        "settings": dict(spec.get("settings") or {}),
        "manual_points": points,
        "save_path": str(spec.get("save_path") or ""),
        "alignment": {},
    }


def _write_recovery(state: Dict[str, Any], lock: threading.Lock) -> None:
    """Atomically save enough state to reopen a session after a crash."""
    keys = (
        "status", "progress", "operation", "message", "images", "verified",
        "best_inliers", "pairs", "panorama", "panorama_overlay",
        "panorama_stage", "quality_ok",
        "coverage_warnings", "coverage_pixels", "can_preview", "source_images",
        "manual_points", "run_spec", "lens", "optimizer", "layout",
        "kept_images", "rejected_images", "alignment_warning", "artifact_dir",
        "recovery_pending", "capture_roles", "project",
    )
    with lock:
        payload = {key: state[key] for key in keys if key in state}
    artifact_dir = payload.get("artifact_dir")
    if not artifact_dir or not Path(artifact_dir).is_dir():
        return
    payload["saved_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    target = _recovery_path()
    temporary = target.with_suffix(".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()


def _reset_recovery_for_new_build() -> None:
    """Start a freshly installed build with no earlier session.

    Comparing builds by version is what the user expects: install a new one and
    the first run is empty, instead of showing the previous build's alignment
    and thumbnails as if they had just been produced.
    """
    stamp = _recovery_path().parent / "last_version"
    try:
        previous = stamp.read_text(encoding="utf-8").strip()
    except OSError:
        previous = ""
    if previous and previous != __version__:
        # A new build starts a fresh alignment session, but manual control
        # points are the photographer's work.  Keep a recovery that carries
        # them so the user can resume the session and keep the points; the
        # rest of the recovery is only offered, never auto-restored.
        keep = False
        try:
            payload = json.loads(_recovery_path().read_text(encoding="utf-8"))
            points = payload.get("manual_points") or {}
            if not points:
                points = (payload.get("project") or {}).get("manual_points") or {}
            keep = any(bool(values) for values in points.values())
        except (OSError, ValueError, json.JSONDecodeError):
            keep = False
        if not keep:
            try:
                _recovery_path().unlink()
            except OSError:
                pass
    try:
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.write_text(__version__, encoding="utf-8")
    except OSError:
        pass


def _read_recovery() -> Dict[str, Any] | None:
    target = _recovery_path()
    try:
        with target.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    artifact_dir = payload.get("artifact_dir")
    if not artifact_dir or not Path(artifact_dir).is_dir():
        return None
    previous = payload.get("status", "unknown")
    if not isinstance(payload.get("project"), dict):
        spec = payload.get("run_spec")
        if isinstance(spec, dict):
            payload["project"] = _project_from_spec(
                spec, payload.get("manual_points") or spec.get("manual_points") or {})
    payload["status"] = "recovered"
    payload["recovery_pending"] = previous in ("running", "error", "optimized", "merged") or bool(payload.get("recovery_pending"))
    payload["message"] = (
        "Recovered the last Panostitch session from local checkpoint "
        f"({previous}). Your uploaded images and saved manual points are still available."
    )
    return payload


def _clear_recovery() -> None:
    try:
        _recovery_path().unlink()
    except FileNotFoundError:
        pass


# Names Panostitch itself writes.  Saving a panorama into the folder it was
# built from is easy to do, and the next load must not treat that result as an
# eleventh source image -- the matcher would happily try to align it.
# Panoramas written by earlier builds are still excluded from the source
# list: a finished panorama in the frames folder is not an input, whatever
# the program was called when it wrote it.
_OUTPUT_PREFIXES = ("panostitch-panorama", "panostitch_panorama",
                    "panostitch2-panorama", "panostitch2_panorama")


def _looks_like_output(path: Path) -> bool:
    stem = path.stem.lower()
    return any(stem == prefix or stem.startswith(prefix + "-")
               or stem.startswith(prefix + "_")
               for prefix in _OUTPUT_PREFIXES)


def _image_files(image_dir: str) -> List[Path]:
    root = Path(image_dir)
    return sorted(
        (path for path in root.iterdir()
         if path.is_file() and path.suffix.lower() in IMG_EXTS
         and not _looks_like_output(path)),
        key=lambda path: path.name,
    )


def _ordered_image_files(image_dir: str, image_order: List[str] | None = None,
                         excluded_names: set[str] | None = None) -> List[Path]:
    """Return files in the order confirmed in the source-image strip."""
    files = _image_files(image_dir)
    if excluded_names:
        files = [path for path in files if path.name not in excluded_names]
    if not image_order:
        return files
    by_name = {path.name: path for path in files}
    ordered = [by_name[name] for name in image_order if name in by_name]
    ordered_names = {path.name for path in ordered}
    ordered.extend(path for path in files if path.name not in ordered_names)
    return ordered


def _set_progress(state: Dict[str, Any], lock: threading.Lock,
                  percent: int, message: str,
                  operation: str = "Working") -> None:
    with lock:
        state.update(status="running", progress=max(0, min(100, int(percent))),
                     message=message, operation=operation)


class _AlignmentOnly(Exception):
    """Raised to skip panorama construction without reporting a failure."""


class _OperationCancelled(Exception):
    pass


def _raise_if_cancelled(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise _OperationCancelled()


def _load_images_with_progress(image_dir: str, state: Dict[str, Any],
                               lock: threading.Lock,
                               excluded_names: set[str] | None = None,
                               image_order: List[str] | None = None,
                               progress_start: int = 0,
                               progress_end: int = 100,
                               cancel: threading.Event | None = None,
                               skipped: List[str] | None = None
                               ) -> Tuple[List[Path], List[np.ndarray]]:
    files = _ordered_image_files(image_dir, image_order, excluded_names)
    if not files:
        raise ValueError(f"No images found in {image_dir!r}")
    images: List[np.ndarray] = []
    usable: List[Path] = []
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
            # One unreadable file used to abandon the whole folder, so a
            # leftover zero-byte JPEG looked like a broken program.  Skipping
            # is opt-in: the stitching paths must still refuse to silently
            # drop a frame the layout expects.
            if skipped is None:
                raise ValueError(f"Failed to read {path.name!r}")
            skipped.append(path.name)
            continue
        usable.append(path)
        images.append(image)
    _raise_if_cancelled(cancel)
    if not images:
        names = ", ".join(skipped or [path.name for path in files[:5]])
        raise ValueError(f"No image in this folder could be read: {names}")
    return usable, images


def _load_selected_pair_with_progress(
        image_dir: str, state: Dict[str, Any], lock: threading.Lock,
        selected_pair: Tuple[int, int], excluded_names: set[str] | None = None,
        image_order: List[str] | None = None,
        progress_start: int = 0, progress_end: int = 100,
        cancel: threading.Event | None = None
        ) -> Tuple[List[Path], List[np.ndarray]]:
    """Load only the two active editor images for a targeted optimization."""
    files = _ordered_image_files(image_dir, image_order, excluded_names)
    a, b = selected_pair
    if a == b or a < 0 or b < 0 or a >= len(files) or b >= len(files):
        raise ValueError("The selected control-point image pair is no longer available.")
    selected_files = [files[a], files[b]]
    images: List[np.ndarray] = []
    for number, path in enumerate(selected_files, 1):
        _raise_if_cancelled(cancel)
        with lock:
            fraction = number / len(selected_files)
            progress = progress_start + int((progress_end - progress_start) * fraction)
            state.update(
                status="running", progress=progress,
                operation="Loading selected images",
                message=f"Loading selected image {number}/2: {path.name}",
            )
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Failed to read {path.name!r}")
        images.append(image)
    _raise_if_cancelled(cancel)
    return selected_files, images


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
        editor_name = f"source_editor_{index}.jpg"
        editor_target = out_dir / editor_name
        if not cv2.imwrite(str(editor_target), image,
                           [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise ValueError(f"Could not write editor image for {path.name!r}")
        previews.append({
            "index": index,
            "name": path.name,
            "width": width,
            "height": height,
            "thumbnail": name,
            "editor": editor_name,
        })
    return previews


def _load_job(image_dir: str, state: Dict[str, Any],
              lock: threading.Lock, cancel: threading.Event,
              project: Dict[str, Any] | None = None) -> None:
    try:
        image_dir = os.path.abspath(os.path.expanduser(image_dir))
        _mask_folder["key"] = _mask_key(image_dir)
        with lock:
            state["masked_images"] = _masked_image_indices()
        out_dir = _new_session_dir("load")
        project = dict(project or {})
        project.setdefault("format", "panostitch-project")
        project.setdefault("version", 2)
        project.setdefault("alignment", {})
        project["image_folder"] = image_dir
        excluded_images = [str(name) for name in (project.get("excluded_images") or [])]
        image_order = [str(name) for name in (project.get("image_order") or [])]
        unreadable: List[str] = []
        files, images = _load_images_with_progress(
            image_dir, state, lock, set(excluded_images), image_order,
            progress_start=0, progress_end=100, cancel=cancel,
            skipped=unreadable)
        project["image_order"] = [path.name for path in files]
        project["excluded_images"] = excluded_images
        source_images = _save_source_previews(files, images, out_dir)
        with lock:
            state.clear()
            message = f"Loaded {len(images)} images from {image_dir}."
            if unreadable:
                shown = ", ".join(unreadable[:3])
                if len(unreadable) > 3:
                    shown += "…"
                message += (f" Skipped {len(unreadable)} unreadable "
                            f"{'file' if len(unreadable) == 1 else 'files'}: {shown}.")
            state.update(
                status="loaded",
                progress=100,
                message=message,
                unreadable=unreadable,
                images=len(images),
                source_images=source_images,
                artifact_dir=str(out_dir),
                project=project,
            )
        _write_recovery(state, lock)
        _prune_sessions()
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
    raw_i, fwd = lowe_matches(fi, fj, cfg, fi.index, fj.index)
    raw_j, bwd = lowe_matches(fj, fi, cfg, fj.index, fi.index)
    backward = dict(bwd)
    mutual = [(qi, ti) for qi, ti in fwd if backward.get(ti) == qi]
    manual = manual_points or []
    if cfg.lens_model == "circular_fisheye":
        pair = match_pair(fi, fj, cfg, manual)
        if (pair is None and len(mutual) >= 40
                and fi.index < 6 and fj.index < 6):
            # Thin overlaps between ring frames -- the frame that closes the
            # ring, in particular -- sit just under the ratio gate and then
            # cannot reach the inlier count.  One relaxed retry recovers them.
            # It is limited to ring frames: the same relaxation on the zenith
            # and nadir pairs loosened the polar solution (11.3 px against
            # 8.7 px) because a wide-angle pole pair can satisfy RANSAC
            # loosely while being geometrically poor.
            relaxed = copy.copy(cfg)
            relaxed.ratio = min(0.9, cfg.ratio + 0.12)
            relaxed.min_inliers = max(20, cfg.min_inliers // 2)
            pair = match_pair(fi, fj, relaxed, manual)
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
            }, points, None, None)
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
        }, points, pair.H, pair)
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
    }, points, homography, None)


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
        source = images[image_index]
        h0, w0 = source.shape[:2]
        # These views are shown at a few hundred pixels; drawing and encoding
        # them at 20 MP cost about 0.3 s each, four files per pair.
        scale = min(1.0, 1200.0 / max(h0, w0))
        if scale < 1.0:
            source = cv2.resize(source, None, fx=scale, fy=scale,
                                interpolation=cv2.INTER_AREA)
        view = source.copy()
        h, w = view.shape[:2]
        if scale < 1.0:
            display_points = [
                ((p[0][0] * scale, p[0][1] * scale),
                 (p[1][0] * scale, p[1][1] * scale), p[2])
                for p in display_points]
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
            raise ValueError(
                f"Could not write the {side} control-point view to {out_dir}. "
                "The most common cause is a full disk.")
        report[f"control_{side}"] = name


def _save_warp_preview(images: List[np.ndarray], report: Dict[str, Any],
                       homography: np.ndarray | None, path: Path) -> None:
    left, right = images[report["i"]], images[report["j"]]
    height, width = left.shape[:2]
    if max(height, width) > 1200:
        factor = 1200.0 / max(height, width)
        height, width = int(height * factor), int(width * factor)
        left = cv2.resize(left, (width, height), interpolation=cv2.INTER_AREA)
        right = cv2.resize(right, (width, height), interpolation=cv2.INTER_AREA)
        if homography is not None:
            homography = homography.copy()
            homography[0, :] /= factor
            homography[1, :] /= factor
            homography[2, :] /= factor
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


def _flag(settings: Dict[str, Any], name: str, default: bool) -> bool:
    value = settings.get(name, default)
    if isinstance(value, str):
        return value.strip().lower() not in ("", "0", "false", "no", "off")
    return bool(value)


def _resolve_threads(value: Any) -> int:
    """Threads for OpenCV, from the setting: 0 means every available core."""
    import os as _os
    try:
        requested = int(value)
    except (TypeError, ValueError):
        requested = 0
    available = _os.cpu_count() or 1
    if requested <= 0:
        return max(1, available)
    return max(1, min(requested, available))


def _apply_threads(value: Any) -> int:
    count = _resolve_threads(value)
    cv2.setNumThreads(count)
    return count


def _available_memory_bytes() -> int:
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def _safe_compose_megapix(image_count: int, wanted: float) -> tuple[float, str]:
    """Largest composition scale that fits in the memory this machine has.

    Measured rather than guessed: a full-resolution attempt at 112 MP on an
    8 GB machine reached 7.4 GB of RAM and 8.8 GB of swap before it stopped
    making progress, which implies about 145 bytes of working set per panorama
    pixel -- warped frames, blend pyramids and the result all live at once.
    Stitching should never put a machine into swap, so the scale is reduced to
    fit and the caller is told what happened and why.
    """
    if wanted <= 0:
        return wanted, ""
    available = _available_memory_bytes()
    if not available:
        return wanted, ""
    # Measured, not guessed: a 29.8 MP stitch peaked at 6.78 GB of resident
    # memory, which is about 244 bytes per panorama pixel once the interpreter,
    # the loaded frames and the features are counted.  The earlier figures of 6
    # and then 145 bytes were both optimistic, and an optimistic guard is how a
    # machine ends up in swap instead of finishing a stitch.
    # Measured again after the blend was banded: a 30.4 MP stitch peaked at
    # 4287 MB, against 6938 MB for the same size before.  That is 141 bytes per
    # panorama pixel; 160 is used here to keep a margin, since the figure came
    # from one machine and one capture.
    bytes_per_panorama_pixel = 160.0
    fill = 0.55                      # panorama area per frame, times frames
    budget = available * 0.85
    limit_mp = budget / (bytes_per_panorama_pixel * fill * max(1, image_count)
                         * 1e6)
    if wanted <= limit_mp:
        return wanted, ""
    capped = max(0.6, round(limit_mp, 1))
    panorama_mp = capped * fill * max(1, image_count)
    needed = (wanted * 1e6 * fill * image_count
              * bytes_per_panorama_pixel / 1e9)
    return capped, (f"This machine has {available / 1e9:.1f} GB free. Full "
                    f"resolution would need about {needed:.0f} GB of working "
                    f"memory and would push the machine into swap, so the "
                    f"stitch is running at {panorama_mp:.0f} MP instead.")


def _exposure_overrides(value: Any) -> Dict[int, float]:
    """Per-source EV offsets, keyed by integer source index."""
    if not isinstance(value, dict):
        return {}
    result: Dict[int, float] = {}
    for key, raw in value.items():
        try:
            index = int(key)
            ev = float(raw)
        except (TypeError, ValueError):
            continue
        if 0 <= index < 100:
            result[index] = max(-5.0, min(5.0, ev))
    return result


def _build_config(settings: Dict[str, Any], out_dir: Path) -> StitchConfig:
    return StitchConfig(
        cpu_threads=_resolve_threads(settings.get("cpu_threads", 0)),
        # Keep feature detection bounded, but give the difficult sofa/planter
        # and roof overlaps enough reliable points for a dense
        # control-point solve. Composition remains at the selected preview or
        # full output resolution below.
        max_features=6000,
        work_megapix=float(settings.get("work_megapix") or 1.5),
        # The known six-around layout now solves per-image yaw plus small
        # bounded pitch/roll corrections.  Give that constrained solve enough
        # iterations to settle before rendering the baseline preview.
        ba_max_iters=12,
        compose_megapix=-1.0,
        full_scale_factor=float(settings.get("full_scale_factor") or 1.0),
        # Seam routing needs enough spatial detail to bend around
        # furniture, roof beams, pots, and tile edges instead of producing
        # broad geometry-only cuts.  The direct six-image comparison showed
        # that 0.20 MP changes ownership paths substantially while preserving
        # the solved camera geometry and RMS.
        seam_megapix=0.60,
        exposure_compensation=_flag(settings, "exposure_compensation", True),
        image_exposure_ev=_exposure_overrides(settings.get("image_exposure_ev")),
        find_optimum_seams=_flag(settings, "find_optimum_seams", True),
        blend_bands=max(1, min(int(_number(settings, "blend_bands", 4)), 10)),
        tone_mapping=_flag(settings, "tone_mapping", True),
        tone_brightness=_number(settings, "tone_brightness", 0.20),
        tone_shadow_boost=max(0.0, _number(settings, "tone_shadow_boost", 0.18)),
        tone_highlight_reduce=max(0.0, _number(settings, "tone_highlight_reduce", 0.12)),
        tone_compression=max(0.0, _number(settings, "tone_compression", 0.15)),
        post_exposure_ev=_number(settings, "post_exposure_ev", 0.0),
        post_saturation=max(0.0, _number(settings, "post_saturation", 1.0)),
        white_balance=_flag(settings, "white_balance", False),
        post_process=_flag(settings, "post_process", True),
        save_diagnostics=False,
        lens_model=str(settings.get("lens_model", "circular_fisheye")),
        fisheye_optimize_distortion=_flag(
            settings, "fisheye_optimize_distortion", False),
        fisheye_optimize_focal=_flag(
            settings, "fisheye_optimize_focal", False),
        capture_layout=str(settings.get("capture_layout", "ring6_zenith_nadir")),
        surface=str(settings.get("surface", "spherical")),
        ratio=min(max(_number(settings, "ratio", 0.75), 0.5), 0.99),
        ransac_thresh_px=max(_number(settings, "ransac_thresh_px", 3.0), 0.5),
        min_inliers=max(int(_number(settings, "min_inliers", 30)), 4),
        diag_dir=str(out_dir / "diag"),
    ).validate()


def _capture_roles(settings: Dict[str, Any], count: int) -> List[str]:
    """Describe the intentional capture geometry in source-image order."""
    layout = str(settings.get("capture_layout", "ring6_zenith_nadir"))
    if layout == "ring6_zenith_patch":
        return (["ring"] * 6 + ["zenith", "patch"]
                if count == 8 else ["unspecified"] * count)
    if layout != "ring6_zenith_nadir":
        return ["unspecified"] * count
    if count == 6:
        return ["ring"] * 6
    if count == 8:
        return ["ring"] * 6 + ["zenith", "nadir"]
    if count == 9:
        return ["ring"] * 6 + ["zenith", "nadir", "nadir"]
    if count == 10:
        return ["ring"] * 6 + ["zenith", "nadir", "nadir", "patch"]
    return ["unspecified"] * count


def _capture_role_message(roles: List[str]) -> str:
    if roles == ["ring"] * 6:
        return " Capture roles: images 1–6 form the level 360° ring."
    if roles == ["ring"] * 6 + ["zenith", "patch"]:
        return (" Capture roles: images 1–6 ring, image 7 Zenith, "
                "image 8 the floor patch.")
    if roles == ["ring"] * 6 + ["zenith", "nadir"]:
        return " Capture roles: images 1–6 ring, image 7 Zenith, image 8 Nadir."
    if roles == ["ring"] * 6 + ["zenith", "nadir", "nadir"]:
        return (" Capture roles: images 1–6 ring, image 7 Zenith, "
                "images 8–9 the nadir pair.")
    if roles == ["ring"] * 6 + ["zenith", "nadir", "nadir", "patch"]:
        return (" Capture roles: images 1–6 ring, image 7 Zenith, images 8–9 "
                "the nadir pair, image 10 the floor patch.")
    return " Capture roles are unspecified for this image count/layout."


def _coverage_message(coverage_pixels: Dict[int, int]) -> str:
    if not coverage_pixels:
        return " Source pixel ownership is not available for this stage."
    ordered = sorted((int(index), int(count)) for index, count in coverage_pixels.items())
    detail = ", ".join(f"image {index + 1}: {count:,} px" for index, count in ordered)
    return " Source pixel ownership: " + detail + "."


def _save_panorama_editor_overlay(panorama: np.ndarray,
                                  label_map: np.ndarray,
                                  path: Path) -> None:
    """Save a stitch-map inspection view without changing the pano itself."""
    if panorama.shape[:2] != label_map.shape[:2]:
        raise ValueError("Panorama and stitch-label dimensions do not match")
    # The seam map is diagnostic.  Drawing the labels and red ownership edges
    # at 112 MP made every preview spend tens of seconds at "Writing the preview
    # image…"; a 2400-pixel display map is plenty to read.
    if panorama.shape[1] > 2400:
        _scale = 2400.0 / panorama.shape[1]
        panorama = cv2.resize(
            panorama, (2400, max(1, int(round(panorama.shape[0] * _scale)))),
            interpolation=cv2.INTER_AREA)
        label_map = cv2.resize(
            label_map, (panorama.shape[1], panorama.shape[0]),
            interpolation=cv2.INTER_NEAREST)
    overlay = panorama.copy()
    valid = label_map >= 0
    edge = np.zeros(valid.shape, dtype=np.uint8)
    for shifted_valid, shifted_labels in (
        (np.roll(valid, 1, axis=1), np.roll(label_map, 1, axis=1)),
        (np.roll(valid, -1, axis=1), np.roll(label_map, -1, axis=1)),
        (np.roll(valid, 1, axis=0), np.roll(label_map, 1, axis=0)),
        (np.roll(valid, -1, axis=0), np.roll(label_map, -1, axis=0)),
    ):
        edge |= (valid & ((~shifted_valid) | (label_map != shifted_labels))).astype(np.uint8)
    height, width = label_map.shape
    # Keep the seam lines the same apparent width at every output size.  The
    # map is generated at the panorama's resolution; a fixed 2-pixel line is
    # usable on the 3323-pixel preview but vanishes when the 14958-pixel save
    # is fitted to the window.  Scale both the line and the labels with width.
    line_px = max(2, int(round(width / 900.0)))
    edge = cv2.dilate(edge, np.ones((line_px, line_px), dtype=np.uint8)) > 0
    overlay[edge] = (0, 0, 255)

    # One number per *section*, not per image.  A frame can own several
    # disconnected patches (the poles and the nadir make this common); the
    # old single circular-mean label left most of them unnumbered.
    base_scale = (max(0.55, min(1.25, height / 900.0))
                  * max(1.0, width / 3323.0))
    min_area = max(900, int(round(width * height * 0.00025)))
    for source_index in sorted(int(value) for value in np.unique(label_map)
                               if int(value) >= 0):
        region = (label_map == source_index).astype(np.uint8)
        count, comp, stats, _ = cv2.connectedComponentsWithStats(
            region, connectivity=8)
        for comp_id in range(1, count):
            area = int(stats[comp_id, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            x0 = int(stats[comp_id, cv2.CC_STAT_LEFT])
            y0 = int(stats[comp_id, cv2.CC_STAT_TOP])
            w = int(stats[comp_id, cv2.CC_STAT_WIDTH])
            h = int(stats[comp_id, cv2.CC_STAT_HEIGHT])
            local = (comp[y0:y0 + h, x0:x0 + w] == comp_id).astype(np.uint8)
            dist = cv2.distanceTransform(local, cv2.DIST_L2, 3)
            preferred = dist.copy()
            preferred[:int(h * 0.22)] = 0
            preferred[int(h * 0.78):] = 0
            if preferred.max() > 0:
                dist = preferred
            py, px = np.unravel_index(int(np.argmax(dist)), dist.shape)
            radius = float(dist[py, px])
            text = str(source_index + 1)
            # Shrink the label until it fits inside the section; skip a
            # section too thin to hold even a small number.
            scale = base_scale
            while scale >= 0.42:
                thickness = max(1, int(round(scale * 2)))
                (tw, th), baseline = cv2.getTextSize(
                    text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
                if radius * 2.0 >= max(tw + 16, th + baseline + 12):
                    break
                scale -= 0.12
            if scale < 0.42:
                continue
            x = x0 + int(px)
            y = y0 + int(py)
            x = max(tw + 6, min(width - 6, x))
            y = max(th + baseline + 6, min(height - 6, y))
            cv2.rectangle(overlay, (x - tw - 7, y - th - baseline - 5),
                          (x + 5, y + 4), (235, 235, 235), -1)
            cv2.putText(overlay, text, (x - tw, y - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, (30, 30, 30),
                        thickness, cv2.LINE_AA)
    if not cv2.imwrite(str(path), overlay, [cv2.IMWRITE_JPEG_QUALITY, 100]):
        raise ValueError(f"Could not write panorama stitch map: {path}")


_SPHEREVIEW_FLATPAK_IDS = ("io.github.dynobo.sphereview",
                           "com.github.dynobo.sphereview")

# Viewers known to understand an equirectangular image.
_KNOWN_VIEWERS = (
    ("sphereview", "SphereView"),
    ("fspviewer", "FSPViewer"),
    ("panoviewer", "Panoviewer"),
)


def _flatpak_has(app_id: str) -> bool:
    try:
        result = subprocess.run(["flatpak", "info", app_id],
                                capture_output=True, timeout=10, text=True)
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def _detect_viewers() -> List[Dict[str, str]]:
    """360 viewers this machine can actually launch.

    Like the patch editor, the list comes from what is installed rather than
    from the desktop's default handler: the default image viewer opens an
    equirectangular image as a flat photograph.
    """
    found: List[Dict[str, str]] = []
    for command, name in _KNOWN_VIEWERS:
        path = shutil.which(command)
        if path:
            found.append({"id": f"native:{command}", "name": name,
                          "command": path})
    flatpak = shutil.which("flatpak")
    if flatpak:
        for app_id in _SPHEREVIEW_FLATPAK_IDS:
            if _flatpak_has(app_id):
                found.append({"id": f"flatpak:{app_id}",
                              "name": "SphereView (Flatpak)",
                              "command": flatpak})
    if shutil.which("xdg-open"):
        found.append({"id": "xdg-open",
                      "name": "System image viewer (not 360-aware)",
                      "command": "xdg-open"})
    return found


def _viewer_command(viewer_id: str, path: Path) -> tuple[str, list[str]] | None:
    if viewer_id.startswith("flatpak:"):
        app_id = viewer_id.split(":", 1)[1]
        flatpak = shutil.which("flatpak")
        if not flatpak or not _flatpak_has(app_id):
            return None
        try:
            inside_home = path.is_relative_to(Path.home().resolve())
        except AttributeError:  # pragma: no cover - Python < 3.9
            inside_home = str(path).startswith(str(Path.home().resolve()))
        access = (["--filesystem=home:ro"] if inside_home
                  else ["--filesystem=/tmp:ro"])
        return app_id, [flatpak, "run", *access, app_id, str(path)]
    if viewer_id.startswith("native:"):
        command = viewer_id.split(":", 1)[1]
        found = shutil.which(command)
        if not found:
            return None
        return command, [found, str(path)]
    if viewer_id == "xdg-open":
        found = shutil.which("xdg-open")
        if not found:
            return None
        return "system viewer", [found, str(path)]
    return None


def _open_in_viewer(path: Path, viewer_id: str = "") -> str:
    """Open the panorama in the chosen 360 viewer.

    Whatever happens, the reason comes back to the interface: the earlier
    version discarded the launcher's error output, so a machine with
    SphereView installed differently simply appeared to do nothing.
    """
    path = path.resolve()
    chosen = _viewer_command(viewer_id, path) if viewer_id else None
    if chosen is None:
        for candidate in _detect_viewers():
            chosen = _viewer_command(candidate["id"], path)
            if chosen:
                break
    if chosen is None:
        return (" No 360 viewer is available. Install SphereView or Panoview, or choose a "
                "viewer under Setup Camera.")
    name, command = chosen
    try:
        process = subprocess.Popen(
            command, start_new_session=True,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True)
    except OSError as exc:
        return f" Could not open {name}: {exc}"
    try:
        _, error_text = process.communicate(timeout=4)
    except subprocess.TimeoutExpired:
        return f" Opened in {name}."
    if process.returncode == 0:
        return f" Opened in {name}."
    detail = (error_text or "").strip().splitlines()
    return f" {name} could not open the panorama: {detail[-1] if detail else 'it exited immediately'}"


def _choose_folder(initial_path: str = "") -> Tuple[str | None, str | None]:
    """Open a native folder chooser when one is available on the desktop."""
    initial = Path(os.path.expanduser(initial_path))
    initial_arg = f"--filename={initial}{os.sep}" if initial.is_dir() else None
    choices = (
        ("zenity", ["--file-selection", "--directory",
                    "--title=Choose image folder", "--modal"]),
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


_UPDATE_PACKAGE = re.compile(
    r"^panostitch_(\d+)\.(\d+)\.(\d+)(?:\.(\d+))?(?:_[A-Za-z0-9.]+)?_all\.deb$",
    re.IGNORECASE)


def _version_key(text: str) -> Tuple[int, ...]:
    match = re.match(r"\s*(\d+)\.(\d+)\.(\d+)(?:\.(\d+))?", str(text or ""))
    if not match:
        return (0, 0, 0)
    return tuple(int(part) for part in match.groups() if part is not None)


def _install_update_package(package: str) -> Tuple[bool, str]:
    """Install a package with a desktop password prompt, or report why not.

    pkexec is tried first.  When there is no polkit agent (common on a remote
    session, or if polkit is not running) it falls back to sudo with a zenity
    askpass dialog, which is the same mechanism the desktop uses for any
    graphical privileged action.  On failure the caller still has the exact
    copy-paste command.
    """
    attempts = []
    if shutil.which("pkexec"):
        try:
            done = subprocess.run(
                ["pkexec", "apt", "install", "-y", "--reinstall",
                 "--allow-downgrades", package],
                capture_output=True, text=True, timeout=600)
            if done.returncode == 0:
                return True, ""
            attempts.append((done.stderr or done.stdout or "").strip()[-300:])
        except (OSError, subprocess.TimeoutExpired) as exc:
            attempts.append(str(exc))
    if shutil.which("sudo") and shutil.which("zenity"):
        askpass = None
        try:
            handle = tempfile.NamedTemporaryFile(
                "w", prefix="panostitch-askpass-", suffix=".sh",
                delete=False)
            askpass = handle.name
            handle.write('#!/bin/sh\nexec zenity --password '
                         '--title="Panostitch update"\n')
            handle.close()
            os.chmod(askpass, 0o700)
            env = dict(os.environ, SUDO_ASKPASS=askpass)
            done = subprocess.run(
                ["sudo", "-A", "apt", "install", "-y", "--reinstall",
                 "--allow-downgrades", package],
                capture_output=True, text=True, timeout=600, env=env)
            if done.returncode == 0:
                return True, ""
            attempts.append((done.stderr or done.stdout or "").strip()[-300:])
        except (OSError, subprocess.TimeoutExpired) as exc:
            attempts.append(str(exc))
        finally:
            if askpass:
                try:
                    os.unlink(askpass)
                except OSError:
                    pass
    detail = " ".join(part for part in attempts if part).strip()
    return False, detail[-400:]


def _installed_package_version() -> str:
    """The version dpkg has on disk; fall back to the code for a source run."""
    try:
        result = subprocess.run(
            ["dpkg-query", "-W", "-f=${Version}", "panostitch"],
            capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return __version__
    value = (result.stdout or "").strip()
    return value if result.returncode == 0 and value else __version__


def _update_folder_store() -> Path:
    """Where the last checked build folder is remembered, between runs."""
    return _recovery_path().parent / "update_folder"


def _check_for_updates(folder: str = "") -> Dict[str, Any]:
    """Look for a newer Panostitch package in the folder builds are copied to.

    The folder is remembered after the first successful check, so the button
    is one click after that.  Nothing is installed here: the answer is the
    package, its version and the exact command to install it.
    """
    folder = str(folder or "").strip()
    remembered = _update_folder_store()
    if not folder:
        try:
            folder = remembered.read_text(encoding="utf-8").strip()
        except OSError:
            folder = ""
    current = _installed_package_version()
    current_key = _version_key(current)
    result: Dict[str, Any] = {"current": current, "folder": folder,
                              "newer": False, "latest": None,
                              "package_count": 0}
    if not folder:
        result["needs_folder"] = True
        return result
    root = Path(folder).expanduser()
    if not root.is_dir():
        result["error"] = "That folder does not exist."
        return result
    try:
        root = root.resolve()
    except OSError:
        pass
    result["folder"] = str(root)
    packages = []
    for entry in root.glob("panostitch_*_all.deb"):
        match = _UPDATE_PACKAGE.match(entry.name)
        if not match:
            continue
        version = tuple(int(part) for part in match.groups() if part is not None)
        try:
            modified = entry.stat().st_mtime
        except OSError:
            modified = 0.0
        packages.append((version, modified, entry))
    result["package_count"] = len(packages)
    if not packages:
        return result
    version, _, newest = max(packages, key=lambda item: (item[0], item[1]))
    try:
        size = newest.stat().st_size
    except OSError:
        size = 0
    result["latest"] = {
        "version": ".".join(str(part) for part in version),
        "file": newest.name,
        "path": str(newest),
        "size": size,
    }
    # 1.0.100 replaces 1.0.100~preview1: the same numbers, but the preview
    # sorts first.  A plain tuple comparison alone would call them equal.
    result["newer"] = (version > current_key
                       or (version == current_key and "~" in current))
    result["command"] = (
        'sudo apt install --reinstall --allow-downgrades '
        f'"{newest}"')
    try:
        remembered.parent.mkdir(parents=True, exist_ok=True)
        remembered.write_text(str(root) + "\n", encoding="utf-8")
    except OSError:
        pass
    return result


def _choose_image_file(initial_path: str = "") -> Tuple[str | None, str | None]:
    """Open a native file chooser for an edited picture."""
    initial = Path(os.path.expanduser(initial_path))
    start = initial if initial.is_dir() else initial.parent
    choices = (
        ("zenity", ["--file-selection", "--title=Choose the edited patch",
                    f"--filename={start}{os.sep}", "--modal"]),
        ("kdialog", ["--getopenfilename", str(start), "image/*"]),
        ("yad", ["--file-selection", "--title=Choose the edited patch",
                 f"--filename={start}{os.sep}"]),
    )
    for name, arguments in choices:
        executable = shutil.which(name)
        if not executable:
            continue
        try:
            result = subprocess.run([executable, *arguments], check=False,
                                    capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return None, f"File chooser failed: {exc}"
        if result.returncode == 0:
            selected = result.stdout.strip()
            return (selected, None) if selected else (None, "No file was selected.")
        return None, "No file was selected."
    return None, "No native file chooser was found."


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
            initial = initial / "panostitch-project.panostitch" if initial.is_dir() else initial.with_suffix(".panostitch")
        initial_arg = f"--filename={initial}" if initial.parent.is_dir() else None
    else:
        initial_arg = f"--filename={initial}" if initial.is_file() else None
    title = "Save Panostitch project" if save else "Open Panostitch project"
    choices = (
        ("zenity", ["--file-selection", "--title=" + title, "--modal",
                    "--width=900", "--height=600",
                    "--file-filter=Panostitch project | *.panostitch"]
         + (["--save", "--confirm-overwrite"] if save else [])),
        ("kdialog", (["--getsavefilename", str(initial), title]
                      if save else ["--getopenfilename", str(initial.parent), title])),
        ("yad", ["--file-selection", "--title=" + title, "--center",
                 "--file-filter=Panostitch project | *.panostitch"]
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
    if target.suffix.lower() not in (".panostitch", ".json"):
        target = target.with_name(target.name + ".panostitch")
    return target


def _read_project_file(path: str) -> Dict[str, Any]:
    target = Path(os.path.expanduser(path)).resolve()
    if not target.is_file():
        raise ValueError(f"Project file does not exist: {target}")
    with target.open("r", encoding="utf-8") as handle:
        project = json.load(handle)
    if not isinstance(project, dict) or project.get("format") != "panostitch-project":
        raise ValueError("This is not a Panostitch project file.")
    version = int(project.get("version", 0))
    if version not in (1, 2):
        raise ValueError("This Panostitch project version is not supported.")
    project.setdefault("image_folder", "")
    project.setdefault("excluded_images", [])
    project.setdefault("image_order", [])
    project.setdefault("settings", {})
    project.setdefault("manual_points", {})
    project.setdefault("save_path", "")
    project.setdefault("alignment", {})
    # Version 1 projects are still valid.  Upgrade them in memory so the next
    # save writes the current native schema without requiring a conversion
    # command from the user.
    project["version"] = 2
    return project


def _write_project_file(path: str, project: Dict[str, Any]) -> Path:
    target = _project_file_path(path)
    if not target.parent.is_dir():
        raise ValueError("The project folder does not exist.")
    payload = dict(project)
    payload.update(format="panostitch-project", version=2)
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


def _project_alignment_snapshot(state: Dict[str, Any]) -> Dict[str, Any]:
    """Return the solved alignment metadata that belongs in a project file.

    The source photographs stay referenced by path; the project itself stores
    the reproducible settings and the solved camera layout, not a second copy
    of every photograph or the temporary rendered JPEGs.
    """
    snapshot: Dict[str, Any] = {}
    for key in (
            "status", "panorama_stage", "quality_ok", "optimizer",
            "kept_images", "rejected_images", "coverage_warnings",
            "coverage_pixels", "layout"):
        if key in state and state[key] is not None:
            snapshot[key] = state[key]
    artifact_dir = state.get("artifact_dir")
    layout_name = state.get("layout")
    if artifact_dir and layout_name:
        layout_path = Path(artifact_dir) / str(layout_name)
        try:
            with layout_path.open("r", encoding="utf-8") as handle:
                layout = json.load(handle)
            if isinstance(layout, dict):
                snapshot["camera_layout"] = layout
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    return snapshot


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
            # The old linspace selection followed descriptor order, which can
            # leave most displayed points in one textured area.  Sample the
            # overlap on a grid instead so the editor exposes points across
            # tiles, pillars, pots, and other useful geometry.
            grid_cols, grid_rows = 10, 8
            max_x = max((max(point[0][0], point[1][0])
                         for _, point in optional), default=1.0)
            max_y = max((max(point[0][1], point[1][1])
                         for _, point in optional), default=1.0)
            chosen_cells = set()
            sampled = []
            for index, point in optional:
                left, right, _ = point
                x = (left[0] + right[0]) * 0.5 / max(max_x, 1.0)
                y = (left[1] + right[1]) * 0.5 / max(max_y, 1.0)
                cell = (min(grid_cols - 1, max(0, int(x * grid_cols))),
                        min(grid_rows - 1, max(0, int(y * grid_rows))))
                if cell in chosen_cells:
                    continue
                chosen_cells.add(cell)
                sampled.append((index, point))
                if len(sampled) >= slots:
                    break
            if len(sampled) < slots:
                chosen = {index for index, _ in sampled}
                sampled.extend((index, point) for index, point in optional
                               if index not in chosen)
                sampled = sampled[:slots]
            optional = sampled
        entries = optional + mandatory
    payload: List[Dict[str, Any]] = []
    for _, ((left, right, inlier)) in entries:
        payload.append({
            "left": [float(left[0]), float(left[1])],
            "right": [float(right[0]), float(right[1])],
            "inlier": bool(inlier),
        })
    return payload


def _reports_from_layout(existing: List[Dict[str, Any]], result: Any,
                         manual_points: Dict[Tuple[int, int], List[Tuple[float, float, float, float]]]
                         ) -> List[Dict[str, Any]]:
    """Refresh editor correspondences from an optimizer-only stitch run.

    This deliberately does not create overlay or panorama images.  Existing
    artifact names are retained so the visual pair browser keeps working,
    while the point coordinates and optimizer statistics reflect the new
    camera layout.
    """
    old_by_pair = {(int(report.get("i", -1)), int(report.get("j", -1))): report
                   for report in existing}
    pair_by_key = {(pair.i, pair.j): pair for pair in result.pairs}
    # Only show pairs the matcher actually attempted.  Pairs with no possible
    # overlap (1 with 4, zenith with nadir) are skipped by the geometry-aware
    # candidate set, and listing them as empty "control point" rows implied
    # the user should act on something that cannot exist.
    attempted = set(getattr(result, "attempted_pairs", None) or [])
    skipped = 0
    reports: List[Dict[str, Any]] = []
    for a, b in itertools.combinations(range(len(result.features)), 2):
        key = (a, b)
        manual_here = manual_points.get(key)
        pair_here = pair_by_key.get(key)
        if pair_here is None and not manual_here:
            # Nothing to inspect and nothing to place: an unmatched pair is
            # either geometrically impossible or failed verification.  Both
            # are noise in a control-point list, so count and drop them.
            skipped += 1
            continue
        old = dict(old_by_pair.get(key) or {})
        manual = manual_here or []
        pair = pair_here
        base = {
            "i": a, "j": b,
            "keypoints_i": len(result.features[a].keypoints),
            "keypoints_j": len(result.features[b].keypoints),
            "raw_i": old.get("raw_i", 0), "raw_j": old.get("raw_j", 0),
            "lowe_i": old.get("lowe_i", 0), "lowe_j": old.get("lowe_j", 0),
            "mutual": old.get("mutual", 0),
            "manual_points": len(manual),
            "inliers": len(pair.pts_i) if pair is not None else 0,
            "confidence": float(pair.confidence) if pair is not None else 0.0,
            "status": "verified" if pair is not None else "not verified",
            "verified": pair is not None,
        }
        base.update({name: old[name] for name in
                     ("overlay", "control", "warp", "control_left", "control_right",
                      "overlay_scale", "overlay_left_width", "control_scale",
                      "control_left_width") if name in old})
        points: List[Tuple[Tuple[float, float], Tuple[float, float], bool]] = []
        if pair is not None:
            points.extend(
                [((float(left[0]), float(left[1])),
                  (float(right[0]), float(right[1])), True)
                 for left, right in zip(pair.pts_i, pair.pts_j)]
            )
        for value in manual:
            candidate = ((float(value[0]), float(value[1])),
                         (float(value[2]), float(value[3])), True)
            duplicate = any(
                np.hypot(point[0][0] - candidate[0][0],
                         point[0][1] - candidate[0][1]) < 1.0
                and np.hypot(point[1][0] - candidate[1][0],
                            point[1][1] - candidate[1][1]) < 1.0
                for point in points
            )
            if not duplicate:
                points.append(candidate)
        base["control_points"] = _editor_control_payload(points, len(manual))
        reports.append(base)
    return reports


def _reports_from_selected_pair(
        existing: List[Dict[str, Any]], result: Any,
        selected_pair: Tuple[int, int],
        manual_points: Dict[Tuple[int, int], List[Tuple[float, float, float, float]]]
        ) -> List[Dict[str, Any]]:
    """Replace only one pair report after a pair-only optimizer pass."""
    a, b = sorted(selected_pair)
    old_by_pair = {(int(report.get("i", -1)), int(report.get("j", -1))): report
                   for report in existing}
    old = dict(old_by_pair.get((a, b)) or {})
    pair = next((item for item in result.pairs if item.i == 0 and item.j == 1), None)
    if pair is None:
        raise ValueError("The selected image pair could not be recalibrated.")
    points: List[Tuple[Tuple[float, float], Tuple[float, float], bool]] = [
        ((float(left[0]), float(left[1])),
         (float(right[0]), float(right[1])), True)
        for left, right in zip(pair.pts_i, pair.pts_j)
    ]
    manual = manual_points.get((a, b), [])
    for value in manual:
        candidate = ((float(value[0]), float(value[1])),
                     (float(value[2]), float(value[3])), True)
        duplicate = any(
            np.hypot(point[0][0] - candidate[0][0],
                     point[0][1] - candidate[0][1]) < 1.0
            and np.hypot(point[1][0] - candidate[1][0],
                        point[1][1] - candidate[1][1]) < 1.0
            for point in points
        )
        if not duplicate:
            points.append(candidate)
    updated = dict(old)
    updated.update({
        "i": a, "j": b,
        "keypoints_i": len(result.features[0].keypoints),
        "keypoints_j": len(result.features[1].keypoints),
        "manual_points": len(manual),
        "inliers": len(pair.pts_i),
        "confidence": float(pair.confidence),
        "status": "verified",
        "verified": True,
        "control_points": _editor_control_payload(points, len(manual)),
    })
    reports = [updated if (int(report.get("i", -1)), int(report.get("j", -1))) == (a, b)
               else report for report in existing]
    if not any((int(report.get("i", -1)), int(report.get("j", -1))) == (a, b)
               for report in existing):
        reports.append(updated)
    return reports


def _reports_from_global_result(
        existing: List[Dict[str, Any]], result: Any,
        manual_points: Dict[Tuple[int, int], List[Tuple[float, float, float, float]]]
        ) -> List[Dict[str, Any]]:
    """Refresh the pair reports after a full global realignment."""
    old_by_pair = {(int(report.get("i", -1)), int(report.get("j", -1))): report
                   for report in existing}
    reports = [dict(report) for report in existing]
    updated_by_pair: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for pair in result.pairs:
        a, b = sorted((int(pair.i), int(pair.j)))
        points: List[Tuple[Tuple[float, float], Tuple[float, float], bool]] = [
            ((float(left[0]), float(left[1])),
             (float(right[0]), float(right[1])), True)
            for left, right in zip(pair.pts_i, pair.pts_j)
        ]
        manual = manual_points.get((a, b), [])
        for value in manual:
            candidate = ((float(value[0]), float(value[1])),
                         (float(value[2]), float(value[3])), True)
            duplicate = any(
                np.hypot(point[0][0] - candidate[0][0],
                         point[0][1] - candidate[0][1]) < 1.0
                and np.hypot(point[1][0] - candidate[1][0],
                             point[1][1] - candidate[1][1]) < 1.0
                for point in points
            )
            if not duplicate:
                points.append(candidate)
        old = dict(old_by_pair.get((a, b)) or {})
        old.update({
            "i": a, "j": b,
            "keypoints_i": len(result.features[a].keypoints),
            "keypoints_j": len(result.features[b].keypoints),
            "manual_points": len(manual),
            "inliers": len(pair.pts_i),
            "confidence": float(pair.confidence),
            "status": "verified",
            "verified": True,
            "control_points": _editor_control_payload(points, len(manual)),
        })
        updated_by_pair[(a, b)] = old
    for index, report in enumerate(reports):
        key = (int(report.get("i", -1)), int(report.get("j", -1)))
        if key in updated_by_pair:
            reports[index] = updated_by_pair[key]
    return reports


def _save_layout_artifact(result: Any, path: Path,
                          image_indices: List[int] | None = None) -> None:
    remap = (lambda index: image_indices[index]) if image_indices else (lambda index: index)
    payload = {
        "reference": remap(result.topology.reference),
        "kept": [remap(index) for index in result.topology.kept],
        "rejected": [remap(index) for index in result.topology.rejected],
        "cameras": {
            str(remap(index)): {
                "focal": float(camera.focal),
                "rotation": np.asarray(camera.R, dtype=float).tolist(),
            }
            for index, camera in result.cameras.items()
        },
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def _save_alignment_cache(result: Any, path: Path) -> None:
    """Persist the expensive feature/match stage for repeatable merge edits."""
    payload = {
        "version": 1,
        "features": result.features,
        "pairs": result.pairs,
        "topology": result.topology,
        "cameras_init": result.cameras_init,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary, path)


def _load_alignment_cache(path: Path) -> Dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        if not isinstance(payload, dict) or payload.get("version") != 1:
            return None
        if not all(key in payload for key in ("features", "pairs", "topology", "cameras_init")):
            return None
        return payload
    except (OSError, EOFError, pickle.PickleError, ValueError, TypeError):
        return None


def _merge_cached_alignment(cache: Dict[str, Any],
                            manual_points: Dict[Tuple[int, int], List[Tuple[float, float, float, float]]],
                            cfg: StitchConfig) -> Any:
    """Re-run global bundle adjustment without reading full-resolution pixels."""
    features = cache["features"]
    cached_pairs: List[PairMatch] = cache["pairs"]
    by_key = {(int(pair.i), int(pair.j)): pair for pair in cached_pairs}
    # A manual pair on frames the automatic matcher did not connect is not a
    # reason to abort the merge: rebuild that pair from the cached features and
    # the user's points (a pair missing from the saved alignment is exactly the
    # case manual control points are meant to solve).
    extra = match_missing_manual_pairs(features, cfg, manual_points, cached_pairs)
    if extra:
        cached_pairs = list(cached_pairs) + extra
        by_key = {(int(pair.i), int(pair.j)): pair for pair in cached_pairs}
    missing = [key for key in manual_points if key not in by_key]
    if missing:
        labels = ", ".join(f"{int(a) + 1}–{int(b) + 1}"
                           for a, b in sorted(missing))
        raise ValueError(
            f"manual points on pair {labels} could not be verified; "
            "add at least three accurate points on each pair")

    pairs: List[PairMatch] = []
    for original in cached_pairs:
        key = (int(original.i), int(original.j))
        values = manual_points.get(key, [])
        pts_i = np.asarray(original.pts_i, dtype=np.float32)
        pts_j = np.asarray(original.pts_j, dtype=np.float32)
        additions_i: List[np.ndarray] = []
        additions_j: List[np.ndarray] = []
        for value in values:
            left = np.asarray(value[:2], dtype=np.float32)
            right = np.asarray(value[2:4], dtype=np.float32)
            duplicate = any(
                float(np.linalg.norm(left - point)) < 1.0
                and float(np.linalg.norm(right - other)) < 1.0
                for point, other in zip(pts_i, pts_j)
            )
            if not duplicate:
                additions_i.append(left)
                additions_j.append(right)
        original_manual_count = min(
            int(getattr(original, "manual_count", 0)), len(pts_i))
        existing_manual_i = pts_i[:original_manual_count]
        existing_manual_j = pts_j[:original_manual_count]
        automatic_i = pts_i[original_manual_count:]
        automatic_j = pts_j[original_manual_count:]
        if additions_i:
            added_i = np.asarray(additions_i, dtype=np.float32)
            added_j = np.asarray(additions_j, dtype=np.float32)
            pts_i = np.vstack([existing_manual_i, added_i, automatic_i])
            pts_j = np.vstack([existing_manual_j, added_j, automatic_j])
        else:
            pts_i = np.vstack([existing_manual_i, automatic_i])
            pts_j = np.vstack([existing_manual_j, automatic_j])
        pairs.append(dataclasses.replace(
            original, pts_i=pts_i, pts_j=pts_j,
            manual_count=original_manual_count + len(additions_i)))

    topology = build_topology(len(features), pairs, require_all=True)
    cameras = copy.deepcopy(cache["cameras_init"])
    report = bundle_adjust(cameras, topology, cfg)
    return SimpleNamespace(
        panorama=np.zeros((1, 1, 3), dtype=np.uint8),
        corner=(0, 0), label_map=np.zeros((1, 1), dtype=np.int32),
        cameras=cameras, cameras_init=copy.deepcopy(cache["cameras_init"]),
        features=features, pairs=pairs, topology=topology,
        ba_report=report, surface_scale=float(np.median([c.focal for c in cameras.values()])),
        coverage_warnings=[], coverage_pixels={},
    )


_KNOWN_EDITORS = (
    ("photocraft", "PhotoCraft"),
    ("gimp", "GIMP"),
    ("krita", "Krita"),
    ("photoshop", "Photoshop (Wine)"),
    ("pinta", "Pinta"),
    ("inkscape", "Inkscape"),
)


def _ui_log_path() -> Path:
    root = _session_root().parent
    root.mkdir(parents=True, exist_ok=True)
    return root / "ui.log"


def _ui_log(level: str, message: str) -> None:
    """Record what the browser reports, so a silent button is not a mystery."""
    try:
        with open(_ui_log_path(), "a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{level}] {message}\n")
    except OSError:
        pass


def _ui_log_tail(limit: int = 80) -> List[str]:
    try:
        lines = _ui_log_path().read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    return lines[-limit:]


def _build_stamp() -> str:
    """Identify this exact source tree so the launcher can tell builds apart."""
    root = str(Path(__file__).resolve().parent.parent)
    try:
        result = subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, timeout=3)
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    newest = 0.0
    for path in Path(__file__).resolve().parent.glob("*.py"):
        newest = max(newest, path.stat().st_mtime)
    return f"mtime-{int(newest)}"


_BUILD = _build_stamp()


def _detect_editors() -> List[Dict[str, str]]:
    """Image editors this machine can actually launch.

    The patch round-trip needs an external editor, and the desktop's default
    image handler is usually a viewer, not an editor, so the list is built
    from what is installed rather than from the MIME association.
    """
    found: List[Dict[str, str]] = []
    for command, name in _KNOWN_EDITORS:
        path = shutil.which(command)
        if path:
            found.append({"id": command, "name": name, "command": path})
    try:
        default = subprocess.run(
            ["xdg-mime", "query", "default", "image/png"],
            capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        default = ""
    if default:
        found.append({"id": "default", "name": f"System default ({default})",
                      "command": "xdg-open"})
    return found


def _record_timing(started_at: float, settings: Dict[str, Any],
                   image_count: int, verified: int,
                   stages: Dict[str, float] | None = None) -> List[Dict[str, Any]]:
    """Append this alignment's duration to a small history file.

    The progress dialog shows one run at a time; a history is what turns
    "it feels slow" into a number that can be compared across builds and
    settings.
    """
    elapsed = round(time.time() - started_at, 1)
    entry = {
        "when": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seconds": elapsed,
        "images": image_count,
        "verified_pairs": verified,
        "layout": settings.get("capture_layout"),
        "detect": settings.get("_detect_megapix"),
    }
    if stages:
        # The breakdown is what makes "too slow" actionable: without it the
        # next optimisation is a guess.
        entry["stages"] = {name: round(float(seconds), 2)
                           for name, seconds in stages.items()}
    path = _session_root().parent / "timings.jsonl"
    try:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")
    except OSError:
        pass
    history: List[Dict[str, Any]] = []
    try:
        with open(path, "r", encoding="utf-8") as handle:
            history = [json.loads(line) for line in handle if line.strip()][-20:]
    except (OSError, ValueError):
        history = [entry]
    return history


def _format_duration(seconds: float) -> str:
    """Human duration for the alignment banner."""
    total = int(round(seconds))
    minutes, rest = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    parts = []
    if hours:
        parts.append(f"{hours} hour" + ("s" if hours != 1 else ""))
    if minutes:
        parts.append(f"{minutes} minute" + ("s" if minutes != 1 else ""))
    if rest or not parts:
        parts.append(f"{rest} second" + ("s" if rest != 1 else ""))
    return " ".join(parts)


def _format_duration_message(seconds: float) -> str:
    return f" Alignment completed in {_format_duration(seconds)}."


def _run_job(image_dir: str, settings: Dict[str, Any],
             manual_points: Dict[str, Any],
             excluded_images: List[str],
             image_order: List[str],
             state: Dict[str, Any], lock: threading.Lock,
             cancel: threading.Event,
             project: Dict[str, Any] | None = None) -> None:
    started_at = time.time()
    try:
        image_dir = os.path.abspath(os.path.expanduser(image_dir))
        stamp = time.strftime("%Y%m%d-%H%M%S")
        out_dir = _new_session_dir("run")
        files, images = _load_images_with_progress(
            image_dir, state, lock, set(excluded_images or []), image_order,
            progress_start=0, progress_end=12, cancel=cancel)
        _raise_if_cancelled(cancel)
        source_images = _save_source_previews(files, images, out_dir)
        cfg = _build_config(settings, out_dir)
        _apply_threads(getattr(cfg, "cpu_threads", 0))
        normalized_manual = _normalize_manual_points(manual_points)
        _set_progress(state, lock, 14,
                      f"Loaded {len(images)} images. Detecting features…",
                      "Aligning images")
        def detect_progress(done: int, total: int) -> None:
            _raise_if_cancelled(cancel)
            _set_progress(
                state, lock, 14 + int(16 * done / max(total, 1)),
                f"Detecting features ({done}/{total})", "Aligning images")

        mask_arrays = load_mask_files(_mask_dir())
        phase_started = time.time()
        features = detect_features(images, cfg, detect_progress,
                                   masks=mask_arrays)
        phase_times = {"detect": time.time() - phase_started}
        phase_started = time.time()
        reports: List[Dict[str, Any]] = []
        pairs: List[Any] = []
        combinations = (candidate_pairs(len(features), cfg.capture_layout)
                        or list(itertools.combinations(range(len(features)), 2)))
        for pair_number, (a, b) in enumerate(combinations, 1):
            _raise_if_cancelled(cancel)
            _set_progress(
                state, lock, 30 + int(25 * (pair_number - 1) / max(len(combinations), 1)),
                f"Matching image pair {a + 1} → {b + 1} ({pair_number}/{len(combinations)})",
                "Aligning images")
            report, points, homography, pair_match = _pair_report(
                features[a], features[b], cfg,
                normalized_manual.get((a, b), []))
            if pair_match is not None:
                pairs.append(pair_match)
            report["overlay"] = f"pair_{a + 1}_{b + 1}.jpg"
            report["control"] = f"control_{a + 1}_{b + 1}.jpg"
            report["warp"] = f"warp_{a + 1}_{b + 1}.jpg"
            report["control_points"] = _editor_control_payload(
                points, len(normalized_manual.get((a, b), [])))
            # Unverified pairs are no longer shown in the UI, so rendering
            # four artefacts for each of them only slows the pass down.
            if report["verified"]:
                _save_overlay(images, report, points, out_dir / report["overlay"])
                _save_control_points(images, report, points, out_dir / report["control"])
                _save_control_point_views(images, report, points, out_dir)
                _save_warp_preview(images, report, homography, out_dir / report["warp"])
            reports.append(report)
        _raise_if_cancelled(cancel)
        phase_times["match+report"] = time.time() - phase_started
        verified = sum(1 for r in reports if r["verified"])
        best = max((r["inliers"] for r in reports), default=0)
        message = f"Inspected {len(images)} images and {len(reports)} pairs; {verified} verified."
        initial_panorama = None
        initial_panorama_overlay = None
        initial_layout = None
        initial_message = " Initial panorama unavailable until the overlap graph has enough connected pairs."
        initial_coverage_warnings: List[int] = []
        initial_coverage_pixels: Dict[str, int] = {}
        # Alignment solves the cameras.  Building the panorama is the slow
        # part -- warping, seam finding and blending -- and it is deferred to
        # an explicit preview, so waiting for it is a separate decision.
        build_panorama = bool(settings.get("build_panorama_on_align", False))
        initial_result = None
        if build_panorama:
            _set_progress(state, lock, 57,
                          message + " Building the initial alignment panorama…",
                          "Building initial panorama")
        try:
            if not build_panorama:
                # Solve the cameras without rendering anything: warp, seam and
                # blend are the expensive stages and Preview does them on
                # request.  The solved layout is cached so Preview can reuse it
                # instead of repeating detection and matching.
                solve_started = time.time()
                solver_cfg = copy.copy(cfg)
                solver_cfg.min_inliers = min(cfg.min_inliers, 6)
                solver_cfg.min_confidence = 0.0
                solved = PanoStitcher(solver_cfg).stitch(
                    images, normalized_manual, optimize=True, render=False,
                    features=features, mask_images=mask_arrays)
                _save_alignment_cache(solved, out_dir / "alignment_cache.pkl")
                initial_layout = "global_layout.json"
                _save_layout_artifact(solved, out_dir / initial_layout)
                phase_times["solve"] = time.time() - solve_started
                initial_message = " Cameras solved. Click Stitch Image to build the panorama."
                raise _AlignmentOnly()
            initial_cfg = copy.copy(cfg)
            initial_cfg.min_inliers = min(cfg.min_inliers, 6)
            initial_cfg.min_confidence = 0.0
            # The initial panorama is the user's first visual result, so it
            # must use the same constrained camera optimization as Preview.
            # Otherwise the UI would show the known-layout starting poses and
            # hide the better alignment already available to the optimizer.
            # Wide enough for the on-screen stitch map (about 2600 px) and
            # no wider: composition is the most expensive stage on a
            # two-core machine, and the Preview button re-renders at 1.5 MP
            # for anyone who wants to inspect detail.
            initial_cfg.compose_megapix = 0.9
            initial_cfg.ba_max_iters = max(initial_cfg.ba_max_iters, 12)
            def initial_progress(percent: int, detail: str) -> None:
                _raise_if_cancelled(cancel)
                _set_progress(
                    state, lock, 57 + int(42 * percent / 100),
                    detail, "Building initial panorama")

            initial_result = PanoStitcher(initial_cfg).stitch(
                images, normalized_manual, optimize=True,
                require_all_images=True,
                progress=initial_progress,
                mask_images=mask_arrays,
                features=features)
            _raise_if_cancelled(cancel)
            _save_alignment_cache(initial_result, out_dir / "alignment_cache.pkl")
            initial_layout = "global_layout.json"
            _save_layout_artifact(initial_result, out_dir / initial_layout)
            initial_coverage_warnings = list(initial_result.coverage_warnings)
            initial_coverage_pixels = {
                str(index + 1): int(count)
                for index, count in initial_result.coverage_pixels.items()
            }
            initial_panorama = "initial_panorama.jpg"
            # Keep the image suffix on the temporary file so OpenCV can
            # select the JPEG writer before the file is atomically renamed.
            initial_tmp = out_dir / ".initial_panorama.panostitch-tmp.jpg"
            if not cv2.imwrite(str(initial_tmp), initial_result.panorama,
                               [cv2.IMWRITE_JPEG_QUALITY, 100]):
                initial_panorama = None
            else:
                os.replace(initial_tmp, out_dir / initial_panorama)
                initial_panorama_overlay = "initial_panorama_editor.jpg"
                _save_panorama_editor_overlay(
                    initial_result.panorama, initial_result.label_map,
                    out_dir / initial_panorama_overlay)
                initial_message = " Initial panorama ready for inspection."
                initial_message += _coverage_message(initial_result.coverage_pixels)
                if initial_coverage_warnings:
                    labels = ", ".join(str(index + 1)
                                        for index in initial_coverage_warnings)
                    initial_message += (
                        f" Images {labels} have limited seam coverage in this"
                        " diagnostic view; Stitch Image will show the full result."
                    )
        except _AlignmentOnly:
            initial_message = " Cameras solved. Click Stitch Image to build the panorama."
        except _OperationCancelled:
            raise
        except Exception as exc:
            initial_message = f" Initial panorama unavailable: {exc}"
        if initial_result is not None:
            kept_images = [int(index) for index in initial_result.topology.kept]
            rejected_images = [int(index) for index in initial_result.topology.rejected]
        else:
            # No panorama was built, so the topology comes straight from the
            # matched graph rather than from the stitcher's result.
            try:
                graph = build_topology(len(features), pairs)
                kept_images = [int(index) for index in graph.kept]
                rejected_images = [int(index) for index in graph.rejected]
            except Exception:
                kept_images = list(range(len(images)))
                rejected_images = []
        with lock:
            state.clear()
            state.update(status="aligned", progress=100,
                         operation="Alignment complete",
                         message=message + initial_message + _format_duration_message(time.time() - started_at) + _capture_role_message(_capture_roles(settings, len(images))) + " Review the pairs, then stitch the panorama.",
                         elapsed_seconds=round(time.time() - started_at, 1),
                         timings=_record_timing(
                             started_at, settings, len(images), verified,
                             dict(initial_result.timer.durations,
                                  **phase_times)
                             if (initial_panorama and initial_result)
                             else phase_times),
                         images=len(images),
                         verified=verified, best_inliers=best, pairs=reports,
                         panorama=initial_panorama,
                         panorama_overlay=initial_panorama_overlay,
                         panorama_stage="initial",
                         render_cache=(initial_result.render_cache
                                       if (initial_panorama and initial_result) else None),
                         layout=initial_layout,
                         kept_images=kept_images,
                         rejected_images=rejected_images,
                         quality_ok=False,
                         coverage_warnings=initial_coverage_warnings,
                         coverage_pixels=initial_coverage_pixels,
                         can_preview=True, artifact_dir=str(out_dir),
                         source_images=source_images,
                         manual_points=manual_points,
                         run_spec={"image_dir": image_dir,
                                   "settings": settings,
                                   "manual_points": manual_points,
                                   "excluded_images": excluded_images,
                                   "image_order": [path.name for path in files]},
                         project=(dict(project) if isinstance(project, dict)
                                  else _project_from_spec(
                                      {"image_dir": image_dir,
                                       "settings": settings,
                                       "manual_points": manual_points,
                                       "excluded_images": excluded_images,
                                       "image_order": [path.name for path in files]},
                                      manual_points)),
                         capture_roles=_capture_roles(settings, len(images)),
                         lens={"model": cfg.lens_model,
                               "field_of_view_deg": cfg.fisheye_horizontal_fov_deg,
                               "projection_factor": cfg.fisheye_factor})
        _write_recovery(state, lock)
        _prune_sessions()
    except _OperationCancelled:
        with lock:
            state.clear()
            state.update(status="cancelled", progress=100,
                         operation="Alignment cancelled",
                         message="Alignment cancelled.")
    except Exception as exc:
        with lock:
            state.update(status="error", progress=100,
                         operation="Alignment failed",
                         message=f"Could not run test: {exc}",
                         can_preview=bool(state.get("run_spec")))


def _preview_job(state: Dict[str, Any], lock: threading.Lock,
                 updated_manual_points: Dict[str, Any] | None = None,
                 cancel: threading.Event | None = None,
                 live: bool = False,
                 live_mode: str = "render") -> None:
    started_at = time.time()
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
        image_order = list(spec.get("image_order") or [])
        out_dir = Path(artifact_dir)
        spec["manual_points"] = manual_points
        with lock:
            render_cache = state.get("render_cache") if live else None
            state.update(run_spec=spec, manual_points=manual_points)
        appearance_only = (live
                           and live_mode in ("appearance", "appearance_fast")
                           and bool(render_cache))
        if live and render_cache:
            _set_progress(state, lock, 8,
                          ("Applying live colour settings…"
                           if appearance_only else
                           "Reusing the solved camera layout for the live map…"),
                          "Updating Panorama Stitch Map")
            images = None
        else:
            _set_progress(state, lock, 2,
                          "Loading the selected images for panorama preview…",
                          "Building panorama preview")
            _, images = _load_images_with_progress(
                image_dir, state, lock, set(excluded_images), image_order,
                progress_start=2, progress_end=10, cancel=cancel)
        cfg = _build_config(settings, out_dir)
        _apply_threads(getattr(cfg, "cpu_threads", 0))
        if live and live_mode == "appearance_fast":
            # One band is a provisional colour preview while the slider
            # moves; the release event asks for the exact blend.
            cfg.blend_bands = 1
        # Preview by default, because it is for inspection.  When the output
        # size is set to full, compose at native resolution instead: the file
        # Save writes is this render, so the setting is what decides whether an
        # export is 6 MP or 112 MP.
        if settings.get("output_full") and not live:
            # Native scale is rendered in horizontal bands.  Only one strip of
            # warps is live at a time, so the 112 MP result fits this machine
            # instead of needing the 16 GB all-in-memory compose.
            # Live slider edits never take this path: a slider move must be a
            # preview-scale appearance render, not a ten-minute export.
            cfg.full_resolution = True
            cfg.compose_megapix = 1.0
            _set_progress(state, lock, 12,
                          "Rendering at full resolution in bands. This takes "
                          "about ten minutes and about 3.5 GB of memory…",
                          "Stitching at full resolution")
        else:
            cfg.compose_megapix = 1.0
        normalized_manual = _normalize_manual_points(manual_points)
        _set_progress(state, lock, 12,
                      ("Applying live colour settings…"
                       if appearance_only else
                       "Redrawing seams, blending, and colour settings…"
                       if live else
                       "Running optimizer and building panorama preview…"),
                      "Updating Panorama Stitch Map" if live
                      else "Building panorama preview")
        def preview_progress(percent: int, detail: str) -> None:
            _raise_if_cancelled(cancel)
            _set_progress(
                state, lock, 12 + int(84 * percent / 100),
                detail, "Updating Panorama Stitch Map" if live
                else "Building panorama preview")

        stitcher = PanoStitcher(cfg)
        if live and render_cache:
            result = stitcher.render_from_cache(
                render_cache, require_all_images=True,
                progress=preview_progress,
                appearance_only=appearance_only,
                keep_base=(live and live_mode == "appearance_fast"),
                cancel_check=lambda: _raise_if_cancelled(cancel))
        else:
            result = stitcher.stitch(
                images, normalized_manual, require_all_images=True,
                progress=preview_progress,
                mask_images=load_mask_files(_mask_dir()),
                cancel_check=lambda: _raise_if_cancelled(cancel))
        _raise_if_cancelled(cancel)
        panorama = "panorama.jpg"
        _set_progress(state, lock, 98, "Writing the preview image…",
                      "Building panorama preview")
        # OpenCV chooses the encoder from the filename extension.  A trailing
        # `.tmp` makes cv2.imwrite fail with "could not find a writer", even
        # though the final artifact is a JPEG.
        panorama_tmp = out_dir / ".panorama.panostitch-tmp.jpg"
        if not cv2.imwrite(str(panorama_tmp), result.panorama,
                           [cv2.IMWRITE_JPEG_QUALITY, 100]):
            raise ValueError("Could not write panorama preview")
        os.replace(panorama_tmp, out_dir / panorama)
        panorama_overlay = "panorama_editor.jpg"
        _save_panorama_editor_overlay(
            result.panorama, result.label_map, out_dir / panorama_overlay)
        # The freshly rendered panorama is the unpatched base for the patch
        # tool, whatever happens next.
        with _PATCH_LOCK:
            shutil.copy2(out_dir / panorama, out_dir / "panorama_base.jpg")
        # A preview is a new render of the same capture, not a reason to throw
        # away the photographer's patches.  Reapply them over the new render:
        # otherwise a live preview that finishes a few seconds after Apply
        # silently reverts the edit, and the patch file is deleted with it.
        with lock:
            pending_project_patches = bool(state.get("pending_patches"))
        if pending_project_patches:
            # A project carries its patches; they are restored onto the
            # panorama that has just been built, so reopening loses none.
            _apply_pending_patches(out_dir, panorama, state, lock)
        else:
            _reapply_saved_patches(out_dir, panorama, state, lock,
                                   panorama_overlay)
        report = result.ba_report
        quality_ok, residual_limit = alignment_quality(report, result.cameras)
        coverage_warnings = list(result.coverage_warnings)
        warning_parts = []
        if not quality_ok:
            warning_parts.append(
                f"Alignment warning: RMS {report.rms_after:.2f}px is above "
                f"the {residual_limit:.2f}px save target."
            )
        if coverage_warnings:
            labels = ", ".join(str(index + 1) for index in coverage_warnings)
            warning_parts.append(
                f"Coverage warning: image(s) {labels} have limited seam "
                "coverage in this preview."
            )
        height, width = result.panorama.shape[:2]
        size_note = f" Rendered at {width} × {height}."
        message = ("Panorama preview completed. Optimizer RMS: "
                   f"{report.rms_before:.2f}px → {report.rms_after:.2f}px."
                   + size_note
                   + _coverage_message(result.coverage_pixels)
                   + (" " + " ".join(warning_parts) if warning_parts else ""))
        with lock:
            # A full-resolution export has no preview cache of its own.  Keep
            # the previous preview cache so the next slider move is a fast
            # appearance render instead of a fresh solve.
            finished_cache = result.render_cache
            if (settings.get("output_full") and not live
                    and finished_cache is None):
                finished_cache = state.get("render_cache")
            state.update(status="done", progress=100,
                         operation="Preview complete", message=message,
                         panorama=panorama, panorama_overlay=panorama_overlay,
                         panorama_stage="optimized", can_preview=True,
                         preview_generation=int(
                             state.get("preview_generation") or 0) + 1,
                         timings=(None if live else _record_timing(
                             started_at, settings, len(images),
                             int(state.get("verified") or 0),
                             dict(result.timer.durations or {}))),
                         quality_ok=quality_ok and not coverage_warnings,
                         alignment_warning=(" ".join(warning_parts) or None),
                         coverage_warnings=coverage_warnings,
                         coverage_pixels={str(index + 1): int(count) for index, count in result.coverage_pixels.items()},
                         recovery_pending=False,
                         render_cache=finished_cache,
                         run_spec=spec,
                         manual_points=manual_points,
                         project=_project_from_spec(spec, manual_points),
                         optimizer={"rms_before": report.rms_before,
                                    "rms_after": report.rms_after,
                                    "iterations": report.iterations,
                                    "converged": report.converged})
        _write_recovery(state, lock)
        _prune_sessions()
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
        _write_recovery(state, lock)


def _optimize_job(state: Dict[str, Any], lock: threading.Lock,
                  updated_manual_points: Dict[str, Any] | None = None,
                  selected_pair: Tuple[int, int] | None = None,
                  cancel: threading.Event | None = None) -> None:
    """Save manual correspondences and optimize the selected pair only.

    Unlike the panorama preview job, this never warps, blends, or writes a
    panorama.  The existing panorama remains available for inspection while
    the selected pair's recalibrated layout and point data are stored in the
    current project state.
    """
    try:
        with lock:
            spec = dict(state.get("run_spec") or {})
            artifact_dir = state.get("artifact_dir")
            previous_reports = list(state.get("pairs") or [])
        if not spec or not artifact_dir:
            raise ValueError("Align images before optimizing control points")
        image_dir = str(spec["image_dir"])
        settings = dict(spec.get("settings") or {})
        manual_points = (dict(updated_manual_points)
                         if updated_manual_points is not None
                         else dict(spec.get("manual_points") or {}))
        excluded_images = list(spec.get("excluded_images") or [])
        image_order = list(spec.get("image_order") or [])
        if selected_pair is None:
            raise ValueError("Choose the two images to optimize in the control-points editor.")
        selected_pair = tuple(sorted((int(selected_pair[0]), int(selected_pair[1]))))
        out_dir = Path(artifact_dir)
        spec["manual_points"] = manual_points
        normalized_manual = _normalize_manual_points(manual_points)
        pair_manual = normalized_manual.get(selected_pair, [])
        _set_progress(state, lock, 2,
                      "Loading the two selected images for control-point optimization…",
                      "Optimizing control points")
        with lock:
            state.update(run_spec=spec, manual_points=manual_points)
        _, images = _load_selected_pair_with_progress(
            image_dir, state, lock, selected_pair, set(excluded_images), image_order,
            progress_start=2, progress_end=10, cancel=cancel)
        cfg = _build_config(settings, out_dir)

        def optimize_progress(percent: int, detail: str) -> None:
            _raise_if_cancelled(cancel)
            _set_progress(state, lock, 10 + int(0.88 * percent),
                          detail, "Optimizing control points")

        result = PanoStitcher(cfg).stitch(
            images, {(0, 1): pair_manual}, optimize=True, render=False,
            progress=optimize_progress)
        _raise_if_cancelled(cancel)
        reports = _reports_from_selected_pair(
            previous_reports, result, selected_pair, normalized_manual)
        layout_name = f"pair_layout_{selected_pair[0] + 1}_{selected_pair[1] + 1}.json"
        _save_layout_artifact(result, out_dir / layout_name,
                              image_indices=list(selected_pair))
        report = result.ba_report
        verified = sum(1 for item in reports if item["verified"])
        best = max((item["inliers"] for item in reports), default=0)
        message = (f"Saved {len(pair_manual)} manual control point(s) and optimized only images {selected_pair[0] + 1} and {selected_pair[1] + 1}. "
                   f"Optimizer RMS: {report.rms_before:.2f}px → {report.rms_after:.2f}px. "
                   "The existing panorama was left unchanged; add more points or open it in SphereView.")
        with lock:
            state.update(status="optimized", progress=100,
                         operation="Control points optimized", message=message,
                         images=state.get("images", len(images)), verified=verified,
                         best_inliers=best, pairs=reports,
                         can_preview=True, run_spec=spec,
                         manual_points=manual_points,
                         project=_project_from_spec(spec, manual_points),
                         layout=layout_name,
                         quality_ok=False,
                         alignment_warning=("The selected-pair alignment was "
                                            "updated; rebuild Preview before saving."),
                         optimizer={"rms_before": report.rms_before,
                                    "rms_after": report.rms_after,
                                    "iterations": report.iterations,
                                    "converged": report.converged})
        _write_recovery(state, lock)
        _prune_sessions()
    except _OperationCancelled:
        with lock:
            state.update(status="cancelled", progress=100,
                         operation="Optimization cancelled",
                         message="Control-point optimization cancelled. The previous panorama and saved points remain available.",
                         can_preview=True)
    except Exception as exc:
        with lock:
            state.update(status="error", progress=100,
                         operation="Optimization failed",
                         message=f"Could not optimize control points: {exc}",
                         can_preview=True)
        _write_recovery(state, lock)


def _merge_job(state: Dict[str, Any], lock: threading.Lock,
               updated_manual_points: Dict[str, Any] | None = None,
               cancel: threading.Event | None = None) -> None:
    """Apply all edited control points to one global panorama layout.

    This deliberately stops before warping and blending.  The separate Preview
    action renders the newly aligned panorama after the user has confirmed the
    global merge.
    """
    try:
        with lock:
            spec = dict(state.get("run_spec") or {})
            artifact_dir = state.get("artifact_dir")
            previous_reports = list(state.get("pairs") or [])
        if not spec or not artifact_dir:
            raise ValueError("Align images before merging control points")
        image_dir = str(spec["image_dir"])
        settings = dict(spec.get("settings") or {})
        manual_points = (dict(updated_manual_points)
                         if updated_manual_points is not None
                         else dict(spec.get("manual_points") or {}))
        excluded_images = list(spec.get("excluded_images") or [])
        image_order = list(spec.get("image_order") or [])
        out_dir = Path(artifact_dir)
        spec["manual_points"] = manual_points
        normalized_manual = _normalize_manual_points(manual_points)
        _set_progress(state, lock, 2,
                      "Loading the saved alignment for global realignment…",
                      "Merging images")
        with lock:
            state.update(run_spec=spec, manual_points=manual_points,
                         recovery_pending=True)
        cfg = _build_config(settings, out_dir)
        cache = _load_alignment_cache(out_dir / "alignment_cache.pkl")
        if cache is not None:
            _set_progress(state, lock, 20,
                          "Reusing the saved feature and match data; full-resolution images are not reloaded.",
                          "Merging images")
            result = _merge_cached_alignment(cache, normalized_manual, cfg)
            image_count = len(result.features)
        else:
            # Compatibility fallback for sessions created before the local
            # alignment cache existed.
            _set_progress(state, lock, 8,
                          "Saved alignment unavailable; loading images once to rebuild it…",
                          "Merging images")
            files, images = _load_images_with_progress(
                image_dir, state, lock, set(excluded_images), image_order,
                progress_start=8, progress_end=16, cancel=cancel)

            def merge_progress(percent: int, detail: str) -> None:
                _raise_if_cancelled(cancel)
                _set_progress(state, lock, 16 + int(0.82 * percent),
                              detail, "Merging images")

            result = PanoStitcher(cfg).stitch(
                images, normalized_manual, optimize=True, render=False,
                require_all_images=True,
                progress=merge_progress)
            image_count = len(images)
        _raise_if_cancelled(cancel)
        layout_name = "global_layout.json"
        _save_layout_artifact(result, out_dir / layout_name)
        reports = _reports_from_global_result(
            previous_reports, result, normalized_manual)
        report = result.ba_report
        quality_ok, residual_limit = alignment_quality(report, result.cameras)
        verified = sum(1 for item in reports if item["verified"])
        best = max((item["inliers"] for item in reports), default=0)
        rejected = ", ".join(str(index + 1) for index in result.topology.rejected)
        coverage = (f" Images kept in the global panorama: "
                    f"{len(result.topology.kept)}/{image_count}.")
        if rejected:
            coverage += f" Images rejected from the panorama: {rejected}."
        message = (
            "Your manual control points have been added and the panorama "
            "images have been recalibrated and realigned accordingly. "
            f"Optimizer RMS: {report.rms_before:.2f}px → "
            f"{report.rms_after:.2f}px." + coverage +
            " Click Preview to inspect the updated alignment before saving."
        )
        if not quality_ok:
            message += (f" Alignment warning: RMS {report.rms_after:.2f}px is "
                        f"above the {residual_limit:.2f}px save target; "
                        "saving stays disabled until the alignment is corrected.")
        with lock:
            state.update(status="merged", progress=100,
                         operation="Images merged and realigned",
                         message=message + _capture_role_message(_capture_roles(settings, image_count)), images=image_count,
                         verified=verified, best_inliers=best,
                         pairs=reports, can_preview=True,
                         run_spec=spec, manual_points=manual_points,
                         project=_project_from_spec(spec, manual_points),
                         layout=layout_name,
                         kept_images=[int(index) for index in result.topology.kept],
                         rejected_images=[int(index) for index in result.topology.rejected],
                         panorama_stage="stale",
                         render_cache=None,
                         quality_ok=False,
                         recovery_pending=False,
                         alignment_warning=(None if quality_ok else
                                            f"RMS {report.rms_after:.2f}px is above "
                                            f"the {residual_limit:.2f}px save target."),
                         optimizer={"rms_before": report.rms_before,
                                    "rms_after": report.rms_after,
                                    "iterations": report.iterations,
                                    "converged": report.converged})
        _write_recovery(state, lock)
        _prune_sessions()
    except _OperationCancelled:
        with lock:
            state.update(status="cancelled", progress=100,
                         operation="Merge cancelled",
                         message="Image merge cancelled. The previous panorama remains available.",
                         can_preview=True)
    except Exception as exc:
        with lock:
            state.update(status="error", progress=100,
                         operation="Merge failed",
                         message=f"Could not merge the panorama images: {exc}",
                         can_preview=True)
        _write_recovery(state, lock)


class _SaveCancelled(Exception):
    pass


def _save_job(target: Path, source: Path, state: Dict[str, Any],
              lock: threading.Lock, cancel: threading.Event,
              generation: int = 0) -> None:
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
                         saved_path=str(target),
                         saved_generation=generation)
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


def _reap_older_instances(host: str, first: int, last: int) -> int:
    """Stop servers left behind by earlier versions.

    Successive builds each took the next free port and the older ones stayed
    alive, so the ports filled up and a later launch could not start at all.
    Any server answering on the usual range that is not this version is asked
    to stop before this one starts.
    """
    import signal
    stopped = 0
    for candidate in range(first, last + 1):
        try:
            with urllib.request.urlopen(
                    f"http://{host}:{candidate}/api/version", timeout=0.35) as reply:
                info = json.loads(reply.read())
        except Exception:
            continue
        if info.get("name") not in ("panostitch", "panostitch2"):
            continue
        if info.get("version") == __version__ and info.get("build") == _BUILD:
            continue
        pid = info.get("pid")
        if not isinstance(pid, int) or pid == os.getpid():
            continue
        try:
            os.kill(pid, signal.SIGTERM)
            stopped += 1
            print(f"Stopped Panostitch {info.get('version')} on port {candidate}",
                  flush=True)
        except OSError:
            continue
    if stopped:
        time.sleep(1.0)
    return stopped


def launch(host: str = "127.0.0.1", port: int = 8765,
           initial_path: str = "", open_browser: bool = True,
           allow_multiple: bool = False,
           ready: Callable[[str], None] | None = None) -> None:
    # Use the machine's cores; the setting can lower this per run.
    _apply_threads(0)
    _prune_sessions()
    # A checkpoint from an earlier session is offered, not restored: rendering
    # it at startup made steps look completed that the user had not done in
    # this session, with thumbnails they had not loaded.
    _reset_recovery_for_new_build()
    pending_recovery = _read_recovery()
    state: Dict[str, Any] = {"status": "idle", "message": "Ready."}
    lock = threading.Lock()
    cancel_event = threading.Event()
    page = HTML.replace(
        "__INITIAL_PATH__",
        json.dumps(initial_path or ""),
    ).replace("__APP_VERSION__", __version__).replace(
      "__DEFAULT_SAVE__",
      str(Path.home() / "Pictures" / "panostitch-panorama.jpg"))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            if content_type.startswith(("text/html", "application/json")):
                # The page is rebuilt from Python on every restart; letting the
                # browser cache it means a normal reload can silently run the
                # previous interface.
                self.send_header("Cache-Control", "no-store, must-revalidate")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/":
                self._send(page.encode(), "text/html; charset=utf-8")
                return
            if parsed.path == "/api/state":
                with lock:
                    if "masked_images" not in state:
                        state["masked_images"] = _masked_image_indices()
                    payload = {k: v for k, v in state.items()
                               if k not in ("artifact_dir", "render_cache")}
                    payload["recovery_available"] = bool(
                        pending_recovery and state.get("status") == "idle"
                        and state.get("recovery_offered", True))
                    payload["unsaved"] = (
                        int(state.get("preview_generation") or 0)
                        > int(state.get("saved_generation") or 0))
                    body = json.dumps(payload).encode()
                self._send(body, "application/json")
                return
            if parsed.path == "/api/resume-recovery":
                with lock:
                    restore = pending_recovery
                    if not restore:
                        self._send(json.dumps({"error": "There is no session to resume."}).encode(),
                                   "application/json", 400)
                        return
                    state.clear()
                    state.update(restore)
                    state["recovery_offered"] = False
                    project = restore.get("project") or {}
                    folder = (project.get("image_folder")
                              or (restore.get("run_spec") or {}).get("image_dir") or "")
                    if folder:
                        # Resuming a saved session must find the masks that
                        # belong to that folder, exactly like a fresh load.
                        _mask_folder["key"] = _mask_key(folder)
                    state["masked_images"] = _masked_image_indices()
                self._send(b'{"ok":true}', "application/json")
                return
            if parsed.path == "/api/dismiss-recovery":
                with lock:
                    state["recovery_offered"] = False
                _clear_recovery()
                self._send(b'{"ok":true}', "application/json")
                return
            if parsed.path == "/api/version":
                self._send(json.dumps({
                    "name": "panostitch",
                    "version": __version__,
                    "build": _BUILD,
                    "pid": os.getpid(),
                    "source": str(Path(__file__).resolve().parent.parent),
                }).encode(), "application/json")
                return
            if parsed.path == "/api/ui-log":
                self._send(json.dumps({"lines": _ui_log_tail()}).encode(),
                           "application/json")
                return
            if parsed.path == "/api/system":
                available = _available_memory_bytes()
                self._send(json.dumps({
                    "available_gb": round(available / 1e9, 1),
                    "full_gb": round(20.3 * 1e6 * 0.55 * 10 * 145.0 / 1e9, 1),
                }).encode(), "application/json")
                return
            if parsed.path == "/api/viewers":
                self._send(json.dumps({"viewers": _detect_viewers()}).encode(),
                           "application/json")
                return
            if parsed.path == "/api/editors":
                self._send(json.dumps({"editors": _detect_editors()}).encode(),
                           "application/json")
                return
            if parsed.path == "/api/update-check":
                query = urllib.parse.parse_qs(parsed.query)
                folder = (query.get("folder") or [""])[0]
                self._send(json.dumps(_check_for_updates(folder)).encode(),
                           "application/json")
                return
            if parsed.path == "/api/masks":
                masked = _masked_image_indices()
                with lock:
                    state["masked_images"] = masked
                self._send(json.dumps({"masked": masked}).encode(),
                           "application/json")
                return
            if parsed.path.startswith("/api/mask/"):
                name = urllib.parse.unquote(parsed.path[len("/api/mask/"):])
                target = _mask_dir() / name
                if Path(name).name != name or not target.is_file():
                    self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
                    return
                self._send(target.read_bytes(), "image/png")
                return
            if parsed.path.startswith("/artifact/"):
                name = urllib.parse.unquote(parsed.path[len("/artifact/"):])
                with lock:
                    root = state.get("artifact_dir")
                # Patches live in their own folder so they are findable among
                # the twenty-odd files a session produces; nothing else may
                # reach into a subdirectory.
                allowed = Path(name).name == name or (
                    name.startswith("patches/") and ".." not in name
                    and Path(name).name == name.split("/", 1)[1])
                if not root or not allowed:
                    self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
                    return
                target = Path(root) / name
                if not target.is_file():
                    self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
                    return
                # The browser only needs a display copy.  Serving the native
                # 112 MP panorama made the browser tab decode and hold a
                # 448 MB bitmap; with the app, two app instances and Vivaldi
                # the tab could be killed while the user left it idle.  The
                # file on disk is unchanged, so Save still writes all 112 MP.
                mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
                if target.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    try:
                        import cv2 as _cv2
                        display = _cv2.imread(str(target))
                    except Exception:
                        display = None
                    if display is not None and display.shape[1] > 4096:
                        factor = 4096.0 / display.shape[1]
                        display = _cv2.resize(
                            display,
                            (4096, max(1, int(round(display.shape[0] * factor)))),
                            interpolation=_cv2.INTER_AREA)
                        ok, encoded = _cv2.imencode(
                            ".jpg", display, [_cv2.IMWRITE_JPEG_QUALITY, 92])
                        if ok:
                            self._send(encoded.tobytes(), "image/jpeg")
                            return
                self._send(target.read_bytes(), mime)
                return
            self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            endpoint = urllib.parse.urlparse(self.path).path
            if endpoint not in ("/api/load", "/api/run", "/api/preview", "/api/merge", "/api/optimize", "/api/checkpoint",
                                "/api/open-viewer", "/api/save",
                                "/api/choose-folder", "/api/choose-save-path",
                                "/api/choose-project-path", "/api/open-project", "/api/mask",
                                "/api/save-project", "/api/new-project",
                                "/api/update-install",
                                "/api/cancel", "/api/cancel-save", "/api/ui-log",
                                "/api/patch/extract", "/api/patch/apply",
                                "/api/patch/open", "/api/patch/discard",
                                "/api/patch/paint", "/api/patch/save",
                                "/api/choose-file", "/api/patch/replace"):
                self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            if endpoint == "/api/ui-log":
                _ui_log(payload.get("level") or "info",
                        str(payload.get("message") or ""))
                self._send(b'{"ok": true}', "application/json")
                return
            if endpoint == "/api/update-install":
                info = _check_for_updates("")
                latest = info.get("latest")
                if not info.get("newer") or not latest:
                    self._send(json.dumps({
                        "error": "No newer package is available in the build folder."
                    }).encode(), "application/json", 400)
                    return
                package = str(latest["path"])
                manual = (f'sudo apt install --reinstall --allow-downgrades '
                          f'"{package}"')
                installed, detail = _install_update_package(package)
                if not installed:
                    self._send(json.dumps({
                        "error": ("The automatic installer did not finish. "
                                  "Copy the command below into a terminal."
                                  + ((" " + detail) if detail else "")),
                        "command": manual,
                    }).encode(), "application/json", 400)
                    return
                self._send(json.dumps({
                    "ok": True,
                    "message": (f"Panostitch {latest['version']} installed. "
                                "Quit and reopen Panostitch to use it."),
                }).encode(), "application/json")
                return
            if endpoint == "/api/checkpoint":
                points = payload.get("manual_points") or {}
                project = payload.get("project")
                requested_pending = payload.get("recovery_pending")
                with lock:
                    if not state.get("artifact_dir"):
                        self._send(json.dumps({"error": "Align images before saving control-point recovery data."}).encode(),
                                   "application/json", 400)
                        return
                    if isinstance(state.get("run_spec"), dict):
                        state["run_spec"]["manual_points"] = points
                        if isinstance(project, dict) and isinstance(
                                project.get("settings"), dict):
                            state["run_spec"]["settings"] = dict(
                                project["settings"])
                    if requested_pending is None:
                        requested_pending = bool(state.get("recovery_pending"))
                    state.update(manual_points=points,
                                 recovery_pending=bool(requested_pending))
                    if isinstance(project, dict):
                        state["project"] = project
                _write_recovery(state, lock)
                self._send(b'{"ok":true}', "application/json")
                return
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
                restored = project.pop("patches", None)
                if isinstance(restored, list):
                    with lock:
                        state["pending_patches"] = [
                            entry for entry in restored if isinstance(entry, dict)]
                has_masks = _adopt_project_masks(project)
                with lock:
                    state["masks_from_project"] = has_masks
                    state["masked_images"] = _masked_image_indices()
                self._send(json.dumps({"project": project}).encode(),
                           "application/json")
                return
            if endpoint == "/api/save-project":
                try:
                    project = payload.get("project")
                    if not isinstance(project, dict):
                        raise ValueError("No project data was provided.")
                    # The browser owns the editable settings and manual
                    # points; the server owns the solved camera layout.  Join
                    # both sides at save time so a native project records the
                    # complete state without putting temporary binary caches
                    # into the JSON file.
                    with lock:
                        project = dict(project)
                        project["alignment"] = _project_alignment_snapshot(state)
                        # Masks belong to the work, not to whichever folder
                        # holds the frames, so they travel in the project file.
                        project["masks"] = _project_masks_payload()
                        project["patches"] = _project_patches_payload(state)
                    target = _write_project_file(str(payload.get("path", "")), project)
                except (OSError, TypeError, ValueError) as exc:
                    self._send(json.dumps({"error": f"Could not save project: {exc}"}).encode(),
                               "application/json", 400)
                    return
                self._send(json.dumps({"ok": True, "path": str(target)}).encode(),
                           "application/json")
                return
            if endpoint == "/api/mask":
                try:
                    index = int(payload.get("index", -1))
                    if index < 0:
                        raise ValueError("A mask needs an image index.")
                    target = _mask_dir() / f"mask_{index}.png"
                    data = payload.get("png")
                    if not data:
                        target.unlink(missing_ok=True)
                    else:
                        encoded = data.split(",", 1)[-1]
                        raw = base64.b64decode(encoded)
                        image = cv2.imdecode(np.frombuffer(raw, np.uint8),
                                             cv2.IMREAD_GRAYSCALE)
                        if image is None:
                            raise ValueError("Mask image could not be decoded.")
                        cv2.imwrite(str(target), image)
                        hidden = float((image > 127).mean() * 100.0)
                        print(f"mask saved: image {index + 1} ({hidden:.2f}% hidden)",
                              flush=True)
                    with lock:
                        state["masked_images"] = _masked_image_indices()
                except (OSError, ValueError, TypeError) as exc:
                    self._send(json.dumps({"error": str(exc)}).encode(),
                               "application/json", 400)
                    return
                self._send(b'{"ok":true}', "application/json")
                return
            if endpoint == "/api/new-project":
                with lock:
                    if state.get("status") == "running":
                        self._send(json.dumps({"error": "Finish or cancel the current operation first."}).encode(),
                                   "application/json", 409)
                        return
                    state.clear()
                    state.update(status="idle", message="New project ready.")
                # Masks are keyed by source folder and deliberately survive a
                # new project: the nadir masks hide the panohead and tripod,
                # and repainting them for every attempt would be absurd.
                _clear_recovery()
                cancel_event.clear()
                self._send(b'{"ok":true}', "application/json")
                return
            if endpoint in ("/api/cancel", "/api/cancel-save"):
                with lock:
                    active = state.get("status") == "running"
                if active:
                    cancel_event.set()
                    with lock:
                        state.update(message="Cancelling…")
                self._send(b'{"ok":true}', "application/json")
                return
            if endpoint == "/api/open-viewer":
                with lock:
                    source_root = state.get("artifact_dir")
                    panorama = state.get("panorama")
                    panorama_stage = state.get("panorama_stage")
                if panorama_stage not in ("initial", "optimized") or not source_root or not panorama:
                    self._send(json.dumps({"error": "Create a panorama before opening it in a viewer."}).encode(),
                               "application/json", 400)
                    return
                viewer_id = str(payload.get("viewer") or "").strip()
                message = _open_in_viewer(Path(source_root) / panorama, viewer_id)
                self._send(json.dumps({"ok": True, "message": message.strip()}).encode(),
                           "application/json")
                return
            if endpoint == "/api/save":
                output_path = str(payload.get("path", "")).strip()
                with lock:
                    source_root = state.get("artifact_dir")
                    panorama = state.get("panorama")
                    panorama_stage = state.get("panorama_stage")
                    quality_ok = state.get("quality_ok", True)
                    busy = state.get("status") == "running"
                    generation = int(state.get("preview_generation") or 0)
                if busy:
                    self._send(json.dumps({
                        "error": "Wait for the current preview to finish before saving."
                    }).encode(), "application/json", 409)
                    return
                # An initial panorama is a legitimate draft: the client
                # enables Save for it, and refusing here made the save dialog
                # complete and then silently write nothing.
                if (panorama_stage not in ("initial", "optimized")
                        or not source_root or not panorama):
                    self._send(json.dumps({"error": "Build a panorama before saving."}).encode(),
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
                                 args=(target, source, state, lock,
                                       cancel_event, generation),
                                 daemon=True).start()
                self._send(b'{"ok":true}',
                           "application/json")
                return
            if endpoint == "/api/preview":
                with lock:
                    if state.get("status") == "running":
                        self._send(json.dumps({
                            "error": "Another panorama operation is still running."
                        }).encode(), "application/json", 409)
                        return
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
                updated_settings = payload.get("settings")
                live = bool(payload.get("live"))
                live_mode = str(payload.get("live_mode") or "render")
                if live_mode not in ("appearance", "appearance_fast", "render"):
                    live_mode = "render"
                with lock:
                    if (isinstance(updated_settings, dict)
                            and isinstance(state.get("run_spec"), dict)):
                        state["run_spec"]["settings"] = updated_settings
                        state["project"] = _project_from_spec(
                            state["run_spec"], state.get("manual_points") or {})
                threading.Thread(target=_preview_job,
                                 args=(state, lock, updated_manual_points,
                                       cancel_event, live, live_mode),
                                 daemon=True).start()
                self._send(b'{"ok":true}', "application/json")
                return
            if endpoint == "/api/merge":
                with lock:
                    ready = bool(state.get("can_preview"))
                if not ready:
                    self._send(json.dumps({"error": "Align images before merging control points."}).encode(),
                               "application/json", 400)
                    return
                with lock:
                    state.update(status="running", progress=0,
                                 operation="Merging images",
                                 message="Starting global control-point merge…")
                cancel_event.clear()
                updated_manual_points = payload.get("manual_points")
                threading.Thread(target=_merge_job,
                                 args=(state, lock, updated_manual_points, cancel_event),
                                 daemon=True).start()
                self._send(b'{"ok":true}', "application/json")
                return
            if endpoint == "/api/patch/extract":
                with lock:
                    root = state.get("artifact_dir")
                    panorama = state.get("panorama")
                if not root or not panorama:
                    self._send(json.dumps(
                        {"error": "Stitch a panorama before editing a patch."}).encode(),
                        "application/json", 400)
                    return
                try:
                    lat = float(payload.get("lat", 0.0))
                    lon = float(payload.get("lon", 0.0))
                    half = float(payload.get("half", np.radians(60)))
                except (TypeError, ValueError):
                    self._send(b'{"error":"bad patch geometry"}', "application/json", 400)
                    return
                half = max(np.radians(8), min(np.radians(85), half))
                root_path = Path(root)
                pano_path = root_path / panorama
                # Cut from the unpatched panorama so a patch never contains an
                # earlier patch.  Only a saved patch leaves that copy behind:
                # opening the editor to look at it must leave no trace.
                base_path = root_path / "panorama_base.jpg"
                source = base_path if base_path.exists() else pano_path
                pano_image = cv2.imread(str(source))
                if pano_image is None:
                    self._send(b'{"error":"the panorama is not readable"}',
                               "application/json", 400)
                    return
                size = int(payload.get("size") or 0)
                if size <= 0:
                    size = max(768, min(3072, pano_image.shape[1] // 3))
                patch_image = patch_tools.extract(pano_image, lat, lon, half, size)
                patch_id = hashlib.sha1(
                    f"{time.time()}".encode()).hexdigest()[:8]
                name = f"patch_{patch_id}.png"
                folder = root_path / "patches"
                folder.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(folder / name), patch_image)
                entry = {"id": patch_id, "lat": lat, "lon": lon, "half": half,
                         "file": str(folder / name),
                         "url": f"patches/{name}",
                         "digest": hashlib.sha256(
                             (folder / name).read_bytes()).hexdigest()}
                with lock:
                    previous = state.get("patch_draft")
                    state["patch_draft"] = entry
                    if previous and previous.get("id") != entry["id"]:
                        try:
                            Path(previous["file"]).unlink()
                        except (OSError, KeyError):
                            pass
                self._send(json.dumps({"ok": True, **entry}).encode(),
                           "application/json")
                return
            if endpoint == "/api/choose-file":
                path, error = _choose_image_file(str(payload.get("path", "")))
                if not path:
                    self._send(json.dumps({"error": error}).encode(),
                               "application/json", 400)
                    return
                self._send(json.dumps({"path": path}).encode(), "application/json")
                return
            if endpoint == "/api/patch/replace":
                with lock:
                    draft = state.get("patch_draft")
                    items = list(state.get("patch_list") or [])
                if draft:
                    items = [draft]
                wanted = str(payload.get("id") or "")
                item = next((entry for entry in items if entry["id"] == wanted), None)
                if item is None:
                    self._send(b'{"error":"unknown patch"}', "application/json", 400)
                    return
                source = str(payload.get("path") or "")
                picture = _read_picture(Path(source)) if source else None
                if picture is None:
                    self._send(json.dumps(
                        {"error": "That file is not an image the editor could read."}).encode(),
                        "application/json", 400)
                    return
                # An editor that saves a copy elsewhere leaves the patch on disk
                # untouched; this is what brings the edited picture back.
                cv2.imwrite(str(item["file"]), picture)
                self._send(b'{"ok":true}', "application/json")
                return
            if endpoint == "/api/patch/save":
                with lock:
                    root = state.get("artifact_dir")
                    panorama = state.get("panorama")
                    draft = state.get("patch_draft")
                    items = list(state.get("patch_list") or [])
                    if draft:
                        items = items + [draft]
                if not root or not panorama or not items:
                    self._send(b'{"error":"no patch has been made yet"}',
                               "application/json", 400)
                    return
                root_path = Path(root)
                base_path = root_path / "panorama_base.jpg"
                if not base_path.exists():
                    # First saved patch: keep the clean panorama underneath so
                    # patches are reapplied rather than stacked.
                    shutil.copy2(root_path / panorama, base_path)

                # Adopt the editor's file *before* anything is applied.  Doing
                # it afterwards copied the edit into the patch but the panorama
                # had already been built from the old picture, which is exactly
                # "apply does nothing".
                edited = True
                adopted = ""
                if draft:
                    patch_path = Path(draft["file"])
                    try:
                        unchanged = bool(draft.get("digest")) and (
                            hashlib.sha256(patch_path.read_bytes()).hexdigest()
                            == draft["digest"])
                    except OSError:
                        unchanged = False
                    if unchanged:
                        try:
                            stamped = patch_path.stat().st_mtime
                        except OSError:
                            stamped = 0.0
                        newest = _newest_edited_picture(patch_path, stamped)
                        picture = _read_picture(newest) if newest else None
                        if picture is not None:
                            cv2.imwrite(str(patch_path), picture)
                            adopted = newest.name
                        else:
                            edited = False

                result = cv2.imread(str(base_path))
                if result is None:
                    self._send(b'{"error":"the unpatched panorama is not readable"}',
                               "application/json", 400)
                    return
                previous = cv2.imread(str(Path(root) / panorama))
                patch_file = str(draft["file"]) if draft else ""
                applied = 0
                for item in items:
                    picture = cv2.imread(str(item["file"]))
                    if picture is None:
                        continue
                    result = patch_tools.apply(result, picture,
                                               float(item["lat"]), float(item["lon"]),
                                               float(item["half"]))
                    applied += 1
                cv2.imwrite(str(root_path / panorama), result,
                            [cv2.IMWRITE_JPEG_QUALITY, 100])
                # Leave the stitch-map overlay alone: it is an ownership
                # diagram, not the photograph.  Painting the patch over it
                # hid the red lines and numbers around the edited area.
                with lock:
                    state["patch_list"] = items
                    state["patch_draft"] = None
                changed = True
                if previous is not None and previous.shape == result.shape:
                    difference = np.abs(previous.astype(np.int16)
                                        - result.astype(np.int16)).mean()
                    changed = bool(difference > 0.05)
                self._send(json.dumps({"ok": True, "applied": applied,
                                       "changed": changed, "edited": edited,
                                       "adopted": adopted,
                                       "patch_file": patch_file}).encode(),
                           "application/json")
                return
            if endpoint == "/api/patch/open":
                with lock:
                    items = list(state.get("patch_list") or [])
                    draft = state.get("patch_draft")
                if draft:
                    items = [draft]
                wanted = str(payload.get("id") or "")
                item = next((entry for entry in items if entry["id"] == wanted), None)
                if item is None:
                    self._send(b'{"error":"unknown patch"}', "application/json", 400)
                    return
                editor = str(payload.get("editor") or "").strip()
                command = None
                for entry in _detect_editors():
                    if entry["id"] == editor:
                        command = entry["command"]
                        break
                if command is None:
                    self._send(json.dumps(
                        {"error": "No image editor is available. Install one, "
                                  "or edit the patch in the program."}).encode(),
                        "application/json", 400)
                    return
                try:
                    subprocess.Popen([command, item["file"]],
                                     stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)
                except OSError as exc:
                    self._send(json.dumps({"error": f"Could not open the editor: {exc}"}).encode(),
                               "application/json", 400)
                    return
                self._send(b'{"ok":true}', "application/json")
                return
            if endpoint == "/api/patch/paint":
                with lock:
                    items = list(state.get("patch_list") or [])
                    draft = state.get("patch_draft")
                if draft:
                    items = [draft]
                wanted = str(payload.get("id") or "")
                item = next((entry for entry in items if entry["id"] == wanted), None)
                if item is None:
                    self._send(b'{"error":"unknown patch"}', "application/json", 400)
                    return
                data = str(payload.get("mask") or "")
                if "," in data:
                    data = data.split(",", 1)[1]
                try:
                    raw = base64.b64decode(data)
                    mask = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
                except Exception:
                    mask = None
                if mask is None:
                    self._send(b'{"error":"the brush mask was not readable"}',
                               "application/json", 400)
                    return
                picture = cv2.imread(str(item["file"]))
                if picture is None:
                    self._send(b'{"error":"the patch is not readable"}',
                               "application/json", 400)
                    return
                if mask.shape[:2] != picture.shape[:2]:
                    mask = cv2.resize(mask, (picture.shape[1], picture.shape[0]),
                                      interpolation=cv2.INTER_NEAREST)
                # Grow the stroke slightly so the edge of what was painted is
                # covered too, then fill from the pixels around it.
                mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)
                filled = cv2.inpaint(picture, mask, 4, cv2.INPAINT_TELEA)
                cv2.imwrite(str(item["file"]), filled)
                self._send(b'{"ok":true}', "application/json")
                return
            if endpoint == "/api/patch/discard":
                wanted = str(payload.get("id") or "")
                with lock:
                    draft = state.get("patch_draft")
                    items = list(state.get("patch_list") or [])
                    kept = [entry for entry in items if entry["id"] != wanted]
                    removed_saved = len(kept) != len(items)
                    state["patch_list"] = kept
                    if draft and draft.get("id") == wanted:
                        state["patch_draft"] = None
                    root = state.get("artifact_dir")
                    panorama = state.get("panorama")
                for entry in items + ([draft] if draft else []):
                    if entry["id"] == wanted:
                        try:
                            Path(entry["file"]).unlink()
                        except OSError:
                            pass
                if removed_saved and root and panorama:
                    base_path = Path(root) / "panorama_base.jpg"
                    if base_path.exists():
                        # Rebuild from the clean copy so a removed patch stops
                        # showing instead of staying baked into the panorama.
                        rebuilt = cv2.imread(str(base_path))
                        for entry in kept:
                            picture = cv2.imread(str(entry["file"]))
                            if picture is not None:
                                rebuilt = patch_tools.apply(
                                    rebuilt, picture, float(entry["lat"]),
                                    float(entry["lon"]), float(entry["half"]))
                        cv2.imwrite(str(Path(root) / panorama), rebuilt,
                                    [cv2.IMWRITE_JPEG_QUALITY, 100])
                self._send(b'{"ok":true}', "application/json")
                return
            if endpoint == "/api/optimize":
                with lock:
                    ready = bool(state.get("can_preview"))
                if not ready:
                    self._send(json.dumps({"error": "Align images before optimizing control points."}).encode(),
                               "application/json", 400)
                    return
                with lock:
                    state.update(status="running", progress=0,
                                 operation="Optimizing control points",
                                 message="Starting control-point optimization…")
                cancel_event.clear()
                updated_manual_points = payload.get("manual_points")
                selected_pair = payload.get("selected_pair")
                try:
                    selected_pair = (int(selected_pair[0]), int(selected_pair[1]))
                except (TypeError, ValueError, IndexError):
                    selected_pair = None
                threading.Thread(target=_optimize_job,
                                 args=(state, lock, updated_manual_points, selected_pair, cancel_event),
                                 daemon=True).start()
                self._send(b'{"ok":true}', "application/json")
                return
            image_dir = str(payload.get("path", "")).strip()
            if not image_dir or not Path(image_dir).is_dir():
                self._send(json.dumps({"error": "Image folder does not exist."}).encode(), "application/json", 400)
                return
            if endpoint == "/api/load":
                cancel_event.clear()
                project = payload.get("project")
                if not isinstance(project, dict):
                    project = None
                with lock:
                    carried_masks = bool(state.get("masks_from_project"))
                    state.clear()
                    state.update(status="running", progress=0,
                                 operation="Loading images",
                                 message="Opening the image folder…")
                    # Opening a project restores its masks just before this, and
                    # clearing the state here used to forget that they came from
                    # the project, so the next Align deleted them.
                    state["masks_from_project"] = carried_masks
                threading.Thread(target=_load_job,
                                 args=(image_dir, state, lock, cancel_event, project),
                                 daemon=True).start()
                self._send(b'{"ok":true}', "application/json")
                return
            settings = payload.get("settings") or {}
            manual_points = payload.get("manual_points") or {}
            project = payload.get("project")
            if not isinstance(project, dict):
                project = None
            excluded_images = [str(name) for name in (payload.get("excluded_images") or [])]
            image_order = [str(name) for name in (payload.get("image_order") or [])]
            cancel_event.clear()
            with lock:
                # Masks are keyed by source folder, so another folder's paint
                # can never leak into this one.  Aligning used to delete them
                # outright when they had not come from a project file, which is
                # how a carefully painted set vanished between two runs.
                carried_masks = bool(state.get("masks_from_project"))
            with lock:
                state.clear()
                state.update(status="running", progress=0,
                             operation="Aligning images", message="Starting…")
                state["masks_from_project"] = True
            threading.Thread(target=_run_job,
                             args=(image_dir, settings, manual_points, excluded_images, image_order,
                                   state, lock, cancel_event, project),
                             daemon=True).start()
            self._send(b'{"ok":true}', "application/json")

    _reap_older_instances(host, port, port + 60)
    existing = _running_instance()
    if existing and not allow_multiple:
        where = f"http://{existing.get('host', host)}:{existing['port']}/"
        if (existing.get("version") == __version__
                and existing.get("build") == _BUILD):
            print(f"Panostitch {__version__} is already running at {where}", flush=True)
            if open_browser:
                webbrowser.open(where)
            if ready is not None:
                ready(where)
            return
        print(f"Panostitch {existing.get('version')} is already running at {where}. "
              "Close it, or start this one with --port to use a different port.",
              flush=True)

    # A previous copy still holding the port used to make this one exit
    # silently, which from the desktop looks like the program simply does not
    # start.  Move along to the next free port instead and say which one.
    server = None
    last_error: OSError | None = None
    for candidate in range(port, port + 61):
        try:
            server = ThreadingHTTPServer((host, candidate), Handler)
            if candidate != port:
                print(f"Port {port} was busy; using {candidate} instead.",
                      flush=True)
            break
        except OSError as exc:
            last_error = exc
            continue
    if server is None:
        # Never fail to start because of a busy port: ask the OS for one.
        try:
            server = ThreadingHTTPServer((host, 0), Handler)
            print("Every usual port was busy; using an OS-assigned port.",
                  flush=True)
        except OSError:
            raise SystemExit(
                f"Panostitch could not start on any port: {last_error}")
    url = f"http://{host}:{server.server_port}/"
    try:
        _instance_file().write_text(json.dumps({
            "host": host, "port": server.server_port,
            "pid": os.getpid(), "version": __version__,
        }), encoding="utf-8")
    except OSError:
        pass
    print(f"Panostitch GUI: {url}")
    if initial_path:
        print(f"Image folder: {initial_path}")
    if open_browser:
        webbrowser.open(url)
    if ready is not None:
        ready(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            data = json.loads(_instance_file().read_text(encoding="utf-8"))
            if data.get("pid") == os.getpid():
                _instance_file().unlink()
        except (OSError, ValueError):
            pass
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
