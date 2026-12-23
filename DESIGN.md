---
name: Panostitch
description: A shared browser and Qt workspace for inspecting and stitching photographs.
colors:
  canvas: "#111315"
  panel: "#1c1f22"
  bar: "#191c1f"
  field: "#15181a"
  surface: "#282c30"
  hover: "#32373c"
  line: "#32363a"
  edge: "#43494f"
  text: "#edf0f1"
  secondary: "#c6cace"
  muted: "#a0a8af"
  disabled: "#838b92"
  accent: "#c3f36a"
  ink: "#18210d"
  teal: "#86cebc"
  active: "#2b3727"
  warning: "#ffcc82"
  error: "#ffa197"
typography:
  body:
    fontFamily: '"Segoe UI", system-ui, sans-serif'
    fontSize: "14px"
    fontWeight: 400
    lineHeight: 1.45
  panel-title:
    fontSize: "14px"
    fontWeight: 600
  button:
    fontSize: "13px"
    fontWeight: 500
  label:
    fontSize: "12.5px"
    fontWeight: 400
  readout:
    fontSize: "12px"
    fontWeight: 400
rounded:
  badge: "4px"
  field: "5px"
  radius: "6px"
  step: "7px"
  overlay: "9px"
spacing:
  pad: "18px"
  fields: "15px"
  toolbar: "8px"
  filmstrip: "6px"
components:
  button:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.text}"
    typography: "{typography.button}"
    rounded: "{rounded.radius}"
    padding: "5px 12px"
  button-primary:
    backgroundColor: "{colors.accent}"
    textColor: "{colors.ink}"
    rounded: "{rounded.radius}"
    padding: "5px 12px"
  button-outline:
    backgroundColor: "transparent"
    textColor: "{colors.text}"
    rounded: "{rounded.radius}"
  button-icon:
    textColor: "{colors.muted}"
    width: "32px"
    padding: "5px"
  button-quiet:
    textColor: "{colors.muted}"
    padding: "7px 10px"
  button-link:
    textColor: "{colors.muted}"
    typography: "{typography.readout}"
  field:
    backgroundColor: "{colors.field}"
    textColor: "{colors.text}"
    padding: "6px 9px"
    rounded: "{rounded.field}"
  step-current:
    backgroundColor: "{colors.active}"
    textColor: "{colors.accent}"
    rounded: "{rounded.step}"
    height: "43px"
    padding: "0 11px"
  pair-selected:
    backgroundColor: "{colors.active}"
    textColor: "{colors.accent}"
    padding: "5px"
  source-card:
    backgroundColor: "#0c0e0f"
    rounded: "{rounded.radius}"
---

# Design System: Panostitch

## Overview
**Creative North Star: "The dim editing room"**

A neutral surround lets photographers judge the same scene as individual frames, overlapping pairs and a finished panorama. The photograph stays in the center while the inspector changes with the view.

The workflow shows what to do next. The canvas shows what the photographer is inspecting. After alignment, for example, Stitch image can be the current step while Alignment still shows the selected pair.

**Key Characteristics:**
- One canvas with three views.
- Numbered frames shared across the contact sheet, filmstrip and editors.
- Compact controls with visible selection, focus and processing status.

## Colors
### Primary
Lime marks the primary action, keyboard focus and selection. Use dark ink on solid lime and lime on deep green for the current step or pair.

### Secondary
Teal identifies inspector tools, completed steps and normal activity. Amber flags unsaved changes, unverified pairs and pending points. Coral accompanies error messages.

### Neutral
Charcoal bars and panels frame the darker canvas. Recess fields and raise buttons by tone. Use bright text for values, secondary text for labels and muted text for hints.

**The Pair Rule.** In Alignment, the pair title, pressed pair button and both highlighted filmstrip numbers must identify the same two frames.

## Typography
Segoe UI falls back to the system sans serif. Panel titles gain weight at body size. Use the smaller readout style for captions, timings and slider outputs. Keep tabular numerals and right-align values so changing digits stay in place.

## Layout
At 1366 × 768, a 54px file bar and 34px status bar enclose a 210px workflow rail, flexible canvas and 288px inspector. Align the panel headings with the 48px view bar. Scroll settings independently. Wrap the filmstrip below the preview and cap its height at `min(26%, 194px)`.

| At or below | Change |
| --- | --- |
| 1279px wide | Narrow rail and inspector to 194px and 264px; reduce panel padding to 15px. |
| 1050px wide | Default to a 60px icon rail and 244px inspector. |
| 850px wide | Start with the inspector closed; open it over the right edge. |
| 760px wide | Keep point editors side by side. Move mask thumbnails above the image and tools below. |
| 620px wide | Use a 48px rail, overlay expanded labels and stack the opening actions. |
| 680px high | Shorten workflow rows to 37px and tighten field gaps to 12px. |

## Elevation & Depth
Separate fixed panels with 1px lines. Use the shared shadow (`0 12px 36px #0006, 0 2px 7px #0003`) for menus, dialogs, floating panels, detached progress and the point magnifier. Keep the fullscreen inspector legible while hovered or focused. Disable transitions and animations for reduced motion.

## Shapes
Use small rounded corners on controls and thumbnails, tighter corners on frame numbers and wider corners on overlays. Keep view buttons square with a 2px lime underline on the active view. Fit photographs inside their bounds so the full fisheye circle remains visible.

## Components
- **Workflow and views.** Keep all eight steps present. Disable unavailable actions and replace completed numbers with teal checks. Use `aria-current="step"` on the rail and `aria-current="page"` above the canvas. Keep accessible names when labels collapse.
- **Actions.** Standard buttons start at 33px high. Choose folder and Open project use 41px targets. Neutral fills lighten on hover and again on press. Primary actions brighten on hover, deepen on press and lose their lime fill when disabled. Give icon buttons explicit names.
- **Inspector.** Group labeled native controls under disclosure summaries. Lighten field borders on hover and dim disabled fields. Keep slider values beside their labels. Use `aria-expanded` for panel toggles.
- **Sources and pairs.** Show the overlap illustration until loading replaces it with the contact sheet. Reveal removal on hover or focus, and persist it on narrow screens. Offer earlier/later buttons alongside drag reordering. Restore the selected pair when it remains available. Explain missing overlays in the viewer.
- **Point and mask editors.** Match numbered features across two panes in a separate window. Automatic points are cyan, manual points lime and unfinished points amber. In the mask editor, red paint marks excluded areas. Report when a stroke is saved and a stitch is still needed.
- **Status.** Keep progress in a polite live region with a detachable panel. Show project changes beside the project name and export state below the panorama. Keep error details accessible through activity or the warning bar.
- **Keyboard.** Use a 2px lime focus outline with 2px offset; inset it on view buttons and summaries. Use 1/2/3 for available views, I for the inspector and F to fit. Up/down cycles enabled menu items. Escape returns focus to the menu trigger.

## Do's and Don'ts
### Do:
- **Do** preserve the frame numbers when switching between Points, Match lines and Warped blend.
- **Do** keep Save project (Ctrl+S) and Export image (Ctrl+E) separate.

### Don't:
- **Don't** include seam lines, point labels or viewer transforms in the exported image.
- **Don't** use color alone to explain a rejected pair. Show its status and a next step.
