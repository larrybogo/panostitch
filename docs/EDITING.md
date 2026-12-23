# Working with a capture

## Before you align

Use **Load images** to choose a folder. If the chooser is unavailable, use
**File → Enter folder path**. Folder drops also work where the browser
supplies a local path. Review warnings for files that could not be read.
Keep exports in a separate directory so they cannot become frames on a
subsequent folder load.

The contact sheet numbers frames in working order. Drag to reorder or use
the arrow buttons next to **Inspect**. Double-click a frame or press **Enter**
on its thumbnail to inspect it. **Delete** on a selected thumbnail excludes it.
**Restore frame** reverses exclusions before the next alignment.

| Frames in Automatic | Expected order |
|---|---|
| 6 | Level ring, six views in sequence, 60° apart |
| 8 | Ring, zenith, nadir |
| 9 | Ring, zenith, two nadirs |
| 10 | Ring, zenith, two nadirs, offset floor patch |
| Other | Unconstrained |

For eight frames ending with a floor patch, choose **Ring + zenith + floor
patch** explicitly. For a conventional perspective lens choose **Rectilinear**
and use **Unconstrained** for ordinary overlapping sequences, even if their
count matches the table. The default **Circular fisheye** calibration is for
a 131.36° lens. Check the lens and capture order before diagnosing poor matches.

## Check the alignment

**Align images** detects features and estimates the camera layout. Start
with the 1.5 MP detection setting. The inspector shows how many pairs were
verified and how many frames were kept. Check the 1–6 closure of a ring.
Select a pair in the inspector or move with the arrow keys.

- **Points** shows a spaced subset. Numbers stay paired between frames.
  The overview leaves out crowded labels; this does not reduce the matches
  used for alignment.
- **Match lines** shows accepted matches in green and rejected ones in red.
- **Warped blend** shows how the right image overlaps the left one.
- **Include unverified pairs** reveals attempted pairs with insufficient
  evidence. Check that the photographs actually overlap.

Choose **Control points** to open the separate editor. Allow local pop-ups in
the browser if needed. Select the two frames, click a stable, distinctive
feature on the left and the same feature on the right. Distribute points
across the overlap. Avoid moving people, reflections and repetitive tiles.
Use **+**, **−**, **Fit** or Ctrl+wheel to change scale. Hover over a marker
to find its partner. Drag to correct it. Undo reverses the latest edit.

**Refine alignment** solves the layout using the new points. Return with
**Back**, then **Stitch image**. The saved pair thumbnails describe the
original alignment; the editor shows the updated matches. A disconnected
frame may need better points or a replacement capture.

## Inspect and correct the panorama

**Stitch image** builds the panorama. If the solver reports high RMS or
limited coverage, open **Details** and inspect the affected areas. RMS
summarizes the remaining alignment error in pixels. A small average can
still hide a visible local defect. **Stitch map** shows seam lines and
source numbers. The map, zoom and viewing angle never appear in an export.

- **360° view:** drag or use arrow keys to look around, wheel to change
  field of view, double-click to reset. If the middle of a partial panorama
  is black, the viewer looks for a covered section to start on. This changes
  only the viewing direction. Fullscreen expands the viewer inside
  the window. Use the sliders button to bring back the inspector.
- **Mask images:** paint red over something to exclude it from a frame.
  Use Eraser, Bucket fill, Invert mask and Undo to refine the shape. Zoom
  and Shift-drag to inspect edges. A dot marks each masked frame. Strokes
  save to the local workspace. **Done** returns to the image; **Save and
  stitch** renders the change. Masking every source at the same location
  leaves a gap.
- **Nadir patch:** in the panorama toolbar, click the floor or drag a box.
  Move or resize the outline before editing. Paint on the square inset to
  fill from its surroundings, or open an installed editor. Save back to the
  patch file, or choose **Use edited file** to import a copy. **Apply patch**
  composites the edit. **Discard** abandons the current draft. Save the
  project after applying. Reloading the page or resuming a checkpoint can
  reopen an interrupted draft. Apply or discard it before stitching again.
  Check the result again after changing the camera solution. This retouching
  tool is separate from the captured floor frame.
- **Adjustments:** change exposure, white balance, per-frame EV, tone,
  saturation, seams and blending. Wait for processing to finish. While
  dragging, a temporary render may be shown. For full-resolution output,
  stitch again after colour edits. If you cancel, check the status line
  before continuing. Cancellation takes effect at a processing checkpoint.

## Save, reopen and recover

**Save project** writes a version 2 `.panostitch` document. Version 1 files
are upgraded in memory on open. Preserve a copy before saving. Settings,
order, manual points, masks and applied patches travel with the project.
Source images and the rendered panorama remain separate. Reopen with
**File → Open project**, check the order, align and stitch again.

**Export image** writes the current panorama. JPEG keeps the rendered
bytes; other supported formats are encoded from the rendered JPEG. A PNG
does not recover detail already lost in JPEG encoding. The resolution under
the preview is the export resolution. Do not overwrite original photographs.

If a session was interrupted, choose **Resume** on startup to inspect the
recovery copy. A new session can replace it. Save your own project and
export copies before switching folders. Browser tabs connected to one
server share a workspace. Use a separate state directory for independent
trials as described in [INSTALL.md](INSTALL.md).

## Keyboard

| Shortcut | Action |
|---|---|
| Ctrl+O / Ctrl+S / Ctrl+E | Open project / save project / export image |
| 1 / 2 / 3 | Sources / Alignment / Panorama |
| I / F | Toggle inspector / fit the active image |
| ← / → | Previous or next inspected source or alignment pair |
| Ctrl+Z | Undo in the point or mask editor |
| Esc | Dismiss a dialog, leave fullscreen, clear a pending point or close the mask editor |
| ? | Display shortcuts |

## Compare the same shoot on Linux

1. Keep the old full-resolution export and project. Use duplicates of the
   original photographs and start with an isolated state directory.
2. Match the original order, projection, detection resolution, masks, manual
   points and colour settings. Record the frame and verified pair counts.
3. Check the closure, vertical edges at joins, repeating textures, windows,
   zenith and nadir at 100%. Review any coverage warnings.
4. Compare the exported dimensions, visible seams and exposure with your
   reference. Different OpenCV builds can round pixels differently.
5. Reopen the new project, check the saved edits and export a second copy.
   If the result regresses, keep both copies and follow the
   [rollback instructions](INSTALL.md#roll-back-to-the-supplied-version).
