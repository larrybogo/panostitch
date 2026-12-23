# Panostitch

<!-- impeccable:product-schema 1 -->

## Platform

web

The same local application runs in a browser and in a Qt WebEngine window.
Debian is the packaged target. The command-line tools also work independently.

## Users

Photographers assembling high-resolution 360° images for property and virtual
tours. The main capture is a level ring of six fisheye frames, optionally
including a zenith, nadir frame(s), and a separate floor patch.

## Product purpose

Check the capture order and lens, solve the cameras, inspect overlaps, then
commit to a slow stitch. Keep the photo visible while making local corrections.
Expose evidence of trouble, including missing coverage, rejected pairs and
unapplied edits. Distinguish a saved project from an exported image.

## Constraints

- Keep image processing local, including previews and diagnostics.
- Preserve original frames, project compatibility, the existing CLI, and the
  separation between alignment, stitching and export.
- Diagnostic overlays must never be part of an exported photo.
- Keep camera choices, manual points, masks and patches available after reopening.
- Support the laptop workflow at 1366 × 768 and the separate control-point
  editor. Make keyboard access and visible focus part of normal operation.
