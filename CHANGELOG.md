# Panostitch changelog

## 1.0.100.26

- **New Panostitch icon.** The landscape/panorama illustration with the Panostitch wordmark on a black rounded square is now the application icon, window icon, desktop icon and browser-tab icon.
- **The public GitHub updater needs no GitHub login.** With the repository now public, Check for updates reads the public GitHub API, downloads the release `.deb` and installs it. The `gh` dependency is gone.
- Includes 1.0.100.25 (GitHub-first in-app updates) and the earlier studio, desktop, panorama and zoom fixes.

## 1.0.100.25

- **Updates now come from GitHub.** Check for updates reads the latest published GitHub release and installs its `.deb` from inside the program. The release must be uploaded to GitHub first; the local build folder is no longer the update source.
- Because the repository is private, the updater uses the GitHub CLI (`gh`) already signed in on the machine. It downloads the release asset, then uses the normal system password prompt to install it.
- This builds on 1.0.100.24 (the welcome illustration as the top-left logo), 1.0.100.23 (removed Match lines/Warped blend and zoomed pair view) and 1.0.100.22 (desktop default, persistent last panorama, 18% editor and keyboard zoom).

## 1.0.100.24

- The top-left Panostitch logo now uses the same landscape and panorama-frame illustration as the welcome screen.

## 1.0.100.23

- **Removed the Match lines and Warped blend pair views.** The Alignment view now shows the control-point pair only, and the alignment no longer writes those unused pair images.
- **The pair view is zoomed to the control points.** The two-frame pair image is cropped around the labelled matches with padding, so the pair fills the viewer at a useful size. The separate Control points editor keeps its 18% default; **Fit** remains.
- Fixes from 1.0.100.22: desktop first, the last completed panorama stays available in the 360 view while edits are pending, and the control-point editor opens at 18%.

## 1.0.100.22

- **Desktop first.** The main Panostitch menu entry and the `panostitch` launcher now open the Qt desktop window. The browser remains available as **Panostitch (browser)** and with `panostitch gui`.
- **The last completed panorama is always available.** The 360° view and **Open in 360 viewer** use the last completed stitch while edits are pending, instead of disabling until the next stitch. The panorama file is kept separately from the live preview; a restitch is still required before saving or exporting those edits.
- **Control-point editor zoom.** The editor opens at 18% instead of fitting every frame down to a few percent. **Fit** and the zoom buttons remain; Ctrl + + / Ctrl + - zoom and Ctrl + 0 fits from the keyboard.
- The studio interface from 1.0.100.21; the 1.0.100.20 release remains the rollback.

## 1.0.100.21 · Local test build

- The browser and Qt window share one workspace for inspecting sources,
  alignment and the stitched panorama. The workflow, keyboard shortcuts and
  contextual controls leave the photograph in view.
- Save projects and export images separately. Incomplete renders, unapplied
  manual points, provisional colour edits and stale masks block export.
  Reordering keeps frame-specific paint, exposure and correspondences attached
  to their photographs. Projects still use version 2 and can open version 1.
- Correct the position of markers and warped overlays in reduced pair
  previews. Add undo to the mask and point editors. Retain applied patches
  across re-stitching, recover interrupted drafts and preserve the previous
  render on cancellation. Open the 360° viewer on photographed content when
  a partial panorama starts outside the default view.
- **Processing fix:** the calibrated pole-offset correction now runs only
  with a circular fisheye camera. Rectilinear handheld and near-360° tests
  previously crashed during rendering. The circular fisheye calibration,
  matching, bundle adjustment, seam selection and blending defaults are unchanged.
- Support Windows paths containing non-ASCII characters. Keep browser assets
  in the installed Python package. The Linux source launcher lets the local
  server choose a free port without stopping other applications. Allow more
  simultaneous connections while a workspace loads.
- Correct a one-pixel resampling error in the standalone panorama comparison
  tools. Identical full panoramas now report zero displacement.
- For an isolated Linux trial, installation and rollback, see
  [docs/INSTALL.md](docs/INSTALL.md).

## 1.0.100.20

- **Desktop window.** `panostitch desktop` opens the same interface in its own
  window, with its own Control Points editor. The browser page remains the
  default and keeps working alongside it.
- **Control Points.** The manual editor keeps the points when you move between
  pairs, closes cleanly from **Back to main menu**, and shows the current pair
  and the saved manual points clearly.
- **Restitch reminder.** Adding points after a stitch holds the 360 view until
  the panorama is restitched, and leaving the editor reminds you to do it.
- **Themed dialogs.** The Refine Image confirmation and the restitch reminder
  use the Panostitch dialog instead of the browser's black pop-up.
- **360 viewer.** The button is named **Open in 360 viewer**; the in-app view is
  **360° preview** and the flat image is **Flat view**.
- **Updates.** Check for updates understands four-part versions such as
  1.0.100.20. The earlier 1.0.101–1.0.104 experiments were withdrawn and are
  not offered.

## 1.0.100

- The 1.0.100 line: manual control points, masking, the Nadir Patch Editor,
  the 360 view, per-image exposure, tone mapping and the live preview.

## 1.0.99

- Stitch timer per stitch, per-image exposure re-blending, Cancel at the next
  image/seam/blend slice, and the accumulated fast-exposure work.

## Earlier packages

The supplied archive retains the build history in `dist/`, including the
photographer's chosen 1.0.81 build 2 baseline. Builds 1.0.87–1.0.95 refined
floor coverage, masking, patch persistence and stitch map labels. The 1.0.97
and 1.0.98 releases added reset and cancellation improvements. The previous
release for this trial is **1.0.100.20**.
