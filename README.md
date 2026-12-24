# Panostitch

Panostitch builds 360° panoramas from overlapping photographs. It is designed
for a calibrated fisheye on a level panohead. You can check the camera solution
and inspect individual matches before committing to a full-resolution stitch.
Processing runs locally, with the same workspace in a browser or Qt window.

Current version: **1.0.100.25**. The 1.0.100.21 studio interface, based on the 1.0.100.20 release, with the desktop, panorama and pair-view fixes below.

![Eight fisheye frames in capture order, with camera and output settings](assets/workflow.jpg)

## Try it on Linux

Close the previous version and keep a backup of your project and photos.
Run these commands from the extracted source directory on Debian 12:

```sh
sudo apt install ./dist/panostitch_1.0.100.25_all.deb
/usr/bin/python3 tools/install_check.py
export PANOSTITCH_STATE_DIR="$HOME/.local/state/panostitch-trial"
panostitch
```

The self-test uses temporary images. The last command opens the desktop window.
Use `panostitch gui` to open the browser. Start either as a normal user.
For Ubuntu, Windows, the Python wheel, source builds and a tested downgrade
procedure, see [Installation and rollback](docs/INSTALL.md).

## Stitch a capture

1. **Load images** and check capture order. Drag frames or select a frame and
   move it with the arrows. Excluding an image leaves the original on disk.
2. In **Camera setup**, confirm the lens and layout. Automatic recognizes a
   six-frame ring, with optional extra views for eight, nine or ten frames.
   Use **Unconstrained** for other sequences. Start with **Preview**.
3. Choose **Align images**. In **Alignment**, select overlapping pairs,
   including **1–6** for a ring. Matching numbers identify one feature on both
   sides. Switch to **Match lines** or **Warped blend** to investigate a mismatch.
4. Choose **Stitch image**. Inspect the flat panorama, follow the seams in
   **Stitch map** and check the floor and ceiling in **360° view**.
5. Use **Control points**, **Mask images** or **Nadir patch** for corrections.
   Follow the prompts to refine or stitch again. Check exposure and colour.
6. **Save project** keeps settings and edits in a `.panostitch` document.
   **Export image** writes the last completed photograph at the resolution
   shown below it. For native output, choose **Full resolution** and stitch
   before exporting. A JPEG export copies the rendered JPEG byte for byte.

[Editing guide, shortcuts and a real-capture checklist](docs/EDITING.md)

![Matched features in the first two frames](assets/pair-overlay.jpg)

![The stitched panorama and its adjustment controls](assets/panorama.jpg)

![The diagnostic seam map, with numbers showing which frame supplies each region](assets/stitch-map.jpg)

![The built-in spherical viewer](assets/viewer.jpg)

The screenshots show the actual workspace using eight views reprojected from
Poly Haven's **Boma** panorama. [Image credits and reproduction](assets/README.md).


## Updating

**Check for updates…** reads the latest published GitHub release and installs its `.deb` from inside the app. The release must be uploaded to GitHub before the updater can see it. This repository is private, so the machine needs the GitHub CLI (`gh`) installed and signed in:

```sh
gh auth login
```

The local build folder is no longer the update source.

## What was verified

The eight-frame Boma comparison against 1.0.100.20 produced identical camera
layouts, pair counts, seam maps, coverage, decoded pixels and exported JPEGs
at **3324 × 1662** and **5983 × 2991**. Seven synthetic tests also matched the
original renders. Two rectilinear cases that crashed during rendering now
finish with their original camera solutions.

These comparisons measure changes to the software. A reprojected scene cannot
establish the quality of a real shoot with lens variation, moving subjects or
parallax. The original terrace source frames were unavailable for this build.
See [Verification results and limitations](docs/VERIFICATION.md).

## Processing and limits

The engine detects features, matches candidate pairs, estimates camera
rotations and focal lengths, and refines them with bundle adjustment. It then
warps the sources, compensates exposure, chooses seam ownership with graph
cuts and blends in multiple frequency bands. Tone mapping and final colour
adjustments run on the panorama. Masks exclude source pixels. The diagnostic
map stays separate from the exported photo.

- A level six-frame ring leaves gaps at the poles. Supply actual coverage
  where possible. The [nadir and zenith notes](docs/nadir-workflow.md)
  describe the optional views.
- The engine uses the CPU. Time and memory depend on source size, overlap and
  output resolution. **Last run** shows alignment and stitch times. Open the
  status line for recent run times and detailed messages.
- The browser may receive a display copy up to 4096 pixels wide. Export
  uses the rendered file on disk. Check it in a full-resolution viewer.
- Project files reference the source folder. Keep the original frames,
  filenames and folder available. Make a new project copy for trial edits.

## Development

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check
python tools/install_check.py --checkout
```

The browser tests need Chrome or Playwright Chromium. If neither is available,
run `python -m playwright install chromium`. The optional Qt check uses
`python tools/desktop_check.py` after installing `PyQt6-WebEngine`.

The local HTTP entry point is `panostitch/gui.py`. Session coordination,
storage and processing jobs are in `panostitch/services/`. The same packaged
HTML, CSS, JavaScript and SVGs in `panostitch/web/` serve the checkout, wheel
and Debian application. The CLI remains available via `python -m panostitch`.

[Changes](CHANGELOG.md) · [Design](DESIGN.md) · [Release notes for maintainers](docs/RELEASING.md)
· [Earlier roadmap](docs/ROADMAP.md) · [Original improvement plan](docs/Panostitch-improvement-plan.pdf)

## Licence

MIT. The original Panostitch was written by Adarsh Ranjan. The capture
workflow, constrained solver, seam and blend stages and Debian packaging were
developed on that foundation. See [LICENSE](LICENSE).
