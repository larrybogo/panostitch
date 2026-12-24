# Panostitch 1.0.100.21 verification

23 December 2026 · Local Linux test build

## What the comparisons establish

Seven generated scenes reproduced the previous version's camera solutions,
seam ownership and rendered pixels exactly. The eight-frame Boma test also
reproduced both exported JPEGs byte for byte. Two longer rectilinear sequences
that failed during rendering in the supplied build now render with the same
camera solutions. Their first successful renders serve as separate baselines.

The original ten terrace photographs were absent from the supplied archive.
No conclusion about the terrace floor, zenith or parallax can be drawn from
these comparisons. Use the [real-capture checklist](EDITING.md#compare-the-same-shoot-on-linux)
before moving an existing shoot to this build.

### Reference and environment

- Original ZIP: `panostitch-master.zip`, archive comment
  `4ebe87da1d761fc88cbc7bbd8115b49d334c0cda`. All 29 application Python
  files matched the ones in its 1.0.100.20 Debian package.
- Windows: Python 3.12.14, NumPy 2.5.5, OpenCV 5.1.0, SciPy 1.18.1,
  Chrome 159 with Playwright, Qt 6.12.0 and pytest 9.2.0.
- Linux: disposable Debian 12.15 amd64 VM under QEMU, Python 3.11.2,
  NumPy 1.24.2, OpenCV 4.6.0, SciPy 1.10.1, Qt 6.4.2. The desktop checks
  used Xvfb and software rendering. Physical displays, GPU drivers, other
  distributions and third-party photo editors still need local checks.
- Compare versions on the **same** platform, using the same input bytes,
  dependencies and settings. Different library builds can produce different
  pixels. Comparison runs use one OpenCV thread and RNG seed 11.

SHA-256:

```text
b389fb235bc2a93151d707f9f55a7b0d45021862be5c4fbfb5e4770ab570bcce  panostitch-master.zip
2d6de942249541e76d72508f5672d9a1eadb4834ef1509fcefaca9537e879735  panostitch_1.0.100.20_all.deb
365f3318f7e1294947a6029ed704ad8822d06fa22d49fa1c13aa8fdba77fff66  panostitch_1.0.100.21_all.deb
d76256d78d98ef3a39ae87245d860b7fc79bc9c0f840443f6181e12bd62dd99c  panostitch-1.0.100.21-py3-none-any.whl
```

## Stitching results

`tools/stitch_check.py` compares source pixel hashes, kept and rejected
frames, camera rotation matrices, focal lengths, final RMS, output shape,
label map and uncompressed output pixels. Each row below uses exactly the
same frames in both versions. Dimensions are width × height.

| Scene | Kept | Dimensions | RMS (px) | Against 1.0.100.20 |
|---|---:|---:|---:|---|
| ring6 | 6 | 2154 × 1077 | 0.45356 | Exact |
| ring8 | 8 | 2154 × 1077 | 0.38633 | Exact |
| ring9 | 9 | 2154 × 1077 | 31.34786 | Exact, high residual |
| ring10 | 10 | 2154 × 1077 | 28.43810 | Exact, high residual |
| horizontal5 | 5 | 5019 × 2509 | 0.52229 | Exact |
| exposure | 5 | 5023 × 2511 | 0.62001 | Exact |
| outlier | 4 | 5039 × 2519 | 0.42126 | Exact |
| handheld | 8 | 5024 × 2512 | 0.42885 | Exact alignment, repaired render |
| near360 | 13 | 5026 × 2513 | 0.44579 | Exact alignment, repaired render |

The high errors for the nine- and ten-frame synthetic layouts were already
present in 1.0.100.20. Matching them confirms preservation of existing
behaviour. Inspect seams and coverage on real photographs. The processing
fix limits pole-offset estimation to circular fisheye cameras: a seventh
rectilinear image has no calibrated fisheye centre or crop. The matcher,
camera estimator, bundle adjustment, seam and blending defaults are unchanged.

### Photographic fixtures

The verification used reprojected reference panoramas, separate from the
ten-frame sample shown in the README screenshots. The Boma reference contains eight
1350 × 2400 PNG frames, two exported reference JPEGs, the original JSON
manifest and instructions. Select its `frames` subfolder only.

The Windows Boma comparison verified 15 pairs and retained all eight frames
at RMS 0.56642 px. The frame hashes, inlier counts, camera layout, coverage,
map JPEGs, decoded photos and exported JPEGs all agreed. The exported files
had these SHA-256 values:

```text
2dc0b1c25f62a553a853ce2c555b74643716895f454b651e98cddcffcff3c010  preview.jpg  (3324 × 1662)
4bd2760cd265f1de31f9f2c168c9007b809ec66da3835bd51542362894699083  full.jpg     (5983 × 2991)
```

The small Boma sequence (720 px high) also matched on Windows, with 12
verified pairs, RMS 1.34802 px and 1795 × 897 output. The independent
six-view Kloppenheim run produced 3323 × 1661 at 0.58376 px. Eight-view
Kloppenheim left frame 7 disconnected, and Lebombo yielded no verified
matches. The application retained its checks against incomplete solutions.

## Workflow coverage

- Browser: load and reorder, exclusions, lens and layout, alignment and
  refinement, manual points, mask painting and undo, stitch map, partial
  and full 360° views, pole and wrap handling, retouching, full-resolution
  stitch, live adjustments, export and reopen. The automated checks include
  an interrupted brush edit, cancelled renders, failed writes, stale
  editors, corrupt project data and invalidated previews.
- Startup: after increasing the local HTTP connection queue, 25 consecutive
  Chrome loads completed without failed requests, script or console errors.
  A separate regression requests all workspace assets concurrently and
  checks the returned bytes.
- Visual checks: sources, alignment, panorama, point editor and mask editor
  at 1440 × 900, 1366 × 768, 1328 × 667, 1024 × 768, 850 × 680 and
  390 × 844. These were browser viewport sizes.
- Projects: read versions 1 and 2, write version 2. Verify frame-specific
  edits after reordering and protect the current workspace from invalid
  imports. Source photographs must stay available at their original paths.
- Installed wheel: compare all 63 application and interface files against
  the checkout, verify dependencies, open the page and 16 assets, align and
  stitch three generated frames, compare the exported JPEG bytes and reopen
  the project. The installed Qt window loaded eight Boma frames, aligned,
  opened and closed the point editor twice, stitched a 3324-pixel-wide
  preview and opened the sphere. The Windows offscreen Qt driver reported
  graphics context warnings while running with software rendering.
- Debian package: built from a snapshot without Git history, using
  `SOURCE_DATE_EPOCH=1798052400`. All 74 installed file checksums matched.
  The 63 application files matched the source and wheel. Both desktop
  entries and the shell launcher passed validation.

The transfer bundle contains a plain-text test summary and selected logs in
`verification/`. To verify the transfer, run `sha256sum -c SHA256SUMS` from
the bundle directory before extracting the source ZIP.

## Reproduce

From the new source root with development dependencies installed, point
`OLD` at a separate, unmodified extraction of the original ZIP. Use empty
output directories and fresh interpreter processes. `--record` refuses to
overwrite a manifest.

```sh
OLD=/path/to/panostitch-master
BASE=.cache/original
SCENES="ring6 ring8 ring9 ring10 horizontal5 exposure outlier"
python tools/stitch_check.py --source "$OLD" --record "$BASE" --scenes $SCENES
python tools/stitch_check.py --check "$BASE" --scenes $SCENES
python tools/stitch_check.py --source "$OLD" --record "$BASE" --scenes handheld near360 --alignment-only
python tools/stitch_check.py --check "$BASE" --scenes handheld near360 --alignment-only
python tools/stitch_check.py --record .cache/repaired --scenes handheld near360
python tools/stitch_check.py --check .cache/repaired --scenes handheld near360
```

For the photographic comparison, use a directory with an ASCII path for the
original Windows build. Set `FRAMES` to the extracted sample's frame folder.

```sh
FRAMES="/path/to/Boma sample/frames"
python tools/capture_check.py "$FRAMES" --source "$OLD" --record .cache/boma-original.json
python tools/capture_check.py "$FRAMES" --check .cache/boma-original.json
python -m pytest -q
python tools/install_check.py --checkout
```

See [installation and rollback](INSTALL.md) for an isolated local trial,
and [release checks](RELEASING.md) for building and testing both packages.
