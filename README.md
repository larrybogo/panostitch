# Panostitch

A 360° panorama stitcher for photographers who shoot panoramas properly: a
DSLR or mirrorless body with a fisheye or wide-angle lens on a panohead,
rather than a one-shot 360 camera. It is aimed at real-estate work and 360°
virtual tours, where the quality of the result is the point.

Current version: **1.0.100.20**.

![The workflow, with ten fisheye frames loaded](assets/workflow.jpg)

## What it is

Panostitch takes the frames from a six-around-plus-zenith-and-nadir panohead
capture and stitches them into one panorama. It is a working tool for that
specific kind of capture, not a general-purpose photo stitcher, and it does not
pretend to handle handheld or phone panoramas.

It runs as a small local web application: you start it, it opens in your
browser, and it listens on `127.0.0.1` only. Everything happens on your own
machine, and no image ever leaves it. The same interface can also open in its
own desktop window with `panostitch desktop`; the browser remains available.

The screenshots in this README are of a terrace in southern Spain, shot as a
six-frame ring with a zenith frame, two nadir frames and a floor patch.

## Why stitch rather than use a one-shot 360 camera

A consumer 360 camera carries several small sensors behind small lenses and
stitches inside the device. A stitched capture carries the opposite set of
compromises, and they are the ones that matter for professional work:

- **Resolution.** Ten frames from a 24 MP body produce a panorama well past
  100 MP. A pocket 360 camera produces a fraction of that, and it cannot be
  recovered afterwards.
- **Dynamic range.** Each frame can be bracketed on its own, so a window that
  blows out on a consumer camera is simply another exposure here.
- **Glass and sensor.** A prime fisheye on a full-frame body gathers far more
  light than four tiny lenses, which shows in shadow noise, colour depth and
  how clean the interior looks at dusk.
- **Control before the stitch.** Manual exposure, focus and white balance, and
  raw development, all happen before a single pixel is combined. Nothing is
  fixed by the camera's own judgement.
- **Seams at full resolution.** The join is computed from the photographs
  themselves, not from a low-resolution internal preview, and the tripod can be
  masked out and patched properly.

The trade is effort: a tripod, a panohead, and a stitcher. That is what this
is.

## How it works

The pipeline is deliberately plain and each stage can be inspected:

1. **Detect** — SIFT keypoints, with ORB and AKAZE available, on a reduced
   working image.
2. **Match** — ratio test and a mutual check between candidate pairs. Pair
   candidates are derived from the capture layout, so physically impossible
   pairs are never attempted.
3. **Solve** — a rotation-only model per camera, with the known ring, zenith,
   nadir and patch roles held as constraints, refined by bundle adjustment
   with Huber loss and analytic Jacobians.
4. **Compensate** — vignetting and per-image gain are fitted from the
   overlaps, so the joins do not show as brightness steps.
5. **Seam** — a maximum-flow cut through the overlap chooses which frame owns
   each pixel, weighted towards structure edges so cuts follow real edges.
6. **Blend** — Burt–Adelson multiband blending across the seams.
7. **Finish** — tone mapping, white balance and post-processing, applied live
   to the stitched panorama before you save.

Masks are supported throughout: anything you paint out never reaches matching,
seams or the blend.

The **Nadir Patch Editor** handles what stitching cannot: the tripod footprint,
a hand in frame, a shadow across the floor. Drag a box in the 360 view and the
program cuts that direction out as a flat picture — undistorted, because it is
looked at straight on — from the full-resolution panorama. Paint over what
should not be there and the brush fills it from the surrounding floor; or send
it to your own editor. Nothing changes until you press **Save patch**: opening
the editor to look, and then deciding to add control points instead, leaves the
panorama exactly as it was.

![Match lines and numbered control points for a verified pair](assets/pair-overlay.jpg)

Every pair can be inspected. Green points are the correspondences the solver
kept, and the counts beside each pair are RANSAC inliers. The pair list here
includes the closure pair 1–6, the one that ties the ring together.

For a pair the automatic solver cannot verify, **Control Points** opens a
separate editor: choose the pair, zoom to the same feature in the left and
right frames, and click the match. Manual points are kept with the project and
re-solve the alignment when you apply them. If you add points after a stitch,
the 360 view is held until you restitch, and leaving the editor reminds you.

![The stitched panorama with the seam map shown](assets/stitch-map.jpg)

The seam map is diagnostic only: it shows which frame owns each pixel and
where the cuts run. It never alters the saved panorama.

## Speed

Last measured on 1.0.99; re-measure before quoting these as current. The
ten-frame terrace set, 1.5 MP detection, preview output:

| stage | two-core laptop | notes |
|---|---|---|
| align (detect, match, solve) | about 50 s | 20 pairs verified including the ring closure |
| stitch, 6 MP preview | about 2 min | warp, vignetting, seam finding, blend |
| stitch, 30 MP | 5 min 36 s, 4.2 GB peak | measured on this build |
| stitch, full resolution | not yet measured | about 112 MP; memory no longer grows with the output |

The blend now works through the panorama a horizontal band at a time instead of
holding the whole canvas in floating point. On a 30 MP stitch that took the peak
from 6.5 GB to 4.2 GB and brought the total from 6 min 15 s to 5 min 36 s, with
0.011 % of pixels differing by at most 2 levels out of 255.

Alignment is separate from stitching on purpose: you see whether the cameras
solved before committing to the slow step, so you can stop early if the cameras
did not solve.

Output size is a choice in **Setup Camera**. Preview composes at about 6 MP and
is meant for judging the result; Full resolution composes the capture at its
native size, which is what Save writes.

These figures were last measured on 1.0.99. Re-measure them for a release
before treating them as current.

## Installing

The repository carries the built package:

```sh
git clone https://github.com/larrybogo/panostitch.git
cd Panostitch
sudo apt install ./dist/panostitch_1.0.100.20_all.deb
```

Full instructions, dependencies and uninstall steps are in
[docs/INSTALL.md](docs/INSTALL.md).

## Releases

`dist/` carries the release packages. The current release is **1.0.100.20**. The
known-good baseline is **1.0.81 build 2**: it is the build the photographer
chose to work from, and it is kept for that reason rather than because it is
the newest.

| build | package | what changed |
|---|---|---|
| 1.0.100.20 | `panostitch_1.0.100.20_all.deb` | native desktop window; manual control points; restitch reminder; themed dialogs; 360 viewer wording; update checker for four-part versions |
| 1.0.99 | `panostitch_1.0.99_all.deb` | the stitch timer freezes at each stitch and lists repeated stitches; per-image exposure re-blends instead of re-cutting the seams |
| 1.0.98 | `panostitch_1.0.98_all.deb` | Cancel stops at the next image, seam pair or blend slice and never says it is finishing the step |
| 1.0.97 | `panostitch_1.0.97_all.deb` | Reset and Start fresh clear the server session; a removed image stays removed; Cancel is exposed on Align and Stitch |
| 1.0.95 | `panostitch_1.0.99_all.deb` | the stitch map keeps its lines after a patch; per-image exposure sliders |
| 1.0.94 | `panostitch_1.0.99_all.deb` | an applied nadir patch survives a later preview and is not deleted |
| 1.0.93 | `panostitch_1.0.99_all.deb` | the stitch map numbers every separate owned section |
| 1.0.92 | `panostitch_1.0.92_all.deb` | the nadir pair stops at the ring's edge, so the sofa arm stays with the ring |
| 1.0.91 | `panostitch_1.0.91_all.deb` | the nadir cap returns the plant pot and the floor to the ring |
| 1.0.89 | `panostitch_1.0.89_all.deb` | the nadir pair and the floor patch are limited to the panohead footprint |
| 1.0.88 | `panostitch_1.0.88_all.deb` | masking after Align, step timers, Check for updates |
| 1.0.87 | `panostitch_1.0.87_all.deb` | the floor patch no longer claims the sofa |
| 1.0.81 build 2 | `panostitch_1.0.81_build2_all.deb` | the known-good baseline |

Earlier packages (1.0.49 to 1.0.86) remain in `dist/` as build history, not as
recommendations. 1.0.90 was withdrawn before release and is not kept. The
1.0.101–1.0.104 experiments were withdrawn and are not part of this release.

## Known limits

- Built and tested for circular fisheye on a level six-around ring. Other rigs
  can be described as unconstrained, but the result will be worse.
- No GPU acceleration. Stitching takes minutes, not seconds.
- The interface runs in a browser or in its own desktop window
  (`panostitch desktop`). The desktop window needs the PyQt6 Qt WebEngine
  packages; the browser page needs only a web browser.
- Large panoramas are limited by memory, not by disk.

## Roadmap

What is planned and why: [docs/ROADMAP.md](docs/ROADMAP.md), or as a
finished document: [Panostitch-improvement-plan.pdf](docs/Panostitch-improvement-plan.pdf).

## Licence

MIT. This is derived work: the original Panostitch was written by Adarsh
Ranjan, and the copyright notice in [LICENSE](LICENSE) is his. The capture
workflow, the constrained solver, the seam and blend stages and the Debian
packaging here were developed on top of that foundation.
