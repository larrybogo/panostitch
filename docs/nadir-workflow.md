# Nadir and zenith workflow

Notes from using PTGUI Pro's panorama editor with a six-frame ring capture
and from the house-terrace set. This records *why* the nadir stage is shaped
the way it is, so the reasoning is not lost. Everything here comes from
observing the application's behaviour, not from inspecting its files.

## What the capture actually is

- Images 1-6: level ring, 60 degrees apart, circular fisheye (131.3 deg).
- Image 7: zenith.
- Images 8-9: two nadir frames, 180 degrees apart on the Nodal Ninja detents.
  The tripod and pano arm are visible in both.
- Image 10: handheld floor shot, landscape orientation, taken above the
  tripod position (three coins mark the spot). No tripod in frame.

A 131 deg lens covers 65.5 deg from each axis, so the ring reaches down to
-65.5 deg and the ring by itself leaves a cap of about 24.5 deg radius
uncovered. The nadir frames exist to fill that cap; image 10 exists to fill
the much smaller hole left by masking the tripod.

## What PTGUI does (observed)

From `Translations/en_us.nhloc` and symbol names in the Linux build:

- A **Mask** tab: red = "hide from panorama", green = "include", draw / fill /
  eraser, pencil size, per image, loadable and copyable. "Masking pushes back
  seams."
- **Holes** are a first-class state: internal `BitmapWithHolesAndPatches`, and
  a blend option called "Fill holes".
- A **Patch** tool: "Create Patch" with size / resolution / format, saved into
  the project folder, edited in a Patch Editor with Patch and Cut modes.
- Patch images are **not** part of the solve: "The project contains patch
  images. Optimizing the project will move images, causing the patches to
  become misaligned."
- **Viewpoint optimisation** is offered per image ("Enable Viewpoint
  Optimization for this image") -- a translation parameter for frames shot off
  the nodal point, which is what image 10 is.

## Decisions for Panostitch

1. **Never synthesise pixels.** PTGUI's "Fill holes" smears neighbouring
   content into a gap. On a nadir cap that produces the characteristic swirling
   artefact and is visibly amateur. A hole stays black unless a real image
   covers it. This matches the standing rule: no cropping, no skewing, no
   inventing coverage.
2. **Masks create holes.** A mask is red paint meaning "this pixel is not
   scene". Masked pixels are dropped from feature detection (so they never
   become control points), excluded from warp validity, and therefore never
   seam-owned or blended.
3. **The nadir patch is a viewpoint image, not a camera in the ring solve.**
   It contributes pixels to holes; it does not constrain the ring. This is
   what "viewpoint optimisation" means in PTGUI.
4. **The ring stays authoritative.** Ring geometry is solved from the six ring
   frames plus the poles; the patch is fitted afterwards and composited.

## Implementation status

- [x] Masks reach feature detection and warp validity (polygon input).
- [ ] Brush mask editor in the app; masks persisted with the project.
- [ ] Hole accounting: report per-image holes instead of silently blending.
- [ ] Viewpoint (translation) parameters for the patch image.
- [ ] Pole coverage: a ten-frame project currently leaves ~3.5% of the top and
      bottom uncovered because the cap fill is gated on exactly eight images.

## The pole band: measured cause

Every polar frame stops short of the panorama's top and bottom rows. Measuring
one of them directly: the usable angular radius of a ring/pole image is
**64.08 deg**, not the 65.68 deg implied by the calibrated field of view.

The gap is created twice over:

- the ring reaches 65.5 deg elevation, i.e. 24.5 deg from the pole;
- the pole frame reaches 64.08 deg from its axis, i.e. 25.9 deg from the pole;
- between 24.5 and 25.9 deg nothing has valid pixels.

The 1.6 deg difference comes from the a/b/c distortion polynomial, which pulls
the effective edge inside the ideal circle, while the focal length is derived
from the *ideal* radius (focal_pixels uses the undistorted projection). So the
stated field of view is 1.6 deg wider than the lens actually delivers.

Raising the assumed field of view to 134 deg was tested: total black fell from
3.28% to 2.73% and the nadir band from 67.5% to 47.5%, but the zenith band did
not move at all, so it is not a fix — just a different distortion of the model.

The correct fix is to make the calibration self-consistent: choose the focal so
that the *distorted* edge lands on the intended field of view. That changes the
focal for every image, so it needs the lens sweep re-run afterwards.
