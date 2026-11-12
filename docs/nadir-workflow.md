# Nadir and zenith workflow

Notes on why the pole stage is shaped the way it is, so the reasoning is not
lost when the code is changed.

## What the capture actually is

A six-frame ring on a panohead, with the ring's optical axis level:

| frames | role |
|---|---|
| 1–6 | the ring, 60° apart |
| 7 | zenith |
| 8–9 | a nadir pair, tilted down and rotated to face each other |
| 10 | a floor patch, shot off the nodal point to reach the tripod shadow |

A 131° lens on a 60° ring leaves roughly a 24.5° cap uncovered at each pole.
The zenith frame covers the top. The nadir frames cover the bottom, and
image 10 exists to fill the much smaller hole left where the tripod was masked
out.

## Decisions

1. **Never synthesise pixels.** A hole stays black unless a real image covers
   it. Spreading neighbouring content into a gap produces a swirling smudge
   that reads as amateur work, and it breaks the standing rule: no cropping,
   no skewing, no inventing coverage.
2. **Masks create holes.** Red paint means "this pixel is not scene". Masked
   pixels are dropped from detection so they never become control points,
   excluded from warp validity, and therefore never seam-owned or blended.
3. **The patch is a viewpoint image, not a camera in the ring solve.** It
   contributes pixels to a hole; it does not constrain the ring. It was shot
   off the nodal point, so treating it as another camera would fight the ring's
   geometry.
4. **The ring stays authoritative.** Ring geometry comes from the six ring
   frames plus the poles; the patch is fitted afterwards and composited.
5. **Patches are not part of the solve.** Once the cameras move, a patch's
   alignment changes. It is stored with the project and re-applied after the
   solve, never optimised with it.

## Implementation status

- [x] Masks reach feature detection and warp validity.
- [x] The patch is composited after the solve and re-cropped at export size.
- [x] Patch editor round-trip: select, edit in an external editor, apply back.
- [ ] Brush mask editor in the application itself.
