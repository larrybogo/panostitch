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

1. **Capture the poles.** Large areas with no coverage stay black. The existing
   renderer can close narrow gaps near a pole by extending covered pixels
   within their own column. Check those rows for stretched details, especially
   around the tripod. Supply a floor view whenever possible.
2. **Masks create holes.** Red paint means "this pixel is not scene". Masked
   pixels are dropped from detection so they never become control points,
   excluded from warp validity, and therefore never seam-owned or blended.
3. **The captured floor frame has a different viewpoint.** It can provide
   pixels in a masked region under the tripod. Its displacement can introduce
   parallax, so inspect the join around the floor patch. The known layout
   distinguishes this frame from the six level views.
4. **Retouch patches are separate edits.** The editor extracts a square
   from the rendered panorama. Applied edits and angular coordinates are
   stored with a saved project and composited after a fresh stitch. Changing
   the camera solution can change what falls inside the patch.

## Implementation status

- [x] Masks reach feature detection and warp validity.
- [x] Saved retouch patches are composited again when a new panorama is rendered.
- [x] Patch editor round-trip: select, edit in an external editor, apply back.
- [x] Brush mask editor with erase, fill, invert, undo and per-frame saving.

The optional **Nadir patch** brush fills the painted area using surrounding
pixels. Inspect the result before applying it. See
[Working with a capture](EDITING.md).
