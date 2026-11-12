# Panostitch

> **Fork note — `panostitch2`.** This working copy is a separate build from the
> original Panostitch 1.0.20 install at `/home/des/Panostitch`. The Python
> package, console script and desktop launcher are named `panostitch2`, it
> listens on port `8766`, and it keeps session/recovery state under
> `~/.local/state/panostitch2`. Project files keep the `.panostitch` extension
> and format so either build can open them. The original GitHub repository is
> wired as the `upstream` git remote, not `origin`.

A panorama stitcher written in Python, built over my semester break in
December 2025 as a learning project. Give it any number of unordered,
overlapping photos and it produces a single globally consistent panorama.
The pipeline follows the classic AutoStitch recipe (Brown and Lowe, IJCV
2007).

To be upfront about what this is: I built it to understand how stitching
actually works, not to claim original research. The structure and the math
come from published papers and from studying how OpenCV's stitching module
is designed, and some parts are adapted from those references for learning
purposes.

I also used an LLM assistant throughout, and I would rather say exactly
where. On the code side it helped me debug and work through the trickier
math, particularly the bundle adjustment Jacobians. This README is my own
material, but I had the LLM organize it into sections and fix my grammar,
so the wording you are reading has been cleaned up rather than written
cold.

## Install

Debian package and instructions: [docs/INSTALL.md](docs/INSTALL.md).

## Project goal

The current goal is a dependable 360-degree workflow for photographs made on
a level tripod with a nodal panorama head. The main capture is a six-image
horizontal ring from a calibrated circular-fisheye lens, with optional zenith
and nadir images for closing the polar gaps. Panostitch should solve that
known geometry accurately, keep roof beams, furniture, planters and floor
tiles aligned at the seams, balance exposure between directions, and give the
photographer a clear Panorama Stitch Map for inspecting and correcting the
result before export. The editor is intentionally designed around this
repeatable capture method rather than treating every set as an unconstrained
handheld panorama.

## To do before making the repository public

This project is private while the release is being prepared. Before changing
the repository visibility, I plan to:

- [ ] Replace machine-specific paths and personal defaults with portable
  configuration and launcher instructions.
- [ ] Scan the complete Git history for credentials, private files, and other
  material that should not become public.
- [ ] Verify the licenses for the code, sample images, dependencies, and any
  bundled assets.
- [ ] Add basic contribution and security guidance for public users.
- [ ] Review the README wording, including the project description and the
  disclosure about development assistance.

Project name and domain registration will be decided separately, after the
name has been settled and before the public launch.

What matters to me is that the interesting parts are written out here
rather than called into a library. The bundle adjuster, the max-flow solver
behind the graph cut seams, the gain compensation solve and the multi-band
blender are all readable Python in this repo. OpenCV supplies primitives
like SIFT, remap and pyramid operations, and cv2.Stitcher shows up only as
a baseline in the benchmark.

## Results on real images

Six handheld shots of the Neva river in St. Petersburg (the classic "boat"
test set that most stitching projects use):

![boat panorama](examples/results/boat_pano.jpg)

Four shots of a newspaper page. The text stays readable straight across the
seams, which is a nice alignment check:

![newspaper panorama](examples/results/newspaper_pano.jpg)

On the boat set the bundle adjuster takes the mean reprojection error from
134 px (after chaining homographies for initialization) down to 5.3 px over
8 LM iterations. The naive baseline that just chains homographies onto a
plane fails completely on this set: its canvas diverges to 45743 x 18118
pixels because composed homographies drift out of the sane range. That
comparison is the whole point of modelling rotations properly.

Input photos in `examples/boat` and `examples/newspaper` come from the
opencv_extra repository (Apache 2.0 license).

## How to run it

Python 3.9 or newer, and nothing outside numpy, OpenCV and matplotlib.

```bash
pip install -r requirements.txt

# stitch any folder of overlapping photos
python -m panostitch2 stitch examples/boat --out pano.jpg

# cylindrical projection instead of spherical
python -m panostitch2 stitch examples/boat --out pano.jpg --surface cylindrical

# compare against cv2.Stitcher and naive homography chaining
python -m panostitch2 benchmark examples/boat --out bench_out

# generate synthetic test scenes with known ground truth cameras
python -m panostitch2 generate --scenario handheld --out data/handheld
```

## Visual test bench

The local browser test bench mirrors a conventional panorama workflow: load a folder
and review thumbnails, remove unwanted images from the current project, enter
the lens projection, focal length and crop factor, align the selected images,
then create a panorama preview. Removing an image only excludes it from the
current run; it does not delete the source file.

```bash
python -m panostitch2 gui --path "/path/to/images"
```

It listens on `http://127.0.0.1:8765/` and does not upload images. The lens
profile is recorded in the run configuration.

### Manual control points

The control-points editor stores each pair in source-image pixel coordinates,
using the lower-numbered image first. The two endpoints are independent: a
click on the left marks a pending point, and a click on the right records the
matching endpoint. Existing markers no longer turn a normal click into a drag;
a point moves only after the pointer has moved at least five screen pixels.
The label may be offset for readability, but its crosshair remains exactly on
the stored coordinate. This makes it safe to place a control point directly on
top of a detected feature. The editor also accepts a click on an existing
marker to finish a pending pair without changing that marker's coordinates.
The magnifier chooses the clearest available quadrant when the target is near
an image edge.

Manual correspondences are not decorative annotations. During a merge they
are added to the saved pair observations with extra bundle-adjustment weight,
so a deliberate chair edge, tile corner, or planter rim can outvote a larger
set of weak texture matches. The six-image level layout also permits a small,
bounded automatic pitch/roll correction on images 2–6, matching the small
per-image corrections found on a level panohead. Manual points can
temporarily widen that bound to 2 degrees, while both paths remain softly
anchored to the known level geometry.

The current folder, confirmed image order, excluded images, lens settings,
manual points, and output path are checkpointed locally in
`~/.local/state/panostitch/recovery.json`. The checkpoint is refreshed after
loading, reordering, excluding, and editing points, and is restored when the
local program is restarted. Use File → Save project… when you also want a
portable native `.panostitch` project file. Older `.panostitch.json` files are
still accepted and are upgraded in memory when opened.

### Rendering controls and stitch map

The Advanced panel exposes the appearance decisions that are normally hidden
inside a one-click stitcher:

- **Exposure compensation** balances brightness and colour between adjacent
  source images. **Automatic white balance** can be disabled when the source
  files already share a deliberate colour grade.
- **Find optimum seams** lets the seam finder choose the least-visible path
  through each overlap. **Blend bands** controls how wide the multi-band blend
  is; six bands is the normal preview setting for this fisheye capture.
- Seam finding uses a higher-resolution 0.20 MP working map in the normal GUI
  path. This gives the graph-cut seam enough detail to route around visible
  objects and produces the jagged, content-aware ownership boundaries shown in
  the Panorama Stitch Map, rather than coarse straight cuts.
- **Tone mapping** provides a restrained display adjustment with
  brightness, shadow lift, highlight protection and compression controls.
  Final exposure and saturation are separate output adjustments.
- **Exposure fusion** is a single-panorama tonal adjustment in this workflow.
  It can be used with ordinary one-shot source images; it does not require
  bracketed HDR exposures. Brightness, shadow lift, highlight reduction and
  sigma are available as live controls.

After alignment and Preview, the Panorama panel includes **Show stitch map**.
The normal panorama remains clean; the map is a separate diagnostic image with
red source-ownership boundaries and numbered labels for images 1–6 (and 7/8
when polar images are present). This is useful for spotting a seam that needs
manual attention without changing the saved equirectangular output.

The stitch-map view also has a right-hand control panel. Its Blending section
lets the photographer turn exposure compensation and optimum seam finding on
or off and choose the blend width. Tone mapping, exposure fusion, white
balance, final exposure and saturation are available in the same panel.
Sliders redraw the Panorama Stitch Map automatically from the existing solved
camera layout, so the result appears while the control is being adjusted
instead of starting a second feature-matching solve. Each editing section has
an enable checkbox: when it is unticked, that section's sliders are ignored
and its effect returns to the neutral default. The slider positions are kept
so the section can be re-enabled without losing the photographer's chosen
values.

The live renderer keeps a raw warped-image cache after the initial solve. It
reuses that cache for exposure, seam, blend and colour changes, which makes
the visual controls responsive while preserving the more expensive alignment
result. A manual control-point merge still marks the geometry as stale and
requires an explicit Preview before saving, because it changes camera poses
rather than just appearance settings.

For a six-image level panohead, **Regular polar holes** keeps the
zenith/nadir boundary on the shared nominal circular-fisheye footprint while
retaining the optimized pose for the scene pixels. This avoids a slightly
curved or uneven black hole when the alignment solver makes tiny per-image
pitch/roll corrections.

The default GUI solve uses 3,000 SIFT features at a 0.50 MP working scale and
then applies the known level panohead geometry with small bounded automatic
pitch/roll corrections. This is intentionally a constrained correction, not a
free tilt of the panorama: it removes residual lens-centre and mounting error
while preserving the level tripod setup.

The `.panostitch` file is deliberately a readable JSON-based native format,
not a copy of another application's project format. In addition to the editable project
settings and manual points, version 2 records the latest solved camera layout,
optimizer summary, image ownership and coverage warnings when an alignment is
available. Source photographs are referenced by their folder and filename;
they are not duplicated inside the project file.

### Circular-fisheye calibration

The bundled profile for the supplied panohead test set follows the measured
13.10 values from the Lens Settings, Image Parameters, and Crop tabs:

- circular fisheye, fisheye factor `-0.5` (equisolid)
- horizontal field of view `131.36°`
- focal length `9.78 mm`, crop factor `1.53`
- lens correction `a=0.03`, `b=0.082`, `c=-0.018`
- long/short image shift `0.82%` / `0.49%`
- circular lens boundary `5164 px` diameter in a `3376×6000` source frame

The last value is lens geometry from the calibration crop settings, not a request to crop
the photographs. The source image remains intact; the stitcher simply ignores
pixels outside the calibrated circular lens boundary. The radial model is
used in both directions: the ideal fisheye radius is converted to the observed
source radius with the a/b/c polynomial, and matching uses its inverse. This
keeps the polar coverage and the zenith/nadir black caps consistent with the
calibrated lens instead of treating the entire portrait rectangle as a valid
fisheye image.

Long/short shift values stay in the calibration file's optical sign convention. The
fisheye mapping converts them to image-pixel coordinates because image Y grows
downward. That conversion is shared by feature matching, optimization, and
rendering.

If you would rather have it on your path, `pip install -e .` gives you a
`panostitch` command that takes exactly the same subcommands.

## Diagnostics

Every stitch writes a folder of figures next to the output, which is how I
debugged most of this. Disable it with `--no-diagnostics`. From the boat
run, the match graph with the spanning tree in red and inlier counts on the
edges, and the reprojection error before and after bundle adjustment:

![match graph](examples/results/boat_diag/match_graph.png)
![reprojection error histogram](examples/results/boat_diag/reproj_hist.png)

The seam label map, one colour per source image, showing where the graph
cut decided to switch:

![seam labels](examples/results/boat_diag/seam_labels.png)

The folder also holds the drawn inlier matches for the strongest pair, the
camera layout seen from above, a mean overlay of all images before and
after bundle adjustment (the pre-BA one is visibly blurred by
misalignment), and per stage timings as JSON.

## Pipeline overview

1. Detect features in every image (SIFT by default).
2. Match every pair, verify geometrically with RANSAC.
3. Build a match graph, drop images that do not belong, pick a reference
   and a spanning tree.
4. Model each image as a rotating camera (focal length f and rotation R)
   and initialize f and R from the pairwise homographies.
5. Bundle adjustment: jointly refine all rotations and focals with my own
   Levenberg-Marquardt so the whole panorama agrees at once.
6. Wave correction so the horizon comes out straight.
7. Warp all images onto a sphere or cylinder using the camera parameters.
8. Solve for per-image exposure gains.
9. Find seams in the overlaps with graph cuts (my own max-flow).
10. Blend with a Laplacian pyramid across the seams.

## What each file does

**panostitch/geometry.py**
Rotation math used everywhere else: skew matrix, Rodrigues formula for
angle-axis to matrix (`exp_so3`) and back (`log_so3`), projection of a
noisy matrix to the nearest rotation via SVD, and geodesic distance between
rotations. The exp and log have Taylor guards near zero angle and a special
branch near 180 degrees where the standard formula divides by zero.

**panostitch/config.py**
One dataclass with every knob of the pipeline (detector choice, RANSAC
threshold, Huber delta, seam resolution, blend bands and so on) so the CLI,
benchmark and tests configure the stitcher the same way.

**panostitch/detector.py**
Runs SIFT, ORB or AKAZE on a downscaled copy of each image (at most 1 MP by
default) and rescales keypoint coordinates back to full resolution, so the
rest of the pipeline always works in full resolution pixel coordinates.

**panostitch/matcher.py**
Three filters per image pair. First Lowe's ratio test on 2 nearest
neighbours in descriptor space, then a mutual nearest neighbour check, then
RANSAC homography verification. Two rotating cameras are exactly related by
a homography, so RANSAC inliers are the trustworthy correspondences. A pair
becomes an edge only if it has enough inliers and passes the Brown-Lowe
confidence test inliers / (8 + 0.3 * matches) > 1, which models how many
inliers random matches would produce by chance.

**panostitch/match_graph.py**
Union-find connected components over the pair edges. Only the largest
component is kept, everything else is rejected (this is what throws out an
unrelated image). The reference image is the node with the highest summed
edge confidence, and a maximum spanning tree by confidence gives the order
in which camera rotations are chained, so initialization flows through the
most reliable pairs.

**panostitch/camera.py**
The rotating camera model and its initialization. Focal lengths are
estimated from each pairwise homography using the Szeliski-Shum equations:
writing the centred homography as s H = K_i R K_j^-1, the matrix
K_i^-1 H K_j must be a scaled rotation, and forcing its columns (and rows)
to be orthogonal with equal norms gives closed form estimates of both
focals. Every edge votes for its two endpoint focals and each image takes
the median of its votes. Rotations are then chained down the spanning tree
with R_child = R_parent * projSO3(K_p^-1 H K_c).

**panostitch/bundle_adjust.py**
The core of the project, described in its own section below.

**panostitch/wave_correct.py**
If you pan a camera around a vertical axis, all the camera x axes lie in a
horizontal plane. The world vertical is therefore the unit vector u that
minimizes the sum of (u . x_i)^2, which is the smallest eigenvector of the
moment matrix of the x axes. The whole world is rotated so that u becomes
straight down. This is a pure gauge change, relative rotations and
reprojection errors do not move. Skipped when the eigenvalue gap is weak,
because then the horizon is not defined by the data.

**panostitch/project.py**
Warping driven by the camera parameters, never by chained homographies.
For each output pixel the code computes the world ray of that spot on the
sphere or cylinder, rotates it into the camera, projects with K and samples
the source image with cv2.remap. Per image regions come from forward
mapping a coarse grid of source pixels. Camera longitudes are unwrapped
along the spanning tree so that near 360 degree panoramas stay contiguous
instead of splitting at plus or minus 180 degrees.

**panostitch/gain_compensate.py**
Closed form exposure compensation, solved per colour channel. Details in
the math section.

**panostitch/maxflow.py**
Dinic's max-flow algorithm written from scratch: BFS builds a level graph,
then a blocking flow is pushed with current-arc pointers, repeated until
the sink is unreachable. The source side of the min cut is whatever remains
reachable in the residual graph. `tests/test_maxflow.py` checks it against
scipy.sparse.csgraph.maximum_flow on random and grid graphs. I picked Dinic over
Boykov-Kolmogorov because it is small enough to verify by hand and behaves
well on grid graphs.

**panostitch/seam_find.py**
Graph cut seam selection in each overlap, using the maxflow module. Also
implements a multilevel banded speedup, both described below.

**panostitch/multiband_blend.py**
Burt-Adelson multi-band blending. Also does pull-push filling of invalid
pixels so black borders do not bleed into the Laplacian bands.

**panostitch/stitcher.py**
The orchestrator. Runs the stages in order, does the compositing twice
(once at low seam resolution for gains and seams, once at full resolution
for the final blend), resizes seam masks up, repairs any pixels that lost
their owner due to rounding between the two scales, and collects timings
and diagnostics.

**panostitch/synthetic.py**
Generates test datasets with exact ground truth. A procedural
equirectangular environment (periodic in longitude, since column 0 and the
last column touch on the sphere) is sampled by a virtual rotating camera,
so the rotation-only model holds exactly and estimated cameras can be
scored against the truth. Photometric corruption (gain, bias, gamma, noise)
is added per view.

**panostitch/metrics.py**
SSIM implemented from the original paper (Gaussian windows, standard
constants), a seam visibility measure (mean intensity step across seam
pixels in the final panorama) and the matching scene gradient level so the
seam number has a fair reference.

**panostitch/benchmark.py**
Runs my pipeline, a naive homography chaining baseline (same features and
tree, feather blending) and cv2.Stitcher on the same folder, then writes a
markdown report with runtime, consistency error, seam visibility, overlap
SSIM and, for synthetic sets, rotation and focal errors against ground
truth.

**panostitch/diagnostics.py**
All the saved figures and the per stage timer.

**panostitch/cli.py**
The argparse command line with generate, stitch and benchmark subcommands.

## Conventions

Pixels are x right, y down, origin at the top left. K has a single focal f
and the principal point pinned to the image centre. R_i rotates camera
coordinates into world coordinates, so projecting a world ray d into camera
i is p ~ K_i R_i^T d, and the homography that maps pixels of image j into
image i is H_ij = K_i R_i^T R_j K_j^-1. All matching and bundle adjustment
happens in full resolution pixel coordinates.

## The math

### Bundle adjustment

For a correspondence seen at pixel x_s in a source image and x_t in a
target image, the model predicts where x_s should land in the target:

```
v = K_s^-1 x_s        back-project to a ray
d = R_s v             into the world
u = R_t^T d           into the target camera
p = K_t u             project
r = (p0/p2, p1/p2) - x_t
```

Each correspondence is used in both directions. The unknowns are one focal
per camera plus each camera rotation, with the reference rotation frozen to
remove the gauge freedom (rotating the whole world moves nothing
measurable).

Rotations are updated in angle-axis form, but locally: the state keeps full
matrices and each LM step solves for a small increment delta applied as
R <- R * exp([delta]x). Linearizing at delta = 0 keeps the Jacobian exact
and avoids the classic failure modes (gimbal lock for Euler angles, the
singularity at 180 degrees for a global angle-axis, the norm constraint for
quaternions). After each accepted step the increment is folded back into R,
so the increments stay tiny.

With A = dpi/dp (the 2x3 derivative of the perspective division), the
analytic Jacobian blocks are:

```
dr/ddelta_s = -A K_t R_t^T R_s [v]x
dr/ddelta_t = +A K_t [R_t^T d]x
dr/df_s     = -A K_t R_t^T R_s (v0, v1, 0)^T / f_s
dr/df_t     = +A (u0, u1, 0)^T
```

These follow from d/ddelta exp([delta]x) w at 0 being -[w]x. Getting them
right was the fiddliest part of the project, so
`tests/test_bundle_adjust.py` compares every column of the assembled
Jacobian against central finite differences.

Outliers are handled with a Huber loss on the residual norm e:
rho(e) = e^2 for e <= delta, and delta * (2e - delta) beyond, with delta =
2 px. It is implemented as iteratively reweighted least squares: each point
gets weight min(1, delta/e) and its residual and Jacobian rows are scaled
by the square root of that weight, so far away points influence the normal
equations linearly instead of quadratically.

The LM loop itself: solve (J^T J + lambda * diag(J^T J)) step = -J^T r,
apply the step, accept only if the true robust cost went down (then lambda
gets divided by 3), otherwise revert and multiply lambda by 4. Stops on
relative cost decrease below 1e-9, tiny steps, or 60 iterations. With tens
of cameras the system is around 50x50 so a dense solve is the right choice.

### Gain compensation

Cameras meter every shot differently. Before blending, image k is scaled by
a gain g_k chosen by minimizing

```
E = 1/2 sum_ij N_ij [ (g_i Ibar_ij - g_j Ibar_ji)^2 / sigma_N^2
                      + (1 - g_i)^2 / sigma_g^2 ]
```

where N_ij is the overlap size and Ibar_ij is the mean of image i over the
overlap with j. The second term matters: without it the global minimum is
g = 0, an all black panorama that "agrees" perfectly. E is quadratic, so
setting the gradient to zero gives one small linear system per colour
channel and solving the three channels separately also fixes mild white
balance differences. A gamma difference is not a pure gain so a small
residual can remain, which the blender then hides.

### Graph cut seams

Where two warped images overlap, one of them must win each pixel. Nodes of
the graph are pixels valid in both images. A pixel touching territory only
image a covers is wired to the source with infinite capacity, likewise for
b and the sink. Neighbouring pixels p and q get an edge with capacity

```
w(p,q) = |Ia(p) - Ib(p)| + |Ia(q) - Ib(q)| + eps
```

which is exactly the visible difference a seam between p and q would
expose, so the min cut is the least visible seam. Pairs are processed one
after another against the current masks so the final masks partition the
panorama exactly.

Pure Python max-flow on a 30000 node grid is too slow, so the seam finder
solves a small version of the problem first and refines: masks are
downsampled (OR pooling) and costs averaged until about 3000 nodes remain,
that graph is cut exactly, then the labelling is upsampled and re-cut only
inside a narrow band around the coarse seam, with everything outside the
band frozen as anchors. A seam is a thin curve, so the band graphs stay
tiny. This took the seam stage from over 3 minutes to about a second per
pair with no visible difference.

### Multi-band blending

A hard seam shows a step wherever the images still differ slightly, and a
wide feather ghosts any misaligned detail. The Burt-Adelson idea is to
blend each frequency band over a distance proportional to its wavelength:
build a Laplacian pyramid of every image and a Gaussian pyramid of its seam
mask, form the weighted sum per level, normalize by the summed weights and
collapse. Low frequencies then fade over hundreds of pixels while fine
detail switches within a couple of pixels.

Implementation points that turned out to matter: the canvas is padded to a
multiple of 2^bands so every downsample halves exactly and tile offsets
stay integral at every level; each image gets one extra step of tile margin
so mask weights can decay past a seam that touches the region border; and
invalid pixels are pre-filled with pull-push multiscale averaging because a
Laplacian computed next to black borders bleeds darkness into the result.

## Synthetic test scenarios

`python -m panostitch2 generate --scenario NAME --out DIR` with one of:

| scenario | what it contains | what it should show |
|---|---|---|
| horizontal5 | 5 views, 20 degree steps | basic pano, all images kept, BA under 0.5 px |
| exposure | same but alternating strong gains | gain compensation plus blending, no banding |
| handheld | 8 views with pitch and roll jitter | chaining baseline blows up, camera model stays consistent |
| outlier | 4 views plus one from a different scene | the odd image lands in rejected |
| near360 | 13 views covering 390 degrees | loop closure, try spherical vs cylindrical |

Since the generator knows the true rotations and focal, the benchmark
reports real angular errors on these sets. Typical numbers I get: mean
rotation error 0.01 to 0.03 degrees, focal error below 0.1 percent, BA
reprojection around 0.4 px rms.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The suite runs in under ten seconds and leans on the synthetic generator,
so the assertions are against known answers rather than against whatever
the code happened to produce last time.

* `test_geometry.py` checks that log inverts exp all the way from a zero
  angle to just short of 180 degrees, which is where the special branches
  in the Rodrigues code live.
* `test_maxflow.py` compares my Dinic solver to scipy on random and grid
  graphs, and verifies that the reported min cut really does saturate.
* `test_bundle_adjust.py` checks the analytic Jacobian column by column
  against central finite differences, and then that the optimizer recovers
  known cameras from a perturbed start.
* `test_pipeline.py` stitches a generated scene end to end and scores the
  cameras against ground truth, confirms the alien image in the `outlier`
  scenario is rejected, and checks that every covered pixel ends up with
  exactly one seam owner.

## Benchmark

`python -m panostitch2 benchmark DIR --out OUTDIR` writes REPORT.md plus the
three panoramas. Example on the real boat set:

| metric | ours | chain | cv2.Stitcher |
|---|---|---|---|
| runtime (s) | 29.6 | fails | 4.2 |
| succeeded | yes | no, canvas 45743 x 18118 | yes |
| consistency mean (px) | 1.69 | n/a | n/a |
| seam visibility / scene level | 2.33 / 1.66 | n/a | n/a |
| overlap SSIM | 0.81 | n/a | n/a |

Notes on the metrics. Consistency projects both endpoints of every verified
match into the output space and measures their distance, which is the
honest cross-method alignment number; cv2.Stitcher hides its cameras so it
only gets runtime there. Seam visibility is the mean intensity step across
seam pixels and should be read against the scene gradient level next to
it. The chaining baseline fails in two ways: on rotated sets the composed
homographies leave the well behaved range and the canvas explodes, and even
when it survives, error compounds with distance from the reference because
nothing global ever corrects it.

cv2.Stitcher is faster since it is C++ throughout; the point of this
project is that every stage of my pipeline is transparent and defensible,
not raw speed.

## Numerical care

Rodrigues formulas have series expansions near zero and a dedicated branch
near 180 degrees. Focal equations are skipped when their denominators
vanish (pure pan or pure roll pairs) and votes are combined by median with
a field of view prior as last resort. Homographies with near zero
determinant are rejected. The BA freezes the reference rotation, floors
the normal equation diagonal, clamps focals to a sane range and only ever
accepts steps that reduce the true robust cost, so it cannot diverge. Wave
correction turns itself off when the data does not define a horizon. Every
valid canvas pixel is guaranteed exactly one seam owner before blending.

## Limitations and future work

* The model is rotation only. Real hands move a few centimetres, and for
  close scenes that parallax ghosts at seams. The graph cut hides it, it
  does not fix it. Natural extensions are local mesh warps (APAP style) or
  full structure from motion with translation and 3D points, which would
  need sparse normal equations (Schur complement) on top of the LM loop
  already here.
* SIFT plus ratio matching struggles on low texture or repetitive scenes.
  Learned matchers like SuperPoint with SuperGlue or LoFTR could replace
  matcher.py without touching anything downstream, since the interface is
  just point pairs.
* Photometry is a single gain per channel. Real cameras differ by tone
  curves and vignetting; per image vignette terms, joint radiometric
  calibration and HDR fusion with tone mapping would be the next step for
  large exposure spreads.
* The pure Python max-flow is still the slowest stage. Porting maxflow.py
  to numba or Cython, or implementing Boykov-Kolmogorov with tree reuse,
  is the obvious speedup.
* Wave correction assumes a roughly horizontal pan. Free camera paths need
  a smarter up vector estimate, for example from vanishing points or IMU
  data.

## References

* M. Brown and D. Lowe, *Automatic Panoramic Image Stitching using
  Invariant Features*, IJCV 2007.
* R. Szeliski and H.-Y. Shum, *Creating Full View Panoramic Image Mosaics
  and Environment Maps*, SIGGRAPH 1997, for the closed form focal
  estimates.
* P. Burt and E. Adelson, *A Multiresolution Spline with Application to
  Image Mosaics*, ACM TOG 1983, for the blender.
* V. Kwatra et al., *Graphcut Textures*, SIGGRAPH 2003, for the seam cost.
* Y. Boykov and V. Kolmogorov, *An Experimental Comparison of Min-Cut/Max-
  Flow Algorithms for Energy Minimization in Vision*, PAMI 2004.

## License

MIT, see [LICENSE](LICENSE). The sample photographs under `examples/` come
from the opencv_extra repository and stay under their original Apache 2.0
license.
