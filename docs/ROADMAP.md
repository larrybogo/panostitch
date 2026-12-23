# Roadmap

> Historical planning notes from before the 1.0.100.21 workspace update.
> See [verification results](VERIFICATION.md) for the current test captures.

What is worth doing next, why, and roughly what it costs. Ordered by value,
not by how interesting the work is. Everything is Linux-only by intent.

## Where it stands

The current release stitches a six-frame ring with a zenith, a nadir pair and a
floor patch, from one specific lens (7.5 mm circular fisheye on a Sony body).
On the ten-frame terrace set it aligns in about 1 min 40 s and stitches in
about 3 min on a two-core laptop, and the ring closes in every run.

Every item below is additive: none of it requires undoing what works.

## 1. Accuracy — the nadir

**Polar residual is 10.5 px, against 8.7 px at its best**, and the visible
symptom is a slight wobble in tile grout on the floor. This is the only item
that affects the photograph itself, so it comes first.

- Trace where the polar error is introduced: the nadir pair's relative pose,
  the patch's placement, or the seam choice across the cap.
- Compare against the earlier 8.7 px configuration to find what changed.
- Add the terrace set as a residual regression test.

*Effort: 1–2 days. Value: high.*

## 2. Speed

| change | gain | effort |
|---|---|---|
| **Thread count from the machine** — `cv2.setNumThreads(2)` is hardcoded, so any four- or eight-core machine runs at a quarter of its capability | large on other machines, none on the two-core laptop | an hour |
| **Parallel pair matching** — pairs are matched one at a time; worker processes scale with cores | ~2× on four cores | 1–2 days |
| **Stop the solve re-matching** — ~19 s of duplicated work after alignment; needs the full pair set passed safely | ~19 s per run | half a day |
| **Fewer features rather than less resolution** — 1.0 MP cost solve quality (rms 12.9 → 19.0); cutting feature count may be cheaper | 10–20 % | half a day |
| **Proxy render for live editing** — colour changes take 3.2 s at full size; a preview proxy would be ~0.3 s | 10× on editing | 1 day |
| **GPU (OpenCV CUDA)** — Debian's OpenCV has no CUDA, so this would mean a bespoke build | potentially large | not now |

## 3. Camera and capture generalisation

The tool is built around one lens and one ring. Making it useful to other
photographers is arithmetic, not research:

| step | what it gives | effort |
|---|---|---|
| **Lens table** (`lenses.toml`: projection, focal length, sensor, circle diameter) and field-of-view arithmetic | any lens can be described; the lens line becomes a computed readout | 1 day |
| **Capture plan** — from lens and desired overlap, propose *"6 around, 1 zenith, 2 nadir, 1 patch"*, every number overridable | users stop guessing | 1 day |
| **Generalise the roles and pair candidates** to any ring count | 8-around, 10-around, one nadir or none | 2–3 days |
| **Synthetic validation** — render a grid of captures (6/8/10 around, several focal lengths, fisheye and rectilinear) and check recovered rotations against ground truth | proves the generalisation without any hardware | 1–2 days |
| **Estimate the lens from the matches, and warn when the table disagrees** | catches a wrong configuration before it produces a bad panorama; would have caught the missing 1–6 closure | 1 day |

## 4. Refusing well

A public tool needs to say no clearly. A capture check that measures the actual
overlap between frames and reports *"this does not look like a level six-frame
ring"* is worth more than a wrong panorama and a bug report.

*Effort: 1 day, after the generalisation.*

## 5. Packaging and distribution

| target | work | notes |
|---|---|---|
| **A GitHub Release for the current version** | tag and attach the `.deb` | half an hour, do it first |
| **matplotlib optional** | it is only used for diagnostics, yet pulls ~40 MB and prints warnings at every launch | an hour |
| **Fedora RPM** (COPR) | spec file | a day |
| **Arch PKGBUILD** (AUR) | depends `python-numpy python-opencv` | a day |
| **AppImage** | bundles Python; works anywhere | 1–2 days |
| **Flatpak** | needs GTK portal file dialogs, because zenity cannot run inside the sandbox | only if the AppImage is not enough |
| **`platformdirs` for state** | correct paths on every distro, and required for sandboxing | half a day |

## 6. Interface

- **A real window instead of a browser tab.** `pywebview` with GTK/WebKit wraps
  the existing page, gives native file dialogs and removes the zenity
  dependency entirely. *1–2 days; the largest quality-of-life gain after the
  nadir.*
- Single instance and stale-instance reaping are done.
- Show the version in the interface so a screenshot identifies the build.

## 7. Engineering

- **CI** on GitHub Actions: Debian and Fedora containers running the test suite
  and the page checker on every push. *Half a day.*
- **A quality regression suite**: residuals, seam measurements and align
  timings recorded per run on the terrace set, so drift is visible.
- **Log to a file** under the state directory, so a bug report can include it.

## Recommended order

1. Nadir accuracy.
2. Thread count, matplotlib optional, tag and publish the current release.
3. Proxy render for live editing; stop the solve re-matching.
4. Lens table, capture plan, generalisation, synthetic validation.
5. pywebview window.
6. Fedora and Arch packages, CI.
