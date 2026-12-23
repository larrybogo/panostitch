# Panostitch — Performance and Quality Plan

**Closing the gap with the reference stitcher, on Linux, without giving up stitching quality.**

Prepared 13 November 2026 · applies to the 1.0.60 → 1.0.61 build · all figures measured on the HP laptop (2 cores, 15.5 GB, no swap) unless stated otherwise.

---

## 1. Summary

The stitching is already at the reference stitcher's level. The 1–6 ring closes at **1.3–1.9 px** against the reference stitcher's **1.29 px**, the sofa and planter ghosting is gone, and the rafter error was fixed.

What is left is engineering, and it is concentrated: **the program warps every frame twice, corrects vignetting in a separate full-resolution pass, and blends the panorama in buffers that grow with the output size.**

The plan is therefore:

- **Phase 1** — bound the blend's memory, so output size stops costing RAM.
- **Phase 2–4** — stop doing the same work twice: one warp pass, vignetting folded into it, and a warp that is not doing something pathological.
- **Phase 5** — threads that actually scale on the 8-thread machine.
- **Phase 6** — the remaining small defects: wall seam, seam-map shape, polar and patch residuals.

---

## 2. Where the project stands

| | |
|---|---|
| working copy | `/home/des/Downloads/deeepseek Projects/Panostitch` |
| branch | `panostitch` |
| version | 1.0.60 installed; 1.0.61 is the first release of this plan |
| tests | 74 passing |
| calibration set | ten frames: 1–6 ring at 60°, 7 zenith, 8–9 nadir at 180°, 10 hand-held floor patch |
| capture | Sony mirrorless, 7.5 mm fisheye, 131.36° field, Nodal Ninja MK3 |

### Measured on the current build (6.6 MP output, 3641 × 1820)

| stage | seconds | share |
|---|---|---|
| detect | 11.9 | 7 % |
| match | 16.8 | 10 % |
| bundle adjust | 0.8 | — |
| warp (seam resolution) | 29.3 | 18 % |
| vignetting | 39.0 | 24 % |
| gain + seam finding | 8.6 | 5 % |
| warp (compose) | 40.9 | 25 % |
| blend | 13.1 | 8 % |
| tone mapping | 1.4 | 1 % |
| **total** | **161.7** | |
| **peak memory** | **2724 MB** | |
| **retained afterwards** | **1496 MB** | |

**The two warp passes plus vignetting are 109 of 161 seconds — 67 % of the run.**

---

## 3. The gap, stated honestly

| | Panostitch | the reference stitcher |
|---|---|---|
| 112 MP stitch | not yet possible on this machine | **2 min 32 s**, about 12 GB observed |
| 29.8 MP stitch, banded blend | **336 s, 4.2 GB** | roughly 40 s (scaled) |
| 29.8 MP stitch, before banding | 374 s, 6.5 GB | |
| bytes per panorama pixel | ~230 | ~110 |
| threads used | 1 effectively | 38 in a worker pool |

the reference stitcher's own symbols and the 4.3 GB core dump it left behind show the method: `MultibandBlenderOutputStreamer`, `TImagePyramid`, `SourceImageLoader`, `segmentrect` bounds, and a fixed tile pool of 52.4 MB blocks (a 4096² RGB tile).

**That is not a better algorithm. It is a bounded working set.** The panorama is processed in blocks, pyramids are loaded on demand, and the blended output is streamed out rather than held whole. Our blend does the opposite: it allocates float accumulators across the entire canvas before it begins.

---

## 4. What "as good or better than the reference stitcher" can honestly mean

**Quality — already there.** The geometry is at parity and the remaining defects are small and specific. The goal for quality is parity on every scene, not parity on one.

**Memory — we can beat them, not merely match.** the reference stitcher used about 12 GB for 112 MP on this machine. A bounded blend should finish the same panorama in **2–3 GB**. That is a defensible, measurable win.

**Speed — parity at 112 MP is not promised.** the reference stitcher is compiled C++ and the machine is old. The realistic targets are: **within 2× at 30 MP**, and **112 MP in under six minutes**. If those are missed after Phases 1–5, the decision to move the two hot loops into a compiled kernel becomes a measured choice rather than a guess.

**Beyond either program.** Native Linux packages, a scriptable command line, project files that carry the masks with them, no synthetic hole-filling, and no proprietary dependency.

---

## 5. The plan

### Phase 1 — Bound the blend's memory

**Why.** The blend allocates float accumulators for every pyramid level across the whole canvas. At 112 MP that is roughly 4 GB of buffers before the output exists, and about 12 GB with the rest of the pipeline. This is what makes full resolution impossible on this hardware.

**How.** Accumulate one horizontal slice at a time: blend the slice into buffers sized to the slice, collapse it, write the result as 8-bit, discard. Ownership and the untouched warps stay available so slider edits remain instant. The slice overlap is generous enough that the pyramid sees the same neighbourhood it would in a whole-canvas blend.

**Acceptance.**
- 30 MP under 2 GB; 112 MP under 3 GB.
- Whole-canvas path bit-identical; banded path within 2/255 on under 0.2 % of pixels, with an identical ownership map.
- A 30 MP render for the user's own eyes before release.

**Status: implemented for 1.0.61.** Measured on the real ten-frame set at 29.8 MP (7723 × 3861), same settings for both runs:

| | before | banded |
|---|---|---|
| peak memory | 6499 MB | **4196 MB** (−35 %) |
| total time | 374.5 s | **336.4 s** |
| blend stage | 77.4 s | 68.1 s |
| difference | — | max 2/255 on **0.011 %** of pixels |

The ownership map is identical. The difference is confined to slice boundaries and comes from the pyramid seeing slightly different context there; a wider overlap shrinks it further at some cost in time.

### Phase 2 — Stop warping twice

**Why.** A seam-resolution warp of all ten frames is built only to route the cuts, then a compose-resolution warp of the same ten frames is built again. That is 29 s of the 162 s run, plus a second read of every source frame.

**How.** Derive the seam masks from a downsampled compose warp instead of a separate pass. The seam cut needs low-frequency ownership, not a second full warp.

**Acceptance.** Same ownership map as today; roughly 18 % off the total.

### Phase 3 — Make the warp fast

**Why.** 41 s to remap ten frames into a 6.6 MP canvas is not plausible for `cv2.remap`, which should take seconds. Either the per-pixel map generation dominates, the maps are float64, or buffers are rebuilt per image.

**How.** Measure before changing: split the stage into map generation and remap. Then fix what the measurement shows — compute maps once in float32, cache them per camera, tile the remap so it stays inside cache.

**Acceptance.** Warp under 20 s at 6.6 MP and under 40 s at 30 MP, with output unchanged.

### Phase 4 — Fold vignetting into the warp

**Why.** 39 s and a full extra frame buffer per image, for a radial multiply that can happen on the same pass as the remap.

**How.** Precompute the radial gain once per camera and apply it while the warped pixel is fetched or immediately after, instead of a separate full-resolution pass over every frame.

**Acceptance.** Vignetting stage ≈ 0 s; pixels within 1/255; one fewer full set of frames resident.

### Phase 5 — Threads that actually help

**Why.** The machine under test has two cores and the ThinkPad has eight threads. The current process pool pays inter-process transfer costs and measured slower than serial.

**How.** Use threads for the OpenCV calls, which release the interpreter lock: `remap`, `pyrDown`, `pyrUp`. Measure threads against processes per stage, on both machines.

**Acceptance.** Close to 2× on eight threads, no regression on two.

### Phase 6 — The quality tail

Only once the plumbing is sound.

- **Wall seam**: a measured 5.44 grey-level step at x ≈ 2636, slightly chromatic. Options: finer seam resolution, smoothing the ownership boundary, or a tone-mapping-off comparison.
- **Seam map shape**: irregular around the nadir; never seen in the reference stitcher. Raise seam resolution and smooth the label map.
- **Polar registration**: ring 1.3–1.9 px, poles 8–12 px, patch 26–52 px.
- **Patch parallax**: the hand-held patch is fitted as a rotation when it is a translated viewpoint.

Each is a measurement and a fix, not an opinion.

---

## 6. Sequencing and gates

1. **Phase 1 and Phase 3 together** decide whether 112 MP is practical. Do them first, then re-measure at 30 MP.
2. **Phase 4 and Phase 2** are cheap, remove duplicated work, and follow.
3. **Phase 5** after the redundancy is gone, so threads are spent on necessary work.
4. **Phase 6** interleaved whenever a render shows something.

**Gate after Phase 1 + 3:** if 30 MP is not comfortably under two minutes and two gigabytes on the HP, the compiled-kernel question is put to the user with numbers.

---

## 7. Decisions that belong to the user

- **Accepting the banded blend's 1–2 level difference** at slice boundaries — a quality trade, however small.
- **Whether 30 MP at reference-like speed is the target**, or 112 MP at any speed.
- **Whether to keep the render cache** at its current cost: it holds untouched warps so slider edits are instant, and that convenience is paid for in memory.
- **When a version number moves**, already settled: only when the program behaves differently; cosmetic work waits.
- **What ships to GitHub, and when.** From now on every version goes up, with a description of what changed.

---

## 8. How every change is verified

The same gate for every item, without exception:

1. **Measure the current behaviour** and write the number down.
2. **Make one change.**
3. **Re-measure** the same way, on the same frames.
4. **Compare the panorama numerically** — identical, or a stated difference with its size and its extent.
5. **Run the tests** (74 at present) and the linter.
6. **Only then** a version number, a package, and a description on GitHub.
7. **The user's eyes** on a real render decide quality. Nothing visual is ever claimed unseen.

---

## 9. What we will not do

- **No synthetic fill.** No cropping, skewing, stretching, or inventing pixels to cover black. Black means "not captured".
- **No "fill holes".** It swirls the poles and looks amateur; it was rejected on sight.
- **No shortcuts that trade stitching accuracy for speed.** If a speed change alters geometry, it is a different change and it is measured as one.
- **No guessing at visual results.** Screenshots, or it did not happen.
- **No hammering the machine while the user is working.** Stitches run when asked, or in the background with generous timeouts.

---

## Appendix — numbers log

| measurement | value | build |
|---|---|---|
| 4.0 MP stitch, peak memory | 2370 → 2323 MB | 1.0.60 → a6e342a |
| 4.0 MP stitch, retained | 1482 → 1435 MB | 1.0.60 → a6e342a |
| 6.6 MP stitch, total time | 161.7 s | a6e342a |
| 6.6 MP stitch, peak memory | 2724 MB | a6e342a |
| 29.8 MP stitch (Test B) | 274 s, 6938 MB | 1.0.60 |
| 29.8 MP stitch, before banding | 374 s, 6499 MB | a6e342a |
| 29.8 MP stitch, banded | 336 s, 4196 MB | 1.0.61 |
| banded difference | ≤2/255 on 0.011 % of pixels | 1.0.61 |
| 112 MP reference | 14994 × 7497 | the reference stitcher |
| the reference stitcher 112 MP | 152 s, about 12 GB observed | reference 13.10 |
| ring registration | 1.3–1.9 px | current |
| the reference stitcher control-point distance | 1.29 px | the reference stitcher |
