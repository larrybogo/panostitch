# Session handoff — Panostitch

> Historical record. For the 1.0.100.21 test build, start with the
> [README](../README.md), [installation guide](INSTALL.md) and
> [verification results](VERIFICATION.md).

**Written:** 13 November 2026, after the long-running session died on a transport
error at turn 271.
**Purpose:** a new session can start here and know everything that matters,
without the 37 MB transcript.

Read this first, then `git log --oneline -12` and `docs/ROADMAP.md`.

---

## 1. What the project is

A Linux-native alternative to the reference stitcher for stitching 360° panoramas from
circular fisheye frames. The user dual-boots and was booting Windows only for
the reference stitcher and Pano2VR; the aim is to never need Windows for this.

The standard to beat is the reference stitcher's automatic 10-image result — **1.29 px average
control-point distance**.

The user's standing ambition, in their words:

> "our goal is to perfect the stitch with no nadir or zenith artifacts so
> panostitch becomes a valid the reference stitcher alternative."
> "No compromises. We go forward until we solve this panorama perfectly."

The work order they set, and which has held for the whole project:
**stitching → masking → other edits → HDR bracketing last.**

> "All our stitching efforts have to be saved. Now we are only trying to make
> the program look nice, not changing any functionality that we worked so hard
> to get."

---

## 2. Where we stand right now (verified, not remembered)

| fact | value |
|---|---|
| working copy | `/home/des/Downloads/deeepseek Projects/Panostitch` |
| package directory | `panostitch/` (renamed from `panostitch2/`) |
| branches | `main` and `master` both at `d163a74` |
| HEAD | `d163a74` Size the guard to the banded blend, and put 112 MP within reach of 32 GB |
| `__version__` | **1.0.83** |
| installed package | 1.0.82 on the HP; 1.0.83 built and pushed, awaiting install |
| working tree | clean |
| tests | **88 passed**, ruff clean |

### What changed between 1.0.61 and 1.0.83

- **The blend is banded** (`f779783`, 1.0.61). The mosaic is accumulated one
  horizontal slice at a time under a 96 MB budget
  (`REGION_BYTES` in `multiband_blend.py`), so the float accumulators no longer
  grow with the output size. This was the work the earlier handover planned.
- **Nadir patches have a workflow**: their own folder, an editor round trip
  that adopts the file the editor actually saved (including layered formats),
  placement by click, and the patch kept inside the project file.
- **Exposure is fitted in the log domain** from pixels rather than from overlap
  means (`edd4ebd`).
- **The memory guard is recalibrated twice**: 145 → 244 (measured pre-banding),
  then 244 → **160** after banding. It now uses 160 bytes per panorama pixel
  with a margin over the measured 141.
- Stitch-map fixes: the box and the picture stay in step; the map stays usable
  after applying a patch; wording corrected to say the panorama appears after
  stitching.
- `pyproject.toml` was claiming version 1.0.21 (eighteen releases stale) and
  `INSTALL.md` named a pruned package; both fixed at 1.0.83.

---

## 3. The measurement that reset the plan (Test B, 13 Nov)

The user's 17.6 MB, 29.8 MP result on the 16 GB machine:

| quantity | measured |
|---|---|
| panorama | 7723 × 3861 = **29.8 MP** |
| peak RSS | **6.78 GB** |
| bytes per panorama pixel | **244** |
| time | 274 s = **9.2 s/MP** |

the reference stitcher on the same machine: 112 MP in 152 s = **1.4 s/MP**, ~**31 bytes/px**.

So we are **~7× slower per pixel and ~8× hungrier**. That is the honest gap and
it is now the main engineering problem — not nadir artifacts, not seams.

### Re-measured after the banded blend (18 Nov, 1.0.82 code)

Same 30.4 MP output, same machine:

| quantity | before banding | after banding |
|---|---|---|
| peak RSS | 6938 MB | **4287 MB** |
| bytes per panorama pixel | 244 | **141** |
| total time | 274 s | 510 s (unexplained; every stage slowed, including detect) |

So the memory work paid off by ~38 %, and the guard now uses **160** B/px.
What that means per machine: 8 GB → 34 MP, 16 GB with 8.7 GB free → 46 MP,
**32 GB → 112 MP, i.e. genuine full resolution**. The earlier advice that
"32 GB is not the fix" was correct before banding and is **wrong now**.

The time figure is not yet explained: detect went 12 → 27 s, which no memory
change can cause, and this machine is an AMD A9-9425 that benchmarks slowly. A
stitch on the ThinkPad will settle whether the banding costs time.

Two consequences the user has been told plainly:

1. **The RAM purchase is not the fix.** At 244 B/px, 32 GB reaches ~95 MP, not
   112 MP. The memory work is the fix, and it also cuts time.
2. **Do not run Full resolution on the ThinkPad** until the recalibrated guard
   (`5216cae`) is built and installed. The current build could start a stitch it
   cannot finish.

---

## 4. What the last investigation found (why the reference stitcher fits in 16 GB)

Evidence from the reference stitcher's own binary and a 4.3 GB core dump it left in
`[reference stitcher work folder]/`:

| evidence | meaning |
|---|---|
| `MultibandBlenderOutputStreamer` | blend is **streamed block by block**, not held whole |
| `TImagePyramid`, `SourceImageLoader` | source pyramids **loaded on demand** |
| `segmentrect`, `blockingTasks`, `blocksize` assertions | work split into bounded blocks |
| 3.66 GB across 298 mappings — **52.4 MB × 42** and **10.4 MB × 75** | fixed tile pool (52.4 MB ≈ a 4096² RGB tile) |
| 38 threads in the core | worker pool fed per block |

It is not a cleverer algorithm. It is a **bounded working set**: tiles,
streaming output, lazy sources.

### Where our memory actually goes

Measured per stage with an RSS sampler at 8.3 MP output, peak 3045 MB:

| stage | peak | growth | left resident |
|---|---|---|---|
| detect | 1126 | — | 869 |
| warp (seam res) | 1362 | +490 | 958 |
| vignetting | 2086 | +415 | **1671** ← old frames never freed |
| warp (compose) | 2172 | — | 2172 |
| **blend** | **3045** | **+873** | 2252 |
| tone mapping | 2248 | — | 2248 |

**The blend is the term that scales with output size** (+873 MB at 8.3 MP ⇒
~3 GB at 30 MP ⇒ ~12 GB at 112 MP). Earlier plans had aimed at the wrong stage.

---

## 5. The next piece of work, in detail

Two changes, in this order. Both must be verified before anything is built.

### (a) Source frames cannot be freed inside stitch()

They are ~720 MB at full resolution, but the caller owns the list and stitches
twice from it (preview, then final), so dropping the local reference frees
nothing.  Releasing them means the app either reloads frames for the second
pass or hands ownership over — a behaviour change, not a memory tweak.

`vignetting` leaves ~700 MB of dead frames resident. The compose warp needs the
full-resolution frames again, so the fix is to release the seam-resolution
warped copies (and any float buffers) once vignetting has applied its gain.
Expected saving: ~400–700 MB at 8 MP, several GB at 112 MP.

### (b) Band the blend — the real lever

`panostitch/multiband_blend.py:29` currently allocates full-panorama
accumulators:

```python
acc  = [np.zeros((H >> l, W >> l, 3), np.float32) for l in range(bands + 1)]
wacc = [np.zeros((H >> l, W >> l, 1), np.float32) for l in range(bands + 1)]
label = np.full((H, W), -1, np.int32)
union = np.zeros((H, W), bool)
```

At 112 MP that is ~1.34 GB (band 0 `acc`) + 0.45 GB (`wacc`) + 0.45 GB (`label`)
+ 0.11 GB (`union`) before the output and the pyramids — roughly 4 GB of buffers
to produce a 0.34 GB image.

`blend()` **already accepts `y_bounds`** (`multiband_blend.py:31`), but it is
only used to crop the vertical extent for spherical output
(`stitcher.py:717–745` and `1028–1056`). Banding by rows is therefore the
natural shape of the change:

- loop over horizontal strips with an overlap of `step` (= `1 << bands`) plus a
  pyramid margin, blend each strip into a preallocated `uint8` output, discard
- keep `label`/`union` only for the strip being processed, or build `label` once
  at a reduced resolution if it is only needed for the crop and the stitch map
- the two call sites are `stitcher.py:743` and `stitcher.py:1054`

**Acceptance criteria**

1. On a small stitch (~1–3 MP), the banded output is **bit-identical** to the
   current blend. This is the same standard used for the tone-mapping change.
2. Peak RSS at 8.3 MP drops by roughly the +873 MB the blend currently costs.
3. Peak RSS at ~30 MP fits well inside the machine, and time does not regress.
4. `pytest` still 74 passed.

Then: bump the version (a number is never reused for changed content — use
`--reinstall` instead), build the deb, install, verify with
`curl -s http://127.0.0.1:8765/api/version`, and record the new peak.

---

## 6. Open items and decisions still pending

- **Wall seam**: measured at x≈2636, a **5.44 grey-level** step (left
  B219.8/G217.4/R215.3, right B216.1/G216.2/R212.9) — small, slightly chromatic.
  Options on the table: finer seam resolution (`seam_megapix` 0.2 → 0.6),
  smoothing the ownership boundary, or a tone-mapping-off comparison.
- **Squiggly seam map** around the nadir: raise `seam_megapix` and/or
  morphologically smooth the label map.
- **Nadir**: patch homography for the off-nodal patch was agreed but not
  implemented. Residuals: ring 1.3–1.9 px, poles 8–12 px, patch 26–52 px.
- **The missing side of the panohead**: the patch frame (image 10) is given
  ownership of the nadir by design, which removes both sides of the tripod in
  the result. the reference stitcher shows both because it does not give that frame special
  ownership. One-run test: exclude image 10 and re-stitch — both sides should
  reappear. Then it is a design decision.
- **Preview vs export resolution**: Save should re-render at native
  `compose_megapix` from cache.
- **Project files**: masks belong to the `.panostitch` project, not the folder.
  The user was explicit that the program must not remember masks per folder and
  must ask to save a project or the work is lost.
- Vignetting spends **30 s** (11 % of the run) on what should be a lookup.
- `exposure_compensation` is `False` in the user's
  `/home/des/Downloads/Sample Pano /house terrace.panostitch` but `True` by
  default in code — worth restoring.
- Verify pole offsets and thread auto-setting on the ThinkPad.

---

## 7. Ground truth about the environment

- **App**: installed copy on port **8765**; a dev server, if running, on 8766.
  Stale servers must be stopped before installing.
- **Sample frames**: `/home/des/Downloads/Sample Pano /10 opencv_merged/pano_bracket_01..10.jpg`
  — 1–6 ring at 60°, 7 zenith, 8–9 nadir pair 180° apart, 10 hand-held floor
  patch. The folder also collects finished panoramas; `_image_files` excludes
  `panostitch-panorama*`, but a stray file has broken a run before.
- **Artifacts**: `~/.local/state/panostitch/sessions/run-*/`, masks under
  `~/.local/state/panostitch/masks/`, timings in `timings.jsonl`.
- **Machine**: 15.5 GB RAM, **2 cores**, Debian, `DISPLAY=:0`.
  `strace`, `xdotool`, `gdb`, `perf` are available; there is no `rea` CLI and no
  registered REA server.
- **the reference stitcher**: `[reference stitcher work folder]`, plus `core.4` (4.3 GB) — a
  ready-made snapshot of its memory layout.
- **Disk**: tight. `~` was 93 % full; free space must be checked before
  stitching at size, and `_prune_sessions(keep=2)` exists for a reason.
- **Package**: `packaging/build-deb.sh`, two-version policy plus a pinned
  fallback `dist/.fallback` (= 1.0.49), documented in `docs/RELEASING.md`.

---

## 8. How to work with this user

These are corrections they have made, and they are not optional:

- **Ask permission plainly** — what and why, in plain English. No jargon
  ("launcher", "step rail"); say "the Plank icon", "the numbered menu".
- **Never claim a visual result you have not seen.** Screenshots are the only
  view of their machines. Request one and wait for it.
- **Flag weaknesses as you go** rather than after they have bought RAM.
- **Commit every change**, but do not bump the version unless the program
  behaves differently, and never reuse a version number for changed content.
- **Do not restart the server without announcing it** — it discards their
  in-page session and interrupts testing.
- **Do not hammer the CPU** while they are working. Long background jobs die;
  run stitches in the foreground with generous timeouts or through the app API.
- **Do not push** unless asked.
- No proprietary references remain in the repo (third-party viewer names removed from
  code, docs and README) and no borrowed photographs.

---

## 9. What died, and how to avoid repeating it

The old session reached **271 turns** with 1,833 tool calls and 37 MB of
transcript. Its final turns failed with `TRANSPORT` on every retry, within about
500 ms — a request the API would not accept, not a flaky network.

The lesson is not "retry harder". It is:

- keep **this** file current at the end of each working session
- keep bulky tool output out of the conversation (write it to a file, print a
  summary)
- when a session dies, the transcript is at
  `~/.dsh/sessions/--home-des-Downloads-deeepseek~0020Projects--/session-*/session.v4.jsonl.zstd`
  and can be decompressed with `zstd -dc` — nothing is truly lost

---

## 10. One-line summary

Stitching quality is at the reference stitcher level; **speed and memory are not** (7× slower,
8× hungrier per pixel). The measured culprit is the blend (+873 MB at 8.3 MP,
~12 GB at 112 MP), and the fix is to band it by rows and free frames after
vignetting — after which 112 MP should fit in this machine.
