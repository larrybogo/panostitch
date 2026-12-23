# Image sources and reproduction

The five JPEGs here are screenshots of the running 1.0.100.21 web interface
in Chrome at 1440 × 900. The source sheet, matched points, panorama, stitch
map and 360° viewer come from the same session. They use **Boma**, photographed
by Greg Zaal and processed by Jarod Guest for [Poly Haven](https://polyhaven.com/a/boma).
The separate outdoor screenshots use [Kloppenheim 06](https://polyhaven.com/a/kloppenheim_06)
by Greg Zaal. [Lebombo](https://polyhaven.com/a/lebombo), also by Greg Zaal,
was used for a failed-match check. These panoramas are available under
[CC0](https://polyhaven.com/license).

Each test sequence was reprojected from one existing 360° panorama into
simulated camera frames. This makes repeatable software comparisons possible.
It cannot reproduce real parallax, motion or errors in a physical lens.
The supplied terrace photographs were unavailable as individual frames.

`panostitch.png` is the original 512 × 512 desktop icon supplied in the
1.0.100.20 archive, with origin metadata added. Its decoded pixels are
unchanged. The wordmark symbol, capture illustration and control icons in
`panostitch/web/` are original SVGs in this build. The interface uses
locally installed system fonts.

## Reproduce the screenshots

Download the 4K HDR versions from the scene pages above into `.cache/`. From
the project root, with development dependencies and Chrome or Playwright
Chromium available:

```sh
python tools/fixture_ring.py '.cache/Boma Café' --count 8 --height 2400 --texture .cache/boma_4k.hdr
python tools/readme_shots.py --folder '.cache/Boma Café' --out .cache/boma-shots --full --responsive
python tools/fixture_ring.py '.cache/Kloppenheim ridge' --count 6 --height 1400 --exposure 3.7 --texture .cache/kloppenheim_06_4k.hdr
python tools/readme_shots.py --folder '.cache/Kloppenheim ridge' --out .cache/outdoor-shots
```

Use empty frame directories. `--publish` on the Boma screenshot command
replaces the five JPEGs in this directory. Review credits and embedded
metadata whenever replacing the published images. The HDR inputs are
identified by these SHA-256 values:

```text
7a12f964df5dc4284d50669b8311926b8e56cada0ab7e8b9e67a6858b642e7da  boma_4k.hdr
0e668c7a13101343d8cff37cdab4b440bb3483a4c8f9e8435df53e12eb843150  kloppenheim_06_4k.hdr
```
