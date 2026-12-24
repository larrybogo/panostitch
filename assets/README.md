# Sample capture and screenshots

The five JPEGs here are screenshots of the running **1.0.100.25** interface at
1440 × 900. They use Panostitch's ten-frame sample capture
(`pano_bracket_01.jpg` through `pano_bracket_10.jpg`). The source sheet,
matched points, panorama, stitch map and 360° viewer all come from the same
session. No third-party panoramas are used.

`panostitch.png` is the 512 × 512 desktop icon from the 1.0.100.20 archive.
The wordmark symbol, capture illustration and control icons in
`panostitch/web/` are original SVGs. The interface uses locally installed
system fonts.

## Reproduce the screenshots

From the project root, with development dependencies and Chrome or Playwright
Chromium available:

```sh
python tools/readme_shots.py --folder "/path/to/sample-10-frames" \
  --out .cache/sample-shots --full --publish
```

`--publish` replaces the five JPEGs in this directory. The sample capture is
the photographer's own ten-frame set; the repository does not redistribute the
original frames.
