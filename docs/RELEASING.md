# Preparing a Panostitch release

The current test build is 1.0.100.21. The supplied 1.0.100.20 package is its
rollback target. The source ZIP retains the other historical packages as
received. They are useful when comparing behaviour over time.

## Before building

1. Give each distributed functional build a unique version. Match
   `panostitch/__init__.py`, `pyproject.toml`, `README.md`, `CHANGELOG.md`
   and `docs/INSTALL.md`. Preserve all four numeric components when present.
2. Describe changes to output, defaults, performance, saved projects and
   dependencies. State which images and settings were used in comparisons.
3. Run the old and new stitchers on the same frames with the same dependencies.
   See [Verification](VERIFICATION.md) for commands and scope. Check camera
   layout, retained frames, ownership, actual pixels and exported files.
   Keep the reference files read-only. Record a separate baseline for any
   case where the old version could only solve the cameras.
4. Capture representative views with `tools/readme_shots.py`. Use photographs
   cleared for redistribution. Include their origin in `assets/README.md`.

## Build in an empty output directory

On Debian, install `dpkg-dev` and `gzip`. For the wheel, use an isolated
Python environment with `build` installed.

```sh
mkdir -p .cache/release
sh packaging/build-deb.sh "$PWD/.cache/release"
python -m build --wheel --outdir .cache/release
dpkg-deb -f .cache/release/*.deb Package Version Depends Recommends
dpkg-deb -c .cache/release/*.deb
```

The Debian builder rotates its **output directory**, keeping the two newest
packages plus the version named by `.fallback` there. Running it without an
output argument rotates `dist/`. Always use a separate output directory when
preserving the archive. Copy only the new package into `dist/` after checking
its version. The historical pin in this tree names 1.0.49. It serves a
different purpose from the immediately preceding release.

`SOURCE_DATE_EPOCH` controls the Debian changelog timestamp and the archive
timestamp ceiling. For equivalent rebuilds use identical files, the same
Debian tools and the same Git context: a checkout with history includes
recent commit subjects in the Debian changelog. The supplied test package
was built from a clean source snapshot without `.git`.

## Verify the candidate

```sh
python -m pip install -r requirements-dev.txt
python -m playwright install chromium
python -m pytest -q
python -m ruff check
python tools/ui_check.py
python tools/install_check.py --checkout
for script in panostitch/web/*.js; do node --check "$script" || exit 1; done
sh -n packaging/build-deb.sh
sh -n desktop/start-panostitch.sh
```

The documentation tests expect the current package in `dist/`. Confirm that
the browser checks actually ran. In a separate environment, install the built
wheel, run `python tools/install_check.py --python` and run the Qt check with
`python tools/desktop_check.py --installed` after installing PyQt6 WebEngine.
Use `--screenshots .cache/qt-views` to save the rendered Qt views. Use
`--folder` for a known circular fisheye sequence. Under full CPU emulation,
`PANOSTITCH_TEST_TIMEOUT` increases the workspace test deadlines in seconds.

Use a disposable Linux machine for the following checks:

- Install the candidate with `apt`. Run `dpkg -V panostitch`, validate both
  desktop entries with `desktop-file-validate` and check the application
  files against the source snapshot.
- Run `/usr/bin/python3 tools/install_check.py` as a normal user. Test
  `panostitch`, `panostitch desktop`, the command-line tools and the
  control-point child window. The optional automated Qt test is
  `PYTHONPATH=/usr/lib/panostitch /usr/bin/python3 tools/desktop_check.py --installed`.
- Install the previous package with `--allow-downgrades`, verify the version
  and launcher, then reinstall and retest the candidate. Follow
  [Installation and rollback](INSTALL.md).

Archive the tested files, include checksums, extract the finished archive
and repeat the smoke test. Keep the previous build, its checksum and a copy
of the original projects. Publication and distribution are separate steps.
