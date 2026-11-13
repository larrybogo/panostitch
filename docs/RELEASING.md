# Releasing

## The two-package rule

The repository always carries **exactly two packages**: the current release and
the one before it.

| slot | purpose |
|---|---|
| newest | the version to install |
| previous | the fallback, for when the newest misbehaves |

Keeping the previous package is not sentiment; it is the difference between a
bad release and a lost afternoon. If a build turns out worse — a stitch
regresses, a machine behaves oddly — going back is one command:

```sh
sudo apt install --allow-downgrades ./dist/panostitch_<previous>_all.deb
```

The build script prunes anything older than the last two automatically, so the
rule enforces itself rather than depending on anyone remembering it.

## The pinned fallback

`dist/.fallback` names a version that must stay available even after it stops
being the previous release. It is used when a known-good build should outlive
the usual rotation — for example the release that was verified on the machine
before a risky change. The build script never removes the pinned package.

## Keep the README current

Every release updates the README: the stated version, and the speed table with
fresh measurements from that build. A README quoting an old version or old
timings is worse than no README, because it describes a program that no longer
exists. The version and package references are enforced by tests; the timings
are not, so they are a checklist item rather than an assumption.

## When a version number changes

A new version costs a reinstall on every machine, so it is earned, not automatic.

**Bump the version only when the program behaves differently:**

- anything that changes the stitched panorama, its resolution, its colour or its
  timing
- performance or memory work
- new or changed controls that affect the result
- dependencies, packaging, or anything a user must accept
- bug fixes that change output

**Do not bump, and do not publish a package, for:**

- wording, labels, tooltips, layout, colours
- the README, the docs, code comments
- anything a screenshot would show but a stitch would not

Those changes accumulate in the repository and ship with the next functional
release. Nothing is lost; they simply wait for a reason to travel.

**Testing a cosmetic change without a package:** run from the source tree with
`./desktop/start-panostitch2.sh`, which serves the working copy on port 8766 and
is always current after `git pull`. The installed program stays at its version
until there is something functional to install.

**Never publish two different packages under one version number.** That was the
rule before this one, and it still holds: if a package is rebuilt, the version
moves. What changes here is that cosmetic edits are not packaged at all.

## Cutting a release

1. **Bump the version** in `panostitch2/__init__.py` and
   `desktop/start-panostitch2.sh`, and in the README's "Current version" line.
2. **Build**: `./packaging/build-deb.sh`. This writes
   `dist/panostitch_<version>_all.deb` and removes any package older than the
   previous release.
3. **Run the checks**: `pytest`, `ruff check`, and the page check
   (`tools/ui_check.py`). The documentation tests assert that the install guide
   names a package that exists, so the build must come *before* the tests.
4. **Verify the package** rather than trusting the build:
   ```sh
   dpkg-deb -f dist/panostitch_<version>_all.deb Package Version Depends Recommends
   lintian dist/panostitch_<version>_all.deb
   ```
5. **Commit both packages** — the new one and the previous one — with the
   version bump and any code changes.
6. **Push** to `main`, `panostitch2` and `master`.
7. **Update the README speed table** with measurements from this build.
8. **Verify from a clone**: the repository should contain the package, and its
   checksum should match the one just built.

## What must be stated in the release notes

If a release changes the stitched output rather than only its speed or its
interface, say so plainly, and say what to compare. Speed changes cannot
affect the panorama; geometry changes can.

## Version numbers

`MAJOR.MINOR.PATCH`, with `PATCH` moving for every release that is installed
on a machine. The package version and `__version__` must always agree; a
mismatch is how a test session ends up measuring a build that is not the one
under discussion.

## Rollback tags

Two tags are kept as return points in the history:

- `pre-ui-overhaul` — before the interface redesign that was rejected
- `stitching-good-20261110` — the first capture that stitched cleanly

They are git refs, not packages, and cost nothing to keep.
