# Public release checklist

Historical checklist for the upstream repository. This local 1.0.100.21
build was prepared for testing. Recheck the repository, its history and
access settings before publishing anything.

## Credentials and secrets

- [x] **No API keys, tokens or passwords in tracked files.** A search for
      `api_key`, `secret`, `password`, `token`, `private key` and common
      provider prefixes found nothing.
- [x] **No `.env` files, shell history or SSH material tracked.** `.gitignore`
      covers scratch state, build output and caches.
- [x] **No credentials in the package.** The `.deb` contains source, a
      launcher, a desktop entry, an icon and a man page only.
- [ ] **Check GitHub Actions for secrets** if CI is ever enabled: none are
      defined at present, and none are needed.

## Personal information

- [x] **No personal filesystem paths in tracked files.** `desktop/panostitch.desktop`
      and `desktop/panostitch.dockitem` were removed; they held
      `/home/des/...` paths. Tool scripts now read `PANOSTITCH_SAMPLE` instead
      of naming a local folder.
- [x] The package uses a role address in its Debian metadata.
- [x] **No state, sessions, masks or recovery files tracked.** These live under
      `~/.local/state/panostitch` and are ignored.
- [x] **Current screenshots** use CC0 photographic fixtures. See
      [credits and reproduction](../assets/README.md).
- [ ] **Review earlier history** for private captures and author details
      before sharing a Git repository. The source ZIP omits Git history.

## Legal and licensing

- [x] **MIT licence present** with the original copyright notice intact
      (`Copyright (c) 2026 Adarsh Ranjan`). The licence requires keeping it.
- [x] The README credits the original Panostitch and its author.
- [x] **Third-party sample photographs removed from the tree *and* history.**
      The history was rewritten to drop them, so a clone no longer downloads
      them: 24 MB became 1.9 MB. A pre-rewrite bundle is kept locally for
      reference.
- [x] **No proprietary material referenced.** Every mention of commercial
      panorama software was removed from the code comments, the documentation
      and the README. The notes describe this project's own decisions only.
- [x] The README screenshots credit the photographers and link to the licence.
      The optional Boma test data is distributed separately.

## Repository hygiene

- [x] **One project only.** The earlier Rust prototype branch was deleted and
      its objects purged; the default branch holds this version.
- [x] **The package is committed** at the package in `dist/`, so a
      Debian machine can install without building.
- [x] **Install instructions** in `docs/INSTALL.md`, linked from the README.
- [ ] **Decide on the two rollback tags** (`pre-ui-overhaul`,
      `stitching-good-20261110`). They point at private development states and
      are harmless, but they are not meaningful to a visitor.
- [ ] **Repository description, topics and a short About line** on GitHub.
- [x] **Repository is private** (decided 12 November 2026). Cloning and
      downloading the package need an authenticated account, so the screenshots
      of the property and the commit history are not exposed. Revisit before
      announcing the project, and settle the property question first if that
      day comes.

## Behaviour worth stating publicly

- [x] **The application runs a local web server.** The installation guide
      documents the default `127.0.0.1:8765` address. Keep it on loopback.
- [ ] **State is written under `~/.local/state/panostitch`**, including
      masks and session checkpoints, and is not encrypted. Anyone with access
      to the account can read it.

## Before pressing "publish"

1. [x] Screenshots in place: the workflow with frames loaded, a verified
   pair's match lines, and the stitched panorama with the seam map. None of
   them shows a filesystem path, browser chrome or personal data.
2. Decide on the third-party sample sets and the rollback tags.
3. Review screenshots and previous commits for personal information.
4. Tag the release with the version in `panostitch/__init__.py`.
