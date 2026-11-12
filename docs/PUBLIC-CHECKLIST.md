# Public release checklist

Status of the repository before it is presented publicly. Items marked **done**
are already in the code; the rest need a decision or a change of behaviour
from the maintainer.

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

- [x] **No personal filesystem paths in tracked files.** `desktop/panostitch2.desktop`
      and `desktop/panostitch.dockitem` were removed; they held
      `/home/des/...` paths. Tool scripts now read `PANOSTITCH_SAMPLE` instead
      of naming a local folder.
- [x] **No e-mail addresses in tracked files.**
- [x] **No state, sessions, masks or recovery files tracked.** These live under
      `~/.local/state/panostitch2` and are ignored.
- [ ] **Screenshots show a private house.** The README images show the terrace
      and the interior. Publishing them identifies the property. Confirm you
      are content with that, or use a neutral location for the public images.
- [ ] **Commit authorship.** The history contains 14 commits by
      `Adarsh Ranjan <ranjanadarsh025@gmail.com>` from the upstream project this
      fork descends from, and the remainder by `bogavante@duck.com`. Both are
      already public in prior repositories; decide whether that is acceptable
      or whether the history should be squashed.

## Legal and licensing

- [x] **MIT licence present** with the original copyright notice intact
      (`Copyright (c) 2026 Adarsh Ranjan`). The licence requires keeping it.
- [ ] **Attribute the upstream project** in the README, since this is derived
      work: state plainly that it builds on the original Panostitch.
- [x] **Third-party sample photographs removed from the tree *and* history.**
      The history was rewritten to drop them, so a clone no longer downloads
      them: 24 MB became 1.9 MB. A pre-rewrite bundle is kept locally for
      reference.
- [x] **No proprietary material referenced.** Every mention of commercial
      panorama software was removed from the code comments, the documentation
      and the README. The notes describe this project's own decisions only.
- [x] **No third-party photographs in the repository.** The borrowed sample
      sets and their generated results were removed; the screenshots are of our
      own capture.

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

- [ ] **The application runs a local web server.** It binds to `127.0.0.1`
      only, so it is not reachable from the network, but a reader should know
      that it opens a port and that the browser is the interface.
- [ ] **State is written under `~/.local/state/panostitch2`**, including
      masks and session checkpoints, and is not encrypted. Anyone with access
      to the account can read it.

## Before pressing "publish"

1. [x] Screenshots in place: the workflow with frames loaded, a verified
   pair's match lines, and the stitched panorama with the seam map. None of
   them shows a filesystem path, browser chrome or personal data.
2. Decide on the third-party sample sets and the rollback tags.
3. Confirm the property in the screenshots is acceptable to publish.
4. Tag the release with the version in `panostitch2/__init__.py`.
