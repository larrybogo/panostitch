# Why image support is off, and what it takes to turn it on

Written 13 November 2026, after image uploads failed and `read_image` returned
"sharp is disabled under Electron on Linux".

## The symptom

- Attaching a screenshot in the web UI fails.
- `read_image` returns: *"sharp is disabled under Electron on Linux … image
  features are unavailable, and every other feature keeps working."*
- Everything else — text, tools, files, shell — works normally.

## The cause, from the harness's own log

`~/.local/share/dsh-tauri/logs/desktop.log`, repeated at every start:

```
[asar-native] refusing sharp: the archive carries no @img/sharp-wasm32
fallback, so image decoding stays unavailable under Electron on Linux and
reinstalling sharp cannot help (issue #1504)
```

The decision is made by the local archive loader, `~/.local/bin/asar-native.cjs`,
in `refuseElectronLinuxSharp()` (around line 100):

1. If the loaded module is `sharp` **and the process is Electron on Linux**, it
   looks for `node_modules/@img/sharp-wasm32` inside the archive. If it is
   absent, `sharp` is refused with `ERR_DSH_SHARP_ELECTRON_LINUX`.
2. Any `@img/sharp-linux-*` binary is refused **unconditionally** on the same
   grounds: its prebuilt decoders conflict with Electron's bundled glibc and
   terminate the process (issue #1490/#1504).

This is a deliberate safety guard. The crash it prevents is real: the harness
died twice today, and native image decoders are a plausible culprit.

## The library itself is fine

Extracted from the archive and run under the system Node (v26.8.2):

```
$ node -e "require('sharp')"
sharp loaded: 0.35.5 vips 8.18.7
```

sharp, libvips and the Linux native binding all work. Nothing is missing from
the machine. The block is the guard, and the guard's condition is that the
archive has no WebAssembly fallback.

## What is required to enable vision

In order of least to most invasive:

1. **Run the harness under plain Node, not Electron.** The guard returns
   immediately when `process.versions.electron === undefined`. System Node
   already loads sharp successfully, so this alone would probably be enough.
   `~/.local/share/dsh-tauri/dependencies.json` has `"node": null`, which means
   the app uses its bundled runtime; pointing that at `/usr/bin/node` is the
   change to test.
2. **Add `@img/sharp-wasm32` to the archive** and make sharp resolve to it, so
   the first guard passes. This does not by itself help, because the second
   guard refuses the Linux native binding regardless — the wasm build has to be
   the one actually loaded.
3. **Relax the guard** in `asar-native.cjs` and accept the crash risk it exists
   to prevent. Not recommended: the failure mode is the whole harness dying,
   which is what cost the 271-turn session.

Beyond the decoder, three further conditions have to hold for a screenshot to
reach the model:

4. **The route must declare image input.** The provider catalog carries
   `inputModalities`; a text-only override for the route would reject images
   even with a working decoder. Unchecking "Image" also removes
   `imagePixelBudget` and `imageMaxBytes`.
5. **The attachment objects must still exist.** They are content-addressed under
   `~/.dsh/attachments/v1/objects/`; a missing object makes every request in
   that session fail in 20–60 ms with `TRANSPORT`, which is what
   `dsh-fix-attachments` exists to repair. Current status: scanned 14 sessions,
   nothing to repair.
6. **Records must not be expired.** `~/.dsh/llm-deepseek/files-v3.json` holds
   uploaded-file records with an `expiresAt`; expired records cannot be reused.
7. **A restart of the harness.** No change above takes effect in a running
   process.

## What was tried and did not work

- Reinstalling sharp — the guard ignores the installation.
- `dsh-fix-attachments` — it repairs missing objects, not the decoder; it
  scanned clean.
- Putting the screenshots on disk — the files are readable, but I have no
  decoder to turn them into something I can see, so it does not help the
  assistant side.

## Interim practice

Until the decoder is restored, visual feedback works like this:

- files stay on disk and are analysed with OpenCV by measurement — seam steps,
  colour deltas, registration error, region statistics;
- the user describes what they see, in words;
- no visual claim is made by the assistant from a file it has not measured.

This is slower and it is not a substitute for seeing the picture, but it has
already produced hard numbers (the 398 ‰ wall seam appearing at the same
position in both 1.0.60 and 1.0.61).
