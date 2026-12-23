"""Compare a GUI alignment, preview and native-resolution JPEG against a baseline.

The same helper runs on an unmodified 1.0.100.20 checkout or a later build.
All temporary files and masks use a disposable home. The GUI server is never
started, so checks do not interact with other Panostitch windows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import threading
from pathlib import Path

import cv2


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        result = hashlib.sha256()
        for block in iter(lambda: handle.read(1 << 20), b""):
            result.update(block)
        return result.hexdigest()


def render(folder: Path, scratch: Path) -> dict:
    from panostitch import gui

    if hasattr(gui, "_run_job"):
        jobs = exports = gui
    else:
        from panostitch.services import exports, jobs

    settings = {"cpu_threads": 1, "capture_layout": "ring6_zenith_nadir",
                "lens_model": "circular_fisheye", "work_megapix": 1.5}
    state = {}
    lock, cancel = threading.Lock(), threading.Event()
    cv2.setRNGSeed(11)
    jobs._run_job(str(folder), settings, {}, [], [], state, lock, cancel)
    if state["status"] != "aligned" or not state.get("layout"):
        raise ValueError(state["message"])
    root = Path(state["artifact_dir"])
    output = {
        "sources": {s["name"]: digest(folder / s["name"]) for s in state["source_images"]},
        "pairs": [[p["i"], p["j"], p["verified"], p["inliers"]] for p in state["pairs"]],
        "layout": digest(root / state["layout"]),
        "kept": state["kept_images"], "rejected": state["rejected_images"],
    }
    print(f"Aligned {len(output['sources'])} frames, verified {state['verified']} pairs.", flush=True)
    for mode in ["preview", "full"]:
        state["run_spec"]["settings"]["output_full"] = mode == "full"
        jobs._preview_job(state, lock, {}, cancel)
        if state["status"] != "done":
            raise ValueError(state["message"])
        photo = root / state["panorama"]
        target = scratch / f"{mode}.jpg"
        exports._save_job(target, photo, state, lock, cancel, state["preview_generation"])
        if state["status"] != "done" or digest(target) != digest(photo):
            raise ValueError("JPEG export did not reproduce the render: " + state["message"])
        image = cv2.imread(str(target))
        output[mode] = {
            "export": digest(target),
            "pixels": hashlib.sha256(image).hexdigest(),
            "dimensions": list(image.shape[1::-1]),
            "map": digest(root / state["panorama_overlay"]),
            "coverage": state["coverage_pixels"],
            "rms": state["optimizer"]["rms_after"],
        }
        print(f"{mode}: {output[mode]['dimensions']}, RMS {output[mode]['rms']:.5f}px, "
              f"JPEG {output[mode]['export']}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder containing only the test photographs")
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--record", type=Path)
    modes.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.record and args.record.exists():
        parser.error("Refusing to overwrite a reference manifest.")
    sys.path.insert(0, str(args.source.resolve()))
    with tempfile.TemporaryDirectory(prefix="panostitch-compare-") as scratch:
        os.environ.update(HOME=scratch, USERPROFILE=scratch, MPLCONFIGDIR=scratch)
        os.environ.pop("PANOSTITCH_STATE_DIR", None)
        result = render(args.folder.resolve(), Path(scratch))
    if args.record:
        args.record.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return 0
    expected = json.loads(args.check.read_text(encoding="utf-8"))
    changed = sorted(k for k in result.keys() | expected.keys() if result.get(k) != expected.get(k))
    print("Changed: " + ", ".join(changed) if changed else "Identical alignment, coverage, photos and maps.")
    return int(bool(changed))


if __name__ == "__main__":
    raise SystemExit(main())
