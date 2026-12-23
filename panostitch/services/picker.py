"""Optional native file dialog fallback, isolated from the local server and Qt."""
from __future__ import annotations

import sys
from pathlib import Path


def choose(mode: str, initial: Path) -> str:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
        directory = initial if initial.is_dir() else initial.parent
        options = {"parent": root, "initialdir": str(directory if directory.is_dir() else Path.home())}
        if mode == "folder":
            return filedialog.askdirectory(**options, title="Choose image folder", mustexist=True)
        if mode == "image":
            return filedialog.askopenfilename(**options, title="Choose edited patch")
        if mode == "export":
            return filedialog.asksaveasfilename(
                **options, title="Export panorama", initialfile=initial.name, defaultextension=".jpg",
                filetypes=[("JPEG", "*.jpg *.jpeg"), ("PNG", "*.png"), ("TIFF", "*.tif *.tiff"),
                           ("WebP", "*.webp"), ("All files", "*")])
        formats = [("Panostitch project", "*.panostitch"), ("JSON", "*.json")]
        if mode == "save-project":
            return filedialog.asksaveasfilename(
                **options, title="Save project", initialfile=initial.name,
                filetypes=formats, defaultextension=".panostitch")
        return filedialog.askopenfilename(**options, title="Open project", filetypes=formats)
    finally:
        root.destroy()


if __name__ == "__main__":
    print(choose(sys.argv[1], Path(sys.argv[2])))
