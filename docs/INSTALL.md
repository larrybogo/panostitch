# Installing and testing Panostitch

## Debian and Ubuntu

These commands run from the extracted source ZIP. This test build targets
Debian 12 and later. Ubuntu needs a release that provides the same Python 3
and PyQt6 WebEngine packages, such as Ubuntu 24.04 with Universe enabled.
For other distributions use the [source instructions](#run-from-source).

1. Save any open projects under new names, export finished work and quit the
   existing application. A browser server started in a terminal stops with
   **Ctrl+C** there. Keep your original photos and projects as backups.
2. Check the package name and install the local file. This replaces the
   system package. `apt` resolves missing dependencies from your distribution
   and may need an internet connection.

   ```sh
   dpkg-deb -f ./dist/panostitch_1.0.100.23_all.deb Package Version
   sudo apt install ./dist/panostitch_1.0.100.23_all.deb
   dpkg-query -W panostitch
   ```

3. Run the optional self-test as your normal user. It generates three small
   frames, starts the installed server on a free local port, checks the
   packaged interface, aligns, stitches, verifies the exported JPEG, reopens
   a project, then removes its temporary files.

   ```sh
   /usr/bin/python3 tools/install_check.py
   ```

4. To try the interface without changing existing masks or recovery files,
   use a separate state directory. Work on a **copy** of a capture. The state
   directory isolates local settings; files you explicitly save or export still
   go to the location you choose.

   ```sh
   export PANOSTITCH_STATE_DIR="$HOME/.local/state/panostitch-trial"
   panostitch
   ```

   The default opens the native window. Use `panostitch gui` for the browser.
   Run as a normal user. The Qt and browser interfaces share the same local
   service when the version, build, state directory and requested port match.
   Check the version in the footer or **Help → About Panostitch**.

5. When the trial is over, quit the trial server and run
   `unset PANOSTITCH_STATE_DIR` in that terminal to return to your usual
   sessions. Starting from the application menu normally uses the default
   directory, `~/.local/state/panostitch`. Keep this directory if you need
   old masks, timing history or session recovery.

See [Working with a capture](EDITING.md) for the interface and a checklist
for comparing an existing shoot.

### Roll back to the supplied version

Close Panostitch before changing versions. From the extracted ZIP:

```sh
sudo apt install --allow-downgrades ./dist/panostitch_1.0.100.20_all.deb
dpkg-query -W panostitch
unset PANOSTITCH_STATE_DIR
```

Reopen a copy of the original project. The previous build uses its own
startup rules for recovery. Do not rely on a temporary session as your only
backup. To remove the system application instead, use `sudo apt remove panostitch`.

### What gets installed

| Location | Purpose |
|---|---|
| `/usr/lib/panostitch` | Python modules and bundled HTML, styles, scripts and SVGs |
| `/usr/bin/panostitch` | Browser launcher and CLI |
| `/usr/share/applications/panostitch*.desktop` | Browser and native window menu entries |
| `/usr/share/icons/hicolor/512x512/apps/panostitch.png` | Desktop icon |
| `/usr/share/doc/panostitch/` | Documentation and licence |
| `/usr/share/man/man1/panostitch.1.gz` | Manual page |

The package uses Python 3.10+, NumPy, OpenCV, Matplotlib, PyQt6 and Qt
WebEngine from the distribution. SciPy and Tk are recommended. If a graphical
chooser is unavailable, use **File → Enter folder path**. To open a specific
folder on a new server: `panostitch --path "$HOME/Pictures/My capture"`.
The server binds to `127.0.0.1:8765` by default and prints its chosen URL if
the port is busy. Keep it on the loopback interface. Use
`panostitch --no-browser` for a terminal-only launch.

## Run from source

Use Python 3.10 or newer in a virtual environment. From the project root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m panostitch gui
```

On Debian you may need `python3-venv`, `python3-pip` and `python3-tk`.
The convenience script `sh desktop/start-panostitch.sh` uses the same
environment and port 8766 by default. Set `PANOSTITCH_PORT` to override it.

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m panostitch gui
```

For the optional native window, install `PyQt6-WebEngine` in that environment
and use `python -m panostitch desktop` with the environment's Python.
Installing the supplied wheel also provides the `panostitch` command. The
The installed launcher opens the desktop window by default. The Python console
entry point takes an explicit subcommand: `panostitch gui`, `panostitch desktop`,
`panostitch generate`, `panostitch stitch` or
`panostitch benchmark`. Use `python tools/install_check.py --python` from
the source tree to check an installed wheel.

## Build a separate Debian package

```sh
sh packaging/build-deb.sh "$PWD/.cache/debian-build"
```

Use an empty output directory. The builder rotates older packages in its
output directory and honours `.fallback` there. A build requires `dpkg-deb`;
an installed copy of Panostitch is unnecessary.
