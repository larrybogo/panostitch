# Installing Panostitch on Debian

The repository ships a prebuilt package, so no build step is needed.

## Quick install

```sh
git clone https://github.com/larrybogo/panostitch.git
cd Panostitch
sudo apt install ./dist/panostitch_1.0.100.20_all.deb
```

If you do not want to clone, download `dist/panostitch_1.0.100.20_all.deb` from
the repository page and install that file instead. `apt` resolves the
dependencies; `dpkg -i` does not.

The known-good 1.0.81 build 2, `dist/panostitch_1.0.81_build2_all.deb`, is kept in the
repository as a fallback and installs in the same way; `1.0.49` is pinned
alongside it as the long-standing return point.

## What the package installs

| path | purpose |
|---|---|
| `/usr/lib/panostitch` | the Python package |
| `/usr/bin/panostitch` | launcher |
| `/usr/share/applications/panostitch.desktop` | menu and dock entry |
| `/usr/share/applications/panostitch-desktop.desktop` | desktop-window menu entry |
| `/usr/share/icons/hicolor/512x512/apps/panostitch.png` | icon |
| `/usr/share/man/man1/panostitch.1.gz` | man page |

Dependencies are declared: `python3` (3.10 or newer), `python3-numpy`,
`python3-opencv` and `python3-matplotlib`. The desktop window also needs
`python3-pyqt6` and `python3-pyqt6.qtwebengine`; the browser mode does not.
On a machine with a minimal Python, install these first:

```sh
sudo apt install python3 python3-numpy python3-opencv python3-matplotlib
```

## Running it

Start it from the application menu, or run `panostitch` in a terminal. It
opens in your browser. To use the same interface in a desktop window, run
`panostitch desktop` or choose the Panostitch desktop menu entry.

The app listens on port 8765 by default. If that port is taken it moves to the
next free one and prints which, and starting it again while it is running
reuses the existing instance rather than opening a second server. Use
`panostitch --port 9000` to choose a port yourself, or `--allow-multiple` to
run a second instance deliberately.

State, including sessions and masks, lives under `~/.local/state/panostitch`.
Removing that directory resets the application.

## Uninstalling

```sh
sudo apt remove panostitch
```

## Building the package yourself

```sh
./packaging/build-deb.sh      # writes dist/panostitch_<version>_all.deb
```

The build needs `dpkg-deb`; `lintian` is used for the checks in the release
script when it is installed.
