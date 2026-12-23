#!/bin/sh
# Build a Debian package of Panostitch.
#
#   packaging/build-deb.sh [output-directory]
#
# The package installs the Python package under /usr/lib/panostitch, a small
# launcher in /usr/bin and the usual desktop entry and icon, and depends on
# the distribution's python3 packages rather than shipping its own interpreter.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
VERSION=${PANOSTITCH_VERSION:-$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$ROOT/panostitch/__init__.py")}
OUT=${1:-$ROOT/dist}
NAME=panostitch
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT

PKG="$STAGE/${NAME}_${VERSION}_all"
mkdir -p "$PKG/DEBIAN" \
         "$PKG/usr/lib/panostitch" \
         "$PKG/usr/bin" \
         "$PKG/usr/share/applications" \
         "$PKG/usr/share/icons/hicolor/512x512/apps" \
         "$PKG/usr/share/doc/$NAME"


# Ship the same application files as the Python wheel. A developer's local
# caches, test pictures or editor backups must never be included in the package.
APP="$PKG/usr/lib/panostitch/panostitch"
mkdir -p "$APP/services" "$APP/web"
cp "$ROOT"/panostitch/*.py "$APP/"
cp "$ROOT"/panostitch/services/*.py "$APP/services/"
for ext in html css js svg png; do
  for asset in "$ROOT"/panostitch/web/*."$ext"; do
    if [ -f "$asset" ]; then cp "$asset" "$APP/web/"; fi
  done
done

cp "$ROOT/assets/panostitch.png" "$PKG/usr/share/icons/hicolor/512x512/apps/$NAME.png"

cat > "$PKG/usr/bin/$NAME" <<'WRAPPER'
#!/bin/sh
# Open the Qt desktop window by default. Pass an explicit subcommand through,
# and keep the server options on the browser entry point.
export PYTHONPATH="/usr/lib/panostitch${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONSAFEPATH=1
case "${1:-}" in
  generate|stitch|benchmark|gui|desktop)
    exec /usr/bin/python3 -m panostitch "$@"
    ;;
  --host|--port|--path|--no-browser|--allow-multiple|--host=*|--port=*|--path=*)
    exec /usr/bin/python3 -m panostitch gui "$@"
    ;;
  *)
    exec /usr/bin/python3 -m panostitch desktop "$@"
    ;;
esac
WRAPPER
chmod 0755 "$PKG/usr/bin/$NAME"

cat > "$PKG/usr/share/applications/$NAME.desktop" <<'DESKTOP'
[Desktop Entry]
Type=Application
Name=Panostitch
Comment=Stitch fisheye frames into a 360 panorama in Panostitch's own window
Exec=/usr/bin/panostitch
Icon=panostitch
Terminal=false
StartupNotify=true
Categories=Graphics;Photography;
DESKTOP
chmod 0644 "$PKG/usr/share/applications/$NAME.desktop"

cat > "$PKG/usr/share/applications/$NAME-browser.desktop" <<'DESKTOP2'
[Desktop Entry]
Type=Application
Name=Panostitch (browser)
Comment=Stitch fisheye frames into a 360 panorama in the browser
Exec=/usr/bin/panostitch gui
Icon=panostitch
Terminal=false
StartupNotify=true
Categories=Graphics;Photography;
DESKTOP2
chmod 0644 "$PKG/usr/share/applications/$NAME-browser.desktop"

# Earlier packages installed the Python modules under a directory named after
# the program's former name.  Remove it, or an upgrade leaves two copies on
# disk and a stale one can shadow the new package.
cat > "$PKG/DEBIAN/postinst" <<'POSTINST'
#!/bin/sh
set -e
rm -rf /usr/lib/panostitch/panostitch2
exit 0
POSTINST
chmod 0755 "$PKG/DEBIAN/postinst"

cp "$ROOT/LICENSE" "$PKG/usr/share/doc/$NAME/copyright"
gzip -9n -c "$ROOT/README.md" > "$PKG/usr/share/doc/$NAME/README.md.gz"
for doc in EDITING nadir-workflow INSTALL; do
  gzip -9n -c "$ROOT/docs/$doc.md" > "$PKG/usr/share/doc/$NAME/$doc.md.gz"
done

SIZE=$(du -sk "$PKG/usr" | cut -f1)
cat > "$PKG/DEBIAN/control" <<CONTROL
Package: $NAME
Version: $VERSION
Section: graphics
Priority: optional
Architecture: all
Installed-Size: $SIZE
Depends: python3 (>= 3.10), python3-numpy, python3-opencv, python3-matplotlib, python3-pyqt6, python3-pyqt6.qtwebengine
Maintainer: Panostitch <panostitch@users.noreply.github.com>
Recommends: python3-scipy, python3-tk
Description: 360 degree panorama stitcher for fisheye captures
 Aligns circular fisheye frames of a panohead capture, solves every camera
 against the rig, blends them into an exact 2:1 equirectangular panorama and
 provides masking, a stitch map, a built-in 360 view and an external-editor
 patch workflow.
CONTROL

{
  echo "$NAME ($VERSION) unstable; urgency=medium"
  echo
  if git -C "$ROOT" rev-parse --git-dir >/dev/null 2>&1; then
    # Debian policy wants changelog lines at 80 columns or less, and commit
    # subjects are written for humans rather than for policy.  Wrap them.
    git -C "$ROOT" log -12 --pretty='%s' | awk '
      {
        line = "   * " $0
        while (length(line) > 78) {
          cut = 0
          for (i = 79; i > 0; i--) if (substr(line, i, 1) == " ") { cut = i; break }
          if (cut == 0) break
          print substr(line, 1, cut - 1)
          line = "     " substr(line, cut + 1)
        }
        print line
      }'
  else
    echo "   * Install the Panostitch photography workspace and command-line tools."
  fi
  echo
  if [ -n "${SOURCE_DATE_EPOCH:-}" ]; then
    stamp=$(date -u -R -d "@$SOURCE_DATE_EPOCH")
  else
    stamp=$(date -R)
  fi
  echo " -- Panostitch <panostitch@users.noreply.github.com>  $stamp"
} | gzip -9n > "$PKG/usr/share/doc/$NAME/changelog.gz"

mkdir -p "$PKG/usr/share/man/man1"
cat > "$PKG/usr/share/man/man1/$NAME.1" <<'MANPAGE'
.TH PANOSTITCH 1 "2026" "panostitch" "User Commands"
.SH NAME
panostitch \- stitch fisheye frames into a 360 panorama
.SH SYNOPSIS
.B panostitch
.RI [ options ]
.SH DESCRIPTION
Starts a local web interface on 127.0.0.1, opens it in the default browser and
stitches a set of circular fisheye frames into an equirectangular panorama.
Load a folder of frames, confirm the capture layout, align, then inspect the
result in the built-in 360 view before saving a 2:1 equirectangular image.
.SH OPTIONS
.TP
.B \-\-host ADDRESS
Address to bind (default 127.0.0.1).
.TP
.B \-\-port PORT
Port to listen on (default 8765).
.TP
.B \-\-no-browser
Do not open a browser window.
.TP
.B \-\-path DIRECTORY
Load the source photographs in DIRECTORY at startup.
.TP
.B desktop
Open the workspace in a Qt WebEngine window.
.TP
.B stitch, generate, benchmark
Command-line tools. Run each with \-\-help for its options.
.SH FILES
.I ~/.local/state/panostitch
holds sessions, masks and the timing history.
.SH ENVIRONMENT
.B PANOSTITCH_STATE_DIR
overrides the local state directory. Set it to a separate writable directory
for a trial session.
.SH AUTHOR
Panostitch contributors.
MANPAGE

# a Debian package has 0755 directories, 0644 data files and one executable
gzip -9n "$PKG/usr/share/man/man1/$NAME.1"
(cd "$PKG" && find usr -type f -print0 | LC_ALL=C sort -z | xargs -0 md5sum > DEBIAN/md5sums)
find "$PKG" -type d -exec chmod 0755 {} +
find "$PKG" -type f -exec chmod 0644 {} +
chmod 0755 "$PKG/usr/bin/$NAME"
# The sweep above makes every file 0644; maintainer scripts have to stay
# executable or dpkg-deb refuses to build the package.
[ -f "$PKG/DEBIAN/postinst" ] && chmod 0755 "$PKG/DEBIAN/postinst"

mkdir -p "$OUT"
dpkg-deb --root-owner-group --build "$PKG" "$OUT/${NAME}_${VERSION}_all.deb" >/dev/null

# The repository carries the current release and the one before it, so a bad
# build can be undone with a single install.  Anything older is removed here
# rather than left to be tidied up later: a rule that depends on someone
# remembering it is not a rule.  Read line by line: the checkout path contains
# a space, so word splitting on ls output would be a bug.
# A "pinned fallback" may also be named in $OUT/.fallback: a version that is
# known good and stays available even when it is no longer the previous
# release.  Everything else older than the newest two is removed.
PINNED=""
[ -f "$OUT/.fallback" ] && PINNED=$(tr -d '\r\n' < "$OUT/.fallback")
ls -1 "$OUT"/${NAME}_*_all.deb 2>/dev/null | sort -V | head -n -2 \
    | while IFS= read -r stale; do
        case "$(basename "$stale")" in
            *"_${PINNED}_"*) continue ;;
        esac
        echo "Removed old package: $(basename "$stale") (the last two are kept, plus any pinned fallback)"
        rm -f "$stale"
      done

echo "$OUT/${NAME}_${VERSION}_all.deb"
