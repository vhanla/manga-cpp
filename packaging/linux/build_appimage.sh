#!/usr/bin/env bash
# Build a portable AppImage:
#   dist/manga-colorizer-<version>-x86_64.AppImage
#
# The AppDir uses the same payload layout as the tarball and .deb. The
# image/archive codecs and GLFW are bundled; the NVIDIA driver, CUDA/cuDNN
# runtime, OpenGL and X11 are taken from the host distribution (the driver
# must match the installed kernel module). Run with --version or --help just
# like the GUI; use --cli to reach the command-line colorizer through AppRun.
#
#   packaging/linux/build_appimage.sh [version]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$(dirname "$0")/common.sh"
VERSION="$(manga_version "$ROOT" "${1:-}")"
manga_check_release_metadata "$ROOT" "$VERSION"
manga_ensure_tools "$ROOT"

DIST="${DIST:-$ROOT/dist}"
ARCH="${ARCH:-x86_64}"
WORK="$(mktemp -d "$ROOT/.cache/pkg-appimage.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
APPDIR="$WORK/AppDir"
PREFIX="$APPDIR/usr/lib/manga-colorizer"

mkdir -p "$DIST" "$APPDIR/usr/bin" "$APPDIR/usr/share/applications" \
         "$APPDIR/usr/share/icons/hicolor/256x256/apps" \
         "$APPDIR/usr/share/icons/hicolor/scalable/apps" \
         "$APPDIR/usr/share/metainfo"

echo "==> staging AppDir"
manga_stage_payload "$ROOT" "$PREFIX" "$VERSION" "$WORK"
mkdir -p "$PREFIX/share/doc"
install -m 0644 "$ROOT/README.md" "$PREFIX/share/doc/README.md"
install -m 0644 "$ROOT/CHANGELOG.md" "$PREFIX/share/doc/CHANGELOG.md"

ln -s ../lib/manga-colorizer/bin/manga_gui "$APPDIR/usr/bin/manga_gui"
ln -s ../lib/manga-colorizer/bin/manga_colorizer "$APPDIR/usr/bin/manga_colorizer"
ln -s manga_gui "$APPDIR/usr/bin/manga-colorizer"
install -m 0644 "$ROOT/packaging/linux/io.github.vhanla.mangacolorizer.desktop" \
    "$APPDIR/usr/share/applications/io.github.vhanla.mangacolorizer.desktop"
install -m 0644 "$ROOT/packaging/linux/io.github.vhanla.mangacolorizer.appdata.xml" \
    "$APPDIR/usr/share/metainfo/io.github.vhanla.mangacolorizer.appdata.xml"
install -m 0644 "$ROOT/packaging/icons/mangacolorizer.png" \
    "$APPDIR/usr/share/icons/hicolor/256x256/apps/mangacolorizer.png"
install -m 0644 "$ROOT/packaging/icons/mangacolorizer.svg" \
    "$APPDIR/usr/share/icons/hicolor/scalable/apps/mangacolorizer.svg"
install -m 0644 "$ROOT/packaging/icons/mangacolorizer.png" "$APPDIR/mangacolorizer.png"
ln -sf mangacolorizer.png "$APPDIR/.DirIcon"
ln -sf usr/share/applications/io.github.vhanla.mangacolorizer.desktop \
    "$APPDIR/io.github.vhanla.mangacolorizer.desktop"
# AppStream: appimagetool looks next to the desktop file; keep a root copy too.
install -m 0644 "$ROOT/packaging/linux/io.github.vhanla.mangacolorizer.appdata.xml" \
    "$APPDIR/io.github.vhanla.mangacolorizer.appdata.xml"

cat > "$APPDIR/AppRun" <<'APPRUN'
#!/bin/sh
HERE="${APPDIR:-$(dirname "$(readlink -f "$0")")}"
if [ "${1:-}" = "--cli" ]; then
    shift
    exec "$HERE/usr/lib/manga-colorizer/bin/manga_colorizer" "$@"
fi
exec "$HERE/usr/lib/manga-colorizer/bin/manga_gui" "$@"
APPRUN
chmod +x "$APPDIR/AppRun"

if ! file "$APPDIR/usr/lib/manga-colorizer/bin/manga_gui" | grep -q ELF; then
    echo "error: AppDir payload is not an ELF binary" >&2
    exit 1
fi

OUT="$DIST/manga-colorizer-${VERSION}-${ARCH}.AppImage"
rm -f "$OUT"
ARCH="$ARCH" APPIMAGE_EXTRACT_AND_RUN=1 "$TOOLS/appimagetool" "$APPDIR" "$OUT"
echo "==> $OUT ($(du -h "$OUT" | cut -f1))"
