#!/usr/bin/env bash
# Build a Debian package:
#   dist/manga-colorizer_<version>_amd64.deb
#
# Built with ar/tar directly so the script also runs on non-Debian hosts
# (this project's development machine is Arch-based). The package installs
# the payload under /usr/lib/manga-colorizer and exposes the binaries through
# /usr/bin symlinks; the image/archive codecs are bundled, while the NVIDIA
# driver, CUDA/cuDNN runtime, OpenGL and X11 come from the distribution.
#
#   packaging/linux/build_deb.sh [version]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$(dirname "$0")/common.sh"
VERSION="$(manga_version "$ROOT" "${1:-}")"
manga_check_release_metadata "$ROOT" "$VERSION"
manga_ensure_tools "$ROOT"

DIST="${DIST:-$ROOT/dist}"
ARCH="${ARCH:-amd64}"
PKG="manga-colorizer_${VERSION}_${ARCH}"
WORK="$(mktemp -d "$ROOT/.cache/pkg-deb.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
STAGE="$WORK/root"
PREFIX="$STAGE/usr/lib/manga-colorizer"

mkdir -p "$DIST" \
         "$STAGE/DEBIAN" \
         "$STAGE/usr/bin" \
         "$STAGE/usr/share/applications" \
         "$STAGE/usr/share/icons/hicolor/256x256/apps" \
         "$STAGE/usr/share/icons/hicolor/scalable/apps" \
         "$STAGE/usr/share/metainfo" \
         "$STAGE/usr/share/doc/manga-colorizer"

echo "==> staging $PKG"
manga_stage_payload "$ROOT" "$PREFIX" "$VERSION" "$WORK"
install -m 0644 "$ROOT/README.md" "$STAGE/usr/share/doc/manga-colorizer/README.md"
install -m 0644 "$ROOT/CHANGELOG.md" "$STAGE/usr/share/doc/manga-colorizer/CHANGELOG.md"
install -m 0644 "$ROOT/packaging/linux/io.github.vhanla.mangacolorizer.desktop" \
    "$STAGE/usr/share/applications/io.github.vhanla.mangacolorizer.desktop"
install -m 0644 "$ROOT/packaging/linux/io.github.vhanla.mangacolorizer.appdata.xml" \
    "$STAGE/usr/share/metainfo/io.github.vhanla.mangacolorizer.appdata.xml"
install -m 0644 "$ROOT/packaging/icons/mangacolorizer.png" \
    "$STAGE/usr/share/icons/hicolor/256x256/apps/mangacolorizer.png"
install -m 0644 "$ROOT/packaging/icons/mangacolorizer.svg" \
    "$STAGE/usr/share/icons/hicolor/scalable/apps/mangacolorizer.svg"

ln -s ../lib/manga-colorizer/bin/manga_gui "$STAGE/usr/bin/manga_gui"
ln -s ../lib/manga-colorizer/bin/manga_colorizer "$STAGE/usr/bin/manga_colorizer"
ln -s manga_gui "$STAGE/usr/bin/manga-colorizer"

SIZE="$(du -sk "$STAGE" | cut -f1)"
cat > "$STAGE/DEBIAN/control" <<CTRL
Package: manga-colorizer
Version: ${VERSION}
Section: graphics
Priority: optional
Architecture: ${ARCH}
Maintainer: vhanla <vhanla@users.noreply.github.com>
Homepage: https://github.com/vhanla/manga-cpp
Depends: libc6, libstdc++6, libgcc-s1, libgl1, libx11-6, libxcb1
Recommends: libcuda1 | nvidia-driver
Installed-Size: ${SIZE}
Description: Native CUDA manga colorizer with a desktop GUI
 Colorize black-and-white manga pages from a few colour hints using a
 native C++20/CUDA implementation of the manga-colorization-v2 network.
 The package bundles the image codecs, GLFW and the default weights; the
 NVIDIA driver, CUDA 13 runtime, cuDNN 9, OpenGL and X11 are provided by
 the host distribution (the same requirements as a source build).
CTRL

# md5sums of every installed file (not the DEBIAN control data).
(cd "$STAGE" && find usr -type f -print0 | sort -z | xargs -0 md5sum > DEBIAN/md5sums)
# Keep the packaged symlinks and permissions intact in the data archive.
(cd "$STAGE" && tar --owner=0 --group=0 --numeric-owner \
    --exclude=./DEBIAN -cJf "$WORK/data.tar.xz" .)
(cd "$STAGE/DEBIAN" && tar --owner=0 --group=0 --numeric-owner \
    -czf "$WORK/control.tar.gz" ./control ./md5sums)
printf '2.0\n' > "$WORK/debian-binary"
rm -f "$DIST/${PKG}.deb"
(cd "$WORK" && ar rcs "$DIST/${PKG}.deb" debian-binary control.tar.gz data.tar.xz)
echo "==> $DIST/${PKG}.deb ($(du -h "$DIST/${PKG}.deb" | cut -f1))"
