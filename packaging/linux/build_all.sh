#!/usr/bin/env bash
# Build every Linux distribution artifact for one version:
#   dist/manga-colorizer-<version>-linux-x64.tar.gz
#   dist/manga-colorizer_<version>_amd64.deb
#   dist/manga-colorizer-<version>-x86_64.AppImage
#   dist/SHA256SUMS
#
#   packaging/linux/build_all.sh [version]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$(dirname "$0")/common.sh"
VERSION="$(manga_version "$ROOT" "${1:-}")"
manga_check_release_metadata "$ROOT" "$VERSION"
DIST="${DIST:-$ROOT/dist}"
mkdir -p "$DIST"

if command -v desktop-file-validate >/dev/null 2>&1; then
    desktop-file-validate \
        "$ROOT/packaging/linux/io.github.vhanla.mangacolorizer.desktop"
fi
if command -v appstreamcli >/dev/null 2>&1; then
    appstreamcli validate --pedantic \
        "$ROOT/packaging/linux/io.github.vhanla.mangacolorizer.appdata.xml"
fi

"$ROOT/packaging/linux/build_portable.sh" "$VERSION"
"$ROOT/packaging/linux/build_deb.sh" "$VERSION"
"$ROOT/packaging/linux/build_appimage.sh" "$VERSION"

echo "==> checksums"
(cd "$DIST" && sha256sum \
    "manga-colorizer-${VERSION}-linux-x64.tar.gz" \
    "manga-colorizer_${VERSION}_amd64.deb" \
    "manga-colorizer-${VERSION}-x86_64.AppImage" > SHA256SUMS)
cat "$DIST/SHA256SUMS"
