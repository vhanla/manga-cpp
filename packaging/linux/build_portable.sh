#!/usr/bin/env bash
# Build the portable Linux tarball:
#   dist/manga-colorizer-<version>-linux-x64.tar.gz
#
# The bundle carries both binaries, the GLFW/image-codec runtime libraries and
# the default weights. The NVIDIA driver, CUDA/cuDNN runtime, OpenGL and X11
# come from the host distribution. Extract it anywhere and run:
#   manga-colorizer-<version>-linux-x64/bin/manga_gui
#   manga-colorizer-<version>-linux-x64/bin/manga_colorizer --help
#
#   packaging/linux/build_portable.sh [version]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$(dirname "$0")/common.sh"
VERSION="$(manga_version "$ROOT" "${1:-}")"
manga_check_release_metadata "$ROOT" "$VERSION"
manga_ensure_tools "$ROOT"

DIST="${DIST:-$ROOT/dist}"
PKG="manga-colorizer-$VERSION-linux-x64"
STAGE="$DIST/$PKG"
WORK="$(mktemp -d "$ROOT/.cache/pkg-portable.XXXXXX")"
trap 'rm -rf "$WORK" "$STAGE"' EXIT

mkdir -p "$DIST"
rm -rf "$STAGE"
mkdir -p "$STAGE"
echo "==> staging $PKG"
manga_stage_payload "$ROOT" "$STAGE" "$VERSION" "$WORK"
install -m 0644 "$ROOT/README.md" "$STAGE/README.md"
install -m 0644 "$ROOT/CHANGELOG.md" "$STAGE/CHANGELOG.md"

echo "==> compressing (this includes the CUDA runtime)"
tar -C "$DIST" -czf "$DIST/$PKG.tar.gz" "$PKG"
rm -rf "$STAGE"
echo "==> $DIST/$PKG.tar.gz ($(du -h "$DIST/$PKG.tar.gz" | cut -f1))"
