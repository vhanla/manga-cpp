#!/usr/bin/env bash
# Shared helpers for the Linux distribution packages.
# Sourced by build_portable.sh, build_deb.sh, build_appimage.sh and build_all.sh.
# All versioned artifacts derive their name from ../../VERSION (or an override).

manga_root() {
    local here
    here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    (cd "$here/../.." && pwd)
}

manga_version() {
    local root="$1" override="${2:-}" version
    if [[ -n "$override" ]]; then
        version="$override"
    else
        version="$(tr -d '[:space:]' < "$root/VERSION")"
    fi
    if [[ ! "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
        echo "error: invalid version '$version' (expected MAJOR.MINOR.PATCH)" >&2
        return 1
    fi
    printf '%s\n' "$version"
}

manga_check_release_metadata() {
    local root="$1" version="$2"
    if ! grep -q "^## \[$version\]" "$root/CHANGELOG.md"; then
        echo "error: CHANGELOG.md has no '## [$version]' section" >&2
        return 1
    fi
    if ! grep -q "<release version=\"$version\"" \
        "$root/packaging/linux/io.github.vhanla.mangacolorizer.appdata.xml"; then
        echo "error: AppStream metadata has no release $version" >&2
        return 1
    fi
}

manga_ensure_tools() {
    local root="$1"
    TOOLS="${TOOLS:-$root/.cache/appimage-tools}"
    mkdir -p "$TOOLS"
    local name url out
    for pair in \
        "linuxdeploy|https://github.com/linuxdeploy/linuxdeploy/releases/download/continuous/linuxdeploy-x86_64.AppImage" \
        "appimagetool|https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage"; do
        name="${pair%%|*}"
        url="${pair#*|}"
        out="$TOOLS/$name"
        if [[ ! -x "$out" ]]; then
            echo "==> fetching $name" >&2
            curl -L --fail --retry 3 -o "$out" "$url"
            chmod +x "$out"
        fi
    done
    if [[ ! -x "$TOOLS/patchelf" ]]; then
        if command -v patchelf >/dev/null 2>&1; then
            ln -sf "$(command -v patchelf)" "$TOOLS/patchelf"
        else
            # linuxdeploy's AppImage bundles a static patchelf; use that so the
            # packages can be built on hosts without the package installed.
            local extract
            extract="$(mktemp -d "$root/.cache/ld-extract.XXXXXX")"
            (cd "$extract" && "$TOOLS/linuxdeploy" --appimage-extract >/dev/null 2>&1)
            if [[ ! -x "$extract/squashfs-root/usr/bin/patchelf" ]]; then
                rm -rf "$extract"
                echo "error: could not obtain patchelf (install it or fetch linuxdeploy)" >&2
                return 1
            fi
            install -m 0755 "$extract/squashfs-root/usr/bin/patchelf" "$TOOLS/patchelf"
            rm -rf "$extract"
        fi
    fi
    export PATH="$TOOLS:$PATH"
    export APPIMAGE_EXTRACT_AND_RUN=1
}

# Populate <prefix>/lib with the non-CUDA runtime libraries needed by the
# binaries (GLFW, image/archive codecs and their dependencies). The NVIDIA
# driver, the CUDA/cuDNN runtime, OpenGL and X11 stay on the host, matching
# the project's documented requirements and avoiding ~1.5 GB of duplicated
# CUDA libraries in every package. RPATHs are rewritten for the layout:
#   <prefix>/bin/<exe>  ->  $ORIGIN/../lib
#   <prefix>/lib/*.so   ->  $ORIGIN
manga_stage_runtime() {
    local root="$1" prefix="$2" work="$3"
    local appdir="$work/lib-appdir"
    rm -rf "$appdir"
    mkdir -p "$appdir/usr/bin" "$appdir/usr/share/applications" \
             "$appdir/usr/share/icons/hicolor/256x256/apps"
    install -m 0755 "$root/build/manga_gui" "$appdir/usr/bin/manga_gui"
    install -m 0755 "$root/build/manga_colorizer" "$appdir/usr/bin/manga_colorizer"
    install -m 0644 "$root/packaging/linux/io.github.vhanla.mangacolorizer.desktop" \
        "$appdir/usr/share/applications/io.github.vhanla.mangacolorizer.desktop"
    install -m 0644 "$root/packaging/icons/mangacolorizer.png" \
        "$appdir/usr/share/icons/hicolor/256x256/apps/mangacolorizer.png"

    (cd "$work" && APPIMAGE_EXTRACT_AND_RUN=1 "$TOOLS/linuxdeploy" \
        --appdir "$appdir" \
        --executable "$appdir/usr/bin/manga_gui" \
        --executable "$appdir/usr/bin/manga_colorizer" \
        --desktop-file "$appdir/usr/share/applications/io.github.vhanla.mangacolorizer.desktop" \
        --icon-file "$appdir/usr/share/icons/hicolor/256x256/apps/mangacolorizer.png" \
        >/dev/null)

    mkdir -p "$prefix/lib"
    if [[ -d "$appdir/usr/lib" ]]; then
        cp -a "$appdir/usr/lib/." "$prefix/lib/"
    fi
    # The driver must match the installed NVIDIA module; CUDA/cuDNN, GL and
    # X11 belong to the host distribution. linuxdeploy normally excludes the
    # latter two, but be explicit about the whole set.
    rm -f "$prefix/lib/libcuda.so"* "$prefix/lib/libnvidia"* \
          "$prefix/lib/libcudart.so"* "$prefix/lib/libcublas.so"* \
          "$prefix/lib/libcublasLt.so"* "$prefix/lib/libcudnn"* \
          "$prefix/lib/libGL.so"* "$prefix/lib/libEGL.so"* \
          "$prefix/lib/libGLX.so"* "$prefix/lib/libGLdispatch.so"* \
          "$prefix/lib/libOpenGL.so"* "$prefix/lib/libX11.so"* \
          "$prefix/lib/libxcb.so"*

    local exe lib
    for exe in "$prefix/bin/manga_gui" "$prefix/bin/manga_colorizer"; do
        "$TOOLS/patchelf" --set-rpath '$ORIGIN/../lib' "$exe"
    done
    while IFS= read -r -d '' lib; do
        [[ -L "$lib" ]] && continue
        if file -b "$lib" 2>/dev/null | grep -q '^ELF'; then
            "$TOOLS/patchelf" --set-rpath '$ORIGIN' "$lib"
        fi
    done < <(find "$prefix/lib" -maxdepth 1 \( -type f -o -type l \) -print0)
}

# Canonical payload shared by all three packages:
#   <prefix>/bin/{manga_gui,manga_colorizer}
#   <prefix>/lib/*.so*    (bundled runtime, no driver/GL/X11)
#   <prefix>/weights/weights_fp16.bin (+ shipped cuDNN cache when present)
#   <prefix>/VERSION
manga_stage_payload() {
    local root="$1" prefix="$2" version="$3" work="$4"
    mkdir -p "$prefix/bin" "$prefix/weights"
    install -m 0755 "$root/build/manga_gui" "$prefix/bin/manga_gui"
    install -m 0755 "$root/build/manga_colorizer" "$prefix/bin/manga_colorizer"
    if [[ ! -f "$root/weights/weights_fp16.bin" ]]; then
        echo "error: weights/weights_fp16.bin is missing" >&2
        return 1
    fi
    install -m 0644 "$root/weights/weights_fp16.bin" "$prefix/weights/weights_fp16.bin"
    if [[ -f "$root/weights/cudnn_algo_cache.bin" ]]; then
        install -m 0644 "$root/weights/cudnn_algo_cache.bin" \
            "$prefix/weights/cudnn_algo_cache.bin"
    fi
    printf '%s\n' "$version" > "$prefix/VERSION"
    manga_stage_runtime "$root" "$prefix" "$work"
}
