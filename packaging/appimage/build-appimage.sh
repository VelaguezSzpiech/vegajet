#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
#
# Recipe: package an existing build tree as a VegaJet AppImage (VJ-217).
# Not run by CI: it downloads linuxdeploy/appimagetool and needs a built binary.
#
#   release/linux/make-bundle.sh --out /tmp/vj-bundle --gpu-build     # or build/ yourself
#   packaging/appimage/build-appimage.sh --build-dir build --out dist
#   ./dist/vegajet-<version>-<arch>.AppImage --appimage-extract-and-run
#
# On a host without FUSE use --appimage-extract-and-run, or run the same
# AppDir through `appimagetool --appimage-extract-and-run`.
#
# Stable diagnostic names: E_USAGE, E_BUILD, E_MISSING, E_DOWNLOAD, E_DEPLOY, E_ASSEMBLE, E_CHECK.
set -euo pipefail

PROG=vegajet-appimage
repo=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
linuxdeploy_url=${LINUXDEPLOY_URL:-https://github.com/linuxdeploy/linuxdeploy/releases/download/continuous/linuxdeploy-x86_64.AppImage}
appimagetool_url=${APPIMAGETOOL_URL:-https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage}
version=$(sed -n 's/^project(VegaJet VERSION \([0-9.]*\).*/\1/p' "$repo/CMakeLists.txt" | head -n 1)
arch=${VJ_APPIMAGE_ARCH:-$(uname -m)}

die() { local name=$1 rc=$2; shift 2; printf '%s: %s: %s\n' "$PROG" "$name" "$*" >&2; exit "$rc"; }

usage() {
    cat <<'EOF'
usage: build-appimage.sh --build-dir DIR [--out DIR] [--no-download]
  --build-dir DIR   CMake build directory containing vegajet (and hsaco/)
  --out DIR         output directory (default: dist/)
  --no-download     use linuxdeploy/appimagetool already on PATH (offline hosts)
EOF
}

build_dir=
out=dist
download=1
while [ $# -gt 0 ]; do
    case $1 in
        --build-dir) [ $# -ge 2 ] || die E_USAGE 2 "--build-dir needs a directory"; build_dir=$2; shift 2 ;;
        --out) [ $# -ge 2 ] || die E_USAGE 2 "--out needs a directory"; out=$2; shift 2 ;;
        --no-download) download=0; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die E_USAGE 2 "unknown argument: $1" ;;
    esac
done
[ -n "$build_dir" ] || { usage >&2; die E_USAGE 2 "--build-dir is required"; }
[ -x "$build_dir/vegajet" ] || die E_BUILD 1 "no vegajet binary in $build_dir (build it first)"
[ -f "$repo/packaging/appimage/vegajet.desktop" ] || die E_MISSING 1 "missing vegajet.desktop"
[ -f "$repo/packaging/appimage/vegajet.svg" ] || die E_MISSING 1 "missing vegajet.svg"

work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$out"

tool() {
    local name=$1 url=$2
    if [ "$download" = 0 ]; then
        command -v "$name" >/dev/null || die E_DOWNLOAD 1 "$name not on PATH (--no-download)"
        printf '%s\n' "$name"
        return
    fi
    if [ ! -x "$work/$name" ]; then
        curl -fL --retry 3 -o "$work/$name" "$url" || die E_DOWNLOAD 1 "cannot fetch $name"
        chmod +x "$work/$name"
    fi
    printf '%s\n' "$work/$name"
}
linuxdeploy=$(tool linuxdeploy "$linuxdeploy_url")
appimagetool=$(tool appimagetool "$appimagetool_url")

# Stage an AppDir by hand: linuxdeploy only has to add the Qt/GTK-independent payload.
appdir=$work/VegaJet.AppDir
mkdir -p "$appdir/usr/bin" "$appdir/usr/share/applications" "$appdir/usr/share/icons/hicolor/scalable/apps"
install -m 755 "$build_dir/vegajet" "$appdir/usr/bin/vegajet"
install -m 644 "$repo/packaging/appimage/vegajet.desktop" "$appdir/vegajet.desktop"
install -m 644 "$repo/packaging/appimage/vegajet.desktop" "$appdir/usr/share/applications/vegajet.desktop"
install -m 644 "$repo/packaging/appimage/vegajet.svg" "$appdir/vegajet.svg"
install -m 644 "$repo/packaging/appimage/vegajet.svg" "$appdir/usr/share/icons/hicolor/scalable/apps/vegajet.svg"

# Code objects travel with their manifest; the launcher verifies it before the first launch.
if [ -d "$build_dir/hsaco" ]; then
    mkdir -p "$appdir/usr/share/vegajet/hsaco"
    find "$build_dir/hsaco" -maxdepth 1 -name '*.hsaco' -exec install -m 644 {} "$appdir/usr/share/vegajet/hsaco/" \;
    python3 "$repo/tools/hsaco_manifest.py" --root "$appdir/usr/share/vegajet/hsaco" \
        || die E_ASSEMBLE 1 "cannot write the .hsaco manifest"
fi

# linuxdeploy resolves shared-library dependencies; its own AppImage needs FUSE or the
# extract-and-run fallback below.
"$linuxdeploy" --appimage-extract-and-run --appdir "$appdir" \
    --executable "$appdir/usr/bin/vegajet" \
    --desktop-file "$appdir/vegajet.desktop" \
    --icon-file "$appdir/vegajet.svg" \
    || die E_DEPLOY 1 "linuxdeploy failed"

ARCH="$arch" VERSION="$version" APPIMAGE_EXTRACT_AND_RUN=1 \
    "$appimagetool" --appimage-extract-and-run "$appdir" \
    "$out/vegajet-$version-$arch.AppImage" \
    || die E_ASSEMBLE 1 "appimagetool failed"

# Smoke: the packaged binary must answer --version from inside the image.
"$out/vegajet-$version-$arch.AppImage" --appimage-extract-and-run --version \
    || die E_CHECK 1 "AppImage did not start (use --appimage-extract-and-run on FUSE-less hosts)"
echo "$PROG: wrote $out/vegajet-$version-$arch.AppImage"
