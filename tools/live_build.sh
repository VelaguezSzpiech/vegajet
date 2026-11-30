#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
#
# tools/live_build.sh -- VJ-308 build wrapper around the mkosi recipe in live/.
#
# It does three things and nothing else:
#   1. preflight: mkosi present, root, a Debian bootstrap tool, a CPack DEB
#   2. stage that DEB where mkosi.postinst.chroot expects it (live/stage/)
#   3. `mkosi build` into live/out/ (git-ignored) and print the SHA-256 of the image
#
# It never installs anything system-wide, never touches a disk device and never
# runs the image: flashing is a separate, documented `dd` step in live/README.md.
#
#   tools/live_build.sh --deb build/vegajet-0.2.0-x86_64.deb
#   tools/live_build.sh --dry-run            # print the exact commands only
#
# The DEB comes from the CPack build (see cmake/lanes/packaging.cmake):
#   cmake -S . -B build -G Ninja -DVEGAJET_CPU_ONLY=OFF && cmake --build build
#   cpack --config build/CPackConfig.cmake -G DEB

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LIVE="$ROOT/live"
OUT="${VJ_LIVE_OUT:-$LIVE/out}"
STAGE="$LIVE/stage"
DEB=""
DRY_RUN=0

usage() {
    sed -n '3,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
    case "$1" in
        --deb)       DEB="${2:?--deb needs a path}"; shift 2 ;;
        --out-dir)   OUT="${2:?--out-dir needs a path}"; shift 2 ;;
        --dry-run)   DRY_RUN=1; shift ;;
        -h|--help)   usage; exit 0 ;;
        *)           echo "live_build: unknown argument '$1' (try --help)" >&2; exit 2 ;;
    esac
done

# ---- preflight ----------------------------------------------------------------------------------
# --dry-run prints the commands and touches nothing, so it needs no mkosi/root:
# its whole point is to explain the build on a machine that cannot run it.
if [ "$DRY_RUN" -eq 0 ] && ! command -v mkosi >/dev/null 2>&1; then
    cat >&2 <<'EOF'
live_build: mkosi is not installed, so no image can be built here.
  Install it (mkosi >= 25) plus a Debian bootstrap tool and rerun:
      apt install mkosi mmdebstrap        # or: pipx install mkosi
  Exact build command, no wrapper:
      mkosi --directory live --output-dir live/out build
  The recipe is validated on CPU without mkosi by the lane test:
      python3 -m unittest discover -s tests/python -p 'test_live_config*.py' -v
EOF
    exit 2
fi

if [ "$(id -u)" -ne 0 ] && [ "$DRY_RUN" -eq 0 ]; then
    echo "live_build: mkosi needs root to build an image; rerun under sudo" >&2
    exit 2
fi

# mkosi bootstraps Debian with one of these; without them the build stops early.
if [ "$DRY_RUN" -eq 0 ] && ! command -v mmdebstrap >/dev/null 2>&1 && ! command -v debootstrap >/dev/null 2>&1; then
    echo "live_build: neither mmdebstrap nor debootstrap found (mkosi Debian needs one)" >&2
    exit 2
fi

# ---- pick and stage the DEB ----------------------------------------------------------------------
if [ -z "$DEB" ]; then
    DEB=$(ls -1t "$ROOT"/build*/vegajet-*.deb 2>/dev/null | head -n1 || true)
fi
if [ -z "$DEB" ] || [ ! -f "$DEB" ]; then
    if [ "$DRY_RUN" -eq 1 ]; then
        DEB="$ROOT/build/vegajet-0.2.0-x86_64.deb"
        echo "live_build: dry run, no DEB on this host; printing the command for $DEB" >&2
    else
        echo "live_build: no vegajet DEB (pass --deb PATH or run cpack first)" >&2
        exit 2
    fi
fi

run() {
    if [ "$DRY_RUN" -eq 1 ]; then
        echo "+ $*"
    else
        echo "+ $*"
        "$@"
    fi
}

[ "$DRY_RUN" -eq 1 ] || mkdir -p "$STAGE"
run install -m 0644 "$DEB" "$STAGE/vegajet.deb"

# ---- build ---------------------------------------------------------------------------------------
[ "$DRY_RUN" -eq 1 ] || mkdir -p "$OUT"
run mkosi --directory "$LIVE" --output-dir "$OUT" --force build

# ---- evidence ------------------------------------------------------------------------------------
if [ "$DRY_RUN" -eq 0 ]; then
    image=$(find "$OUT" -maxdepth 1 -type f -name 'vegajet-live*.raw*' | sort | head -n1)
    if [ -z "$image" ]; then
        echo "live_build: mkosi finished but no vegajet-live*.raw in $OUT" >&2
        exit 1
    fi
    echo "image: $image"
    sha256sum "$image" "$STAGE/vegajet.deb" | tee "$OUT/SHA256SUMS"
    echo "flash: dd if=$image of=/dev/sdX bs=16M oflag=direct status=progress   # see live/README.md"
else
    echo "+ sha256sum $OUT/vegajet-live.raw $STAGE/vegajet.deb"
fi
